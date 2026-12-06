"""Select paired test paths using annotation masks only. No images, predictions or Torch."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

IDS = ("21", "25", "27", "29")
STRIDE, TILE, RADIUS = 128, 192, 3
PHASES = (0, 64)
NEIGHBORS = [(y,x) for y in (-1,0,1) for x in (-1,0,1) if y or x]
PROTOCOL = dict(
    id="DRIVE-paired-tile-edge-development-v1", images=IDS,
    crop=TILE, stride=STRIDE, entering_tile_edge_phases=PHASES,
    transverse_phases=PHASES, interior_shift=32, path_nodes=20,
    path_endpoint_min_axis_distance=5, median_vessel_edt_max=2.5,
    field_of_view_clearance_min=12, corridor_radius=RADIUS,
    endpoint_radius=2, dedup_center_distance=20,
    geometry="edge at first row or column of an entering tile, with overlap; "
             "interior corridor fully inside one tile after the axis-only shift",
    thinning="Zhang-Suen; omit diagonal graph edge when cardinal detour exists",
    eval=dict(primary_blend="normalized separable Hann with 1e-3 1D floor",
              comparator_blend="uniform averaging",
              input_padding="reflect only where tile extends past image",
              inference="checkpoint selected by validation loss; FP16 autocast, FP32 probabilities",
              foreground_threshold="strictly greater than 0.5",
              success="predicted 8-connected component inside the Euclidean path corridor "
                      "touches both endpoint disks, within reference field of view",
              primary_delta="interior minus edge; equal-weight mean of per-image paired deltas",
              exploratory_gate="at least 5 eligible paths in each of 3 images; "
                               "screen positive if mean delta >= 0.05 and positive in >= 3 images; "
                               "report all counts, no significance claim",
              official_test_images=0, training=False))

def thin(mask):
    s = np.pad(mask.astype(bool), 1)
    while True:
        changed = False
        for phase in (0, 1):
            a,b,c,d,e,f,g,h = (s[:-2,1:-1], s[:-2,2:], s[1:-1,2:], s[2:,2:],
                               s[2:,1:-1], s[2:,:-2], s[1:-1,:-2], s[:-2,:-2])
            ring = (a,b,c,d,e,f,g,h)
            n = np.add.reduce(ring, dtype=np.uint8)
            turns = np.add.reduce([~u & v for u,v in zip(ring,ring[1:]+ring[:1])],
                                  dtype=np.uint8)
            keep1,keep2 = ((a&c&e, c&e&g) if phase == 0 else (a&c&g, a&e&g))
            core = s[1:-1,1:-1]
            remove = core & (n >= 2) & (n <= 6) & (turns == 1) & ~keep1 & ~keep2
            if remove.any():
                core[remove] = False
                changed = True
        if not changed:
            return s[1:-1,1:-1]

def candidates(vessel, fov):
    sk = thin(vessel & fov)
    coords = set(map(tuple,np.argwhere(sk).tolist()))
    radii = distance_transform_edt(vessel & fov)
    margins = distance_transform_edt(fov)
    graph = {}
    for y,x in coords:
        graph[y,x] = [(y+dy,x+dx) for dy,dx in NEIGHBORS
                      if (y+dy,x+dx) in coords and
                      not (dy and dx and ((y+dy,x) in coords or (y,x+dx) in coords))]

    def walk(start, previous):
        path = [start]
        while len(path) < 10:
            ns = graph[path[-1]]
            if len(ns) != 2 or previous not in ns:
                return None
            nxt = ns[1] if ns[0] == previous else ns[0]
            if nxt in path:
                return None
            previous = path[-1]
            path.append(nxt)
        return path if len(graph[path[-1]]) == 2 else None

    possible = []
    for q in sorted(coords):
        for axis in (0,1):
            line = q[axis]
            phase = line % STRIDE
            if phase not in PHASES or not 16 <= line < vessel.shape[axis]-16:
                continue
            for p in graph[q]:
                if p[axis] != line-1:
                    continue
                low, high = walk(p,q), walk(q,p)
                if low is None or high is None:
                    continue
                path = low[::-1] + high
                pix = np.asarray(path)
                left = pix[:,axis] < line
                if len(set(path)) != 20 or left.sum() != 10 or not left[:10].all():
                    continue
                if path[0][axis] > line-5 or path[-1][axis] < line+5:
                    continue
                yy,xx = pix.T
                width = float(np.median(radii[yy,xx]))
                if width > 2.5 or float(margins[yy,xx].min()) < 12:
                    continue
                panel = (pix[:,axis] - (phase + 32)) % STRIDE
                if panel.min() < 64 + RADIUS or panel.max() > 127 - RADIUS:
                    continue
                for other in PHASES:
                    cross = (pix[:,1-axis] - other) % STRIDE
                    if cross.min() < 64 + RADIUS or cross.max() > 127 - RADIUS:
                        continue
                    edge = [other,other]
                    edge[axis] = phase
                    inside = edge.copy()
                    inside[axis] = (phase + 32) % STRIDE
                    possible.append(dict(axis=axis, line=line, center=list(q),
                        edge_phase_yx=edge, interior_phase_yx=inside,
                        median_vessel_edt=width, path_yx=[list(t) for t in path]))
                    break
    # Fix order independently of predictions and suppress nearby candidate centers.
    result = []
    for event in sorted(possible, key=lambda e: (e["center"],e["axis"],e["path_yx"])):
        y,x = event["center"]
        if any((y-u)**2+(x-v)**2 < 20**2 for t in result for u,v in [t["center"]]):
            continue
        result.append(event)
    return result

def build(inputs):
    results, hashes = {}, {}
    for image_id in IDS:
        f = inputs/"validation_grid"/f"{image_id}_full_reference.npz"
        with np.load(f, allow_pickle=False) as z:
            vessel, fov = z["vessel"],z["fov"]
        if vessel.shape != (584,565) or fov.shape != vessel.shape:
            raise ValueError(f"Unexpected reference dimensions: {image_id}")
        if not all(set(np.unique(m)) == {0,255} for m in (vessel,fov)):
            raise ValueError(f"Unexpected reference labels: {image_id}")
        # Hash the pixel bytes, not ZIP header metadata.
        hashes[image_id] = dict(vessel=sha256(vessel.tobytes()).hexdigest(),
                                fov=sha256(fov.tobytes()).hexdigest())
        results[image_id] = candidates(vessel > 0, fov > 0)
    return dict(protocol=PROTOCOL, reference_pixel_sha256=hashes, paths=results)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    manifest = build(args.inputs)
    raw = (json.dumps(manifest, sort_keys=True, indent=2)+"\n").encode()
    with args.out.open("xb") as f:
        f.write(raw)
    diag = {i: dict(paths=len(events), vertical_edges=sum(e["axis"] == 1 for e in events),
                    horizontal_edges=sum(e["axis"] == 0 for e in events),
                    edge_phase_counts=dict(Counter(str(e["edge_phase_yx"][e["axis"]]) for e in events)))
            for i,events in manifest["paths"].items()}
    print(json.dumps(diag, indent=2))
    print("Manifest SHA256:", sha256(raw).hexdigest())

if __name__ == "__main__":
    main()
