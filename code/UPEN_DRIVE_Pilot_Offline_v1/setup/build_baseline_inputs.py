"""Build deterministic DRIVE paper-like patches plus full-coverage validation tiles. Never opens official test data."""
import argparse,csv,hashlib,io,json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image

P=192
PATCHES_PER_IMAGE=75
MIN_FOV=0.50
STRIDE=96
SEED="upen-fresh-baseline-inputs-v1"

def starts(n):
    if n<P: raise ValueError("Image smaller than patch")
    return sorted(set(range(0,n-P+1,STRIDE))|{n-P})

def random_crops(fov,image_id):
    h,w=fov.shape
    integral=np.pad(fov.astype('int32'),((1,0),(1,0))).cumsum(0).cumsum(1)
    counts=integral[P:,P:]-integral[P:,:-P]-integral[:-P,P:]+integral[:-P,:-P]
    coords=np.argwhere(counts>=int(P*P*MIN_FOV))
    assert len(coords)>=PATCHES_PER_IMAGE
    seed=int.from_bytes(hashlib.sha256(f"{SEED}:{image_id}".encode()).digest()[:8],"big")
    ix=np.random.Generator(np.random.PCG64(seed)).choice(len(coords),PATCHES_PER_IMAGE,replace=False)
    return [tuple(map(int,coord)) for coord in coords[ix]]

def read(z,entry,is_rgb):
    b=z.read(entry["name"])
    assert hashlib.sha256(b).hexdigest()==entry["sha256"],entry["name"]
    with Image.open(io.BytesIO(b)) as im:
        x=np.array(im.convert("RGB" if is_rgb else "L"),dtype=np.uint8)
    assert tuple(x.shape[1::-1])==tuple(entry["size"]),entry["name"]
    return x if is_rgb else (x>0).astype(np.uint8)*255

def write_patches(dest,split,idx,img,vessel,fov,coords,rows):
    assert len(set(coords))==len(coords)
    d=dest/split
    for k in ("images","labels","fov"): (d/k).mkdir(parents=True,exist_ok=True)
    h,w=img.shape[:2]
    for y,x in coords: assert 0<=y<=h-P and 0<=x<=w-P
    for name,a,tail in [("images",img,(3,)),("labels",vessel,()),("fov",fov,())]:
        patches=np.stack([a[y:y+P,x:x+P] for y,x in coords])
        assert patches.shape==(len(coords),P,P,*tail) and patches.dtype==np.uint8
        if name!="images": assert np.all((patches==0)|(patches==255))
        path=d/name/f"{idx}.npz"
        with path.open("xb") as f: np.savez_compressed(f,patches)
        with np.load(path,allow_pickle=False) as restored: assert np.array_equal(restored["arr_0"],patches),path
    for n,(y,x) in enumerate(coords):
        rows.append([split,idx,n,y,x,P,h,w,round(float(np.count_nonzero(fov[y:y+P,x:x+P]))/(P*P),6)])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",type=Path,required=True)
    ap.add_argument("--inventory",type=Path,required=True)
    ap.add_argument("--manifest",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    inventory=json.loads(args.inventory.read_text())
    with args.manifest.open() as f: manifest=list(csv.DictReader(f))
    train={r["image_id"] for r in manifest if r["split"]=="train" and r["status"]=="files_verified"}
    val={r["image_id"] for r in manifest if r["split"]=="validation" and r["status"]=="files_verified"}
    test={r["image_id"] for r in manifest if r["split"]=="official_test_reserved"}
    assert len(train)==16 and len(val)==4 and len(test)==20 and not(train&val or (train|val)&test)
    assert set(inventory)==train|val
    args.out.mkdir(parents=True,exist_ok=False)
    indexes=[]
    outputs={}
    with ZipFile(args.archive) as z:
        for i in sorted(train|val):
            spec=inventory[i]
            img,vessel,fov=[read(z,spec[k],k=="image") for k in ("image","vessel","fov")]
            assert img.shape[:2]==vessel.shape==fov.shape
            split="train" if i in train else "validation_patches"
            write_patches(args.out,split,i,img,vessel,fov,random_crops(fov>0,i),indexes)
            if i in val:
                h,w=fov.shape
                coords=[(y,x) for y in starts(h) for x in starts(w)]
                coverage=np.zeros((h,w),dtype=bool)
                for y,x in coords:coverage[y:y+P,x:x+P]=True
                assert coverage.all()
                write_patches(args.out,"validation_grid",i,img,vessel,fov,coords,indexes)
                with (args.out/"validation_grid"/f"{i}_full_reference.npz").open("xb") as f:
                    np.savez_compressed(f,vessel=vessel,fov=fov)
                outputs[i]={"tiles":len(coords),"shape_hw":[h,w],"all_pixels_covered":bool(coverage.all())}
            print(f"{i}: {split} passed",flush=True)
    with (args.out/"patch_index.csv").open("x",newline="") as f:
        w=csv.writer(f)
        w.writerow(["split","image_id","patch_index","top","left","side","source_height","source_width","fov_fraction"])
        w.writerows(indexes)
    counts={key:sum(row[0]==key for row in indexes) for key in ("train","validation_patches","validation_grid")}
    assert counts["train"]==1200 and counts["validation_patches"]==300
    hashes={}
    for p in sorted(args.out.rglob("*.npz")):
        hashes[str(p.relative_to(args.out))]=hashlib.sha256(p.read_bytes()).hexdigest()
    info={"counts":counts,"image_level_overlap":0,"official_test_images_read":0,"patch_size":P,"stride_val_grid":STRIDE,
          "random_crop_min_fov":MIN_FOV,"seed_phrase":SEED,"validation_full_image_coverage":outputs,"saved_npz_count":len(hashes),
          "archive_sha256":hashlib.sha256(args.archive.read_bytes()).hexdigest(),"upstream_commit":"6de4e892140af468c7625ea111796160d52cec7c",
          "augmentation_materialized":False,"model_run":False,"file_checksums":hashes}
    with (args.out/"baseline_input_audit.json").open("x") as f:json.dump(info,f,indent=2,sort_keys=True); f.write("\n")
    print(json.dumps({k:v for k,v in info.items() if k!="file_checksums"},indent=2))
if __name__=="__main__":
    main()
