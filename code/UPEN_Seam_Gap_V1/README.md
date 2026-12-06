# DRIVE matched tile-edge screen (development evaluation only)

Status: path selection, geometry self-tests, and CPU input verification executed.
The user-approved GPU inference is pending. No novelty or performance claims.

- Frozen internal validation IDs: 21, 25, 27, 29.
- Mask-only selection: 143 candidates (38, 36, 38, 31).
- Primary contrast: after normalized Hann blending, compare connectivity for the
  identical annotated vessel path at an entering tile edge versus wholly inside
  one tile. Only one grid axis shifts. Uniform blending is a comparator using
  the same predictions. Tile size 192, stride 128 (64-pixel overlap);
  distinct from the baseline report’s stride 96. This screen does not establish
  robustness under other tiling geometries.
- Use the epoch 19 checkpoint selected by lowest internal validation loss.
  Use no official test images, training, optimizer or model changes.
- Connectivity: an 8-connected component within a 3-pixel path corridor must
  reach both 2-pixel endpoint disks, restricted to the field of view.
  Foreground probability threshold: strictly greater than 0.5.
- Exploratory gate, not statistical significance: mean per-image paired
  (interior minus edge) delta at least 5 percentage points, positive in at
  least three images, with at least five paths in at least three images.
  The image is the reporting unit. Four images cannot establish generality.
- Save the manifest, per-path outcomes, and image-level summaries. Do not change
  selection or cutoffs after looking at outcomes without labeling a new analysis.

Hann windowing reference: https://doi.org/10.1371/journal.pone.0229839
Tiling reference: https://doi.org/10.3389/fnins.2020.00065
Thinning algorithm: https://doi.org/10.1145/357994.358023
