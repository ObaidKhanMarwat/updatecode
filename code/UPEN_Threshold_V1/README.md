# U-PEN Mamba: threshold versus false-join diagnostic

- This diagnostic uses the frozen epoch 19 baseline and four internal DRIVE
  validation images. No training, weight changes, or official test images.
- Prior result: 106 segments connected at both tested Hann layouts and 37
  failed at both. The initial check must reproduce each of the 286 historical
  binary connectivity decisions (143 matched segments x two layouts) at 0.50,
  or the sweep stops.
- Reference-defined negative pairs were frozen from human vessel masks before
  computing any new predictions or thresholds: 141 total, matching all 37
  persistent failures. They are selected within image and interior grid phase,
  matched on endpoint distance and approximate caliber. Each is a transverse
  chord between near-parallel annotated strands that do not connect within
  the evaluation corridor. They were not adjudicated by a second observer;
  “false join” means relative to this reference and local corridor.
- Fixed threshold grid: 0.50 down to 0.10 in 0.05 steps. Compare simple global
  threshold with hysteresis (high seed threshold 0.50). Recovery is measured
  only on the interior view. Negatives are evaluated under their matched
  layout. Record new bridges separately from those present at 0.50.
- Exploratory screen: recover at least 10 of the 37 persistent misses across
  at least three images, create no new reference-defined false joins among
  the 141 matched negatives, and lose no more than 1 percentage point in
  mean field-of-view Dice (phase (0,0), same 192-pixel tiles and 128 stride).
- Neither a pass nor a fail proves a general research claim: four internal
  images, a restricted range of reference negatives, one checkpoint, a finite
  threshold grid, and one prior observer. No threshold may be claimed as
  validated or tuned on an independent set.
- Comparator history: hysteresis in retinal segmentation is established
  (https://doi.org/10.1016/j.compmedimag.2012.02.002).
