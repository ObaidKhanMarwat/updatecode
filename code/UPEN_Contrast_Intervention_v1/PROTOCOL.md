# Controlled contrast perturbation in source development, not a new model
Check if the observational contrast association corresponds to a reproducible
local sensitivity of a frozen detector. Use only DRIVE development eyes
21, 25, 27, 29 and their existing reference-defined positive path list.
Select feasible separated sites without using the predicted outcome. For each
path, attenuate dark contrast near its midpoint using a smooth positive RGB
delta toward neighboring background, preserving location, labels and endpoints.
Place exactly the same integer edit in a nearby shifted nonvessel region
(placebo), with the same pixels/channel count and total change. Whole image
unmodified, on-path edit, and off-path placebo evaluated in the same pipeline.
Report two fixed magnitudes (.35 and .70), original path counts, per-eye
paired changes, and loss among originally detected paths. Scope is Little W-Net
only, synthetic edits rather than a camera model, four source development
eyes. Retinal photos and labels remain outside the report/archive.

Pre-set interpretation: this indicates targeted contrast sensitivity only if
higher attenuation produces a net >=5 more losses than its placebo with losses
higher in at least 3 of 4 eyes, and mild effect does not exceed strong.
Does not establish the cause of the real CHASE failures, real-world
efficacy, or novelty. No fitting, no untouched DRIVE or external test data.

## U-PEN replication arm
Use identical preselected patches and edit arrays as for Little W-Net, and
verify all 70 path IDs exactly before scoring U-PEN. U-PEN uses pinned epoch
19 at native source sampling with 192 px tiles, stride 128 and Hann weighting.
Neither the original images nor the perturbed images use target-fitted color
adjustment in this source comparison. Anchor within model, not between models.
Same locked pass threshold; no retraining, no external data.
