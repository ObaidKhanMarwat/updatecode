# Source-only scale-disagreement adapter — feasibility design, not a result

## Why change direction
Verified four-eye scale × footprint diagnostic, 880 saved path decisions:
at matched tile footprint halving image scale increased Dice ~23 pp for both
observers; larger tile footprint increased Dice less than 1 pp at both scales.
The anti-aliasing-only explanation and the hard bridge heuristic failed their
development screens. Landmark: ordinary resizing and simple centerline transfer,
not native inference alone, are required benchmarks. Four eyes / two patients
cannot establish generalization or isolate anatomical width.

## Proposed hypothesis and implementation
A lightweight source-trained residual adapter can correct disagreements between
two fixed-scale predictions without retraining the U-PEN Mamba backbone. Using
only the DRIVE training partition, generate paired camera-sampling proxies from
the *same* raw RGB and manual vessel map by changing image magnification, then
align the two frozen inference-scale logits to identical source coordinates.
Distinguish apparent width in pixels from physical vessel caliber.

Use two fixed inference scales already deployed in the exploratory bridge, both
specified as a ratio to source FOV diameter; for source-original guard clipping,
allow exact same rule and do not pick a new factor on CHASE. Pair original and
magnified views by source-image ID. Backbone stays frozen. Candidate head:
delta-logit correction on the primary logits, with two-map disagreement,
local ridge width/evidence, and disagreement×width as features. Distinguish
coarse-only support versus fine-only support rather than always averaging.
Fit only a shallow regularized model. Geometry and antialiasing must be pinned.
Don't select an operating threshold using test labels. Validate the head first
on untouched-by-fit source-development images in their original resolution and
predefined synthetic magnifications; simulated magnifications are not external
camera validation. Original DRIVE source-training masks may yield optimistic
in-sample calibration, so freeze splits before making maps and report this risk.

## What would make it distinct (not established)
Learn useful corrections *specifically where the same source vessel changes
its response under controlled sampling*, rather than general multiresolution
feature fusion or training on target labels. Confirm that an interaction using
that paired information adds value over ordinary logit stacking; otherwise the
novelty case fails even if Dice goes up. The pixel-only head is a control. Test a
paired consistency term on annotated vessel paths only if there is adequate
development evidence that stronger supervision is needed; mathematically define
false-linked negatives and enforce no trivial empty-mask solution before fitting.

## Prior work to compare with
- SCS-Net, Medical Image Analysis (10.1016/j.media.2021.102025):
  trained multiscale features and context gating, not the proposed frozen head.
- Hessian-based vector fields, Medical Image Analysis:
  https://www.sciencedirect.com/science/article/pii/S1361841524000896
  explicitly tackles cross-resolution robustness; Hessian input is not novel.
- DGSSA, Neural Networks (10.1016/j.neunet.2025.108118):
  source-only anatomical/stylistic augmentation for target shift.
- VascX (10.1167/tvst.14.7.19) and Little W-Net
  (10.1038/s41598-022-09675-y): scale normalization already established.
- Multi-teacher vessel distillation (https://pmc.ncbi.nlm.nih.gov/articles/PMC12179045/)
  already uses specialization for complementary vessel characteristics.
- MaskVSC (10.1109/TMI.2025.3538336): training-time connectivity, no general
  novelty claim for a connectivity objective.
- Ordinary learned calibration and stacking are controls, not claims.
  Focused overlap check found no exact equivalent, but this is not proof of novelty.

## Fair comparison and gate to write
Budget identical predictions for untrained mean/max, centerline-transfer, equal
two-logit stack, an equally sized fitted interaction-free control, and the
proposed head. Preserve single-view resize as a cheaper comparator. Lock a
source-development selection rule with no tuning on CHASE, and test at a fixed
threshold. Measure Dice and precision/recall at the eye level, AP, endpoint
connections and new false links, thin-vessel performance by annotated pixel
width, width error and inference cost. Report paired uncertainty grouped by
patient where possible. Require evidence above the strongest simple baseline,
not native inference alone, and prospectively lock any external protocol before
opening external masks. If the source gate fails, do not start a long retrain
or open test data. If it passes, still no improvement claim until independent
replication. Fit has not started.

## Next executable stage
Create a checksum-pinned, no-fit feature-bank extractor for DRIVE IDs 22–24,
26, 28, 30–40 (training) and 21, 25, 27, 29 (development). No final data. Two
scales for source-native and a single predeclared magnification at first.
Start with a single image to measure time/memory; use offline Kaggle packages.
CPU fit only after verifying the cached targets/geometry and data separation.

### Important implementation check
If the bank recomputes FOV normalization after synthetic magnification, it
will undo the geometry almost exactly. For training pairs, compute the two
zoom settings from the unmodified source image and hold those settings fixed
for both members of the pair. Verify that the pixel-center geometry maps to
the same source coordinates and the effective anatomy scale actually changes.
In real external use the nominal settings come from the observed image FOV;
the proxy is a controlled residual scale mismatch, not a simulated full camera.
Require a nontrivial two-view disagreement and high alignment fidelity before
fitting. Compare joint image-level grouping against any per-pixel fit statistics.
