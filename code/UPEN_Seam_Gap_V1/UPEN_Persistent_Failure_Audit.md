# U-PEN Mamba: persistent thin-vessel failures
## Decision
- Original tile-edge loss: **NO-GO in the tested setup**. Hann blending gave identical edge and interior connectivity for all 143 paths. With uniform blending the equal-image mean penalty was 3.51 points, below the predeclared 5-point gate.
- Faint-vessel mechanism: **CONDITIONAL GO for a no-training diagnostic only**. Low local contrast is the strongest measured association. It is not a novel problem, and a new architecture or repair method is not approved.
- Baseline reference: 60 epochs, selected checkpoint epoch 19, internal DRIVE patch Dice 0.8037, mean whole-image Dice 0.8132, foreground IoU 0.6860. These are documented reimplementation results on four development validation images, not exact replication or official test results.

## Executed CPU audit
Read and cross-checked 286 saved paired outcomes (143 paths × 2 blending rules) against the frozen manifest and saved summary. Analyzed the 143 Hann paths: 106 connected in both layouts and 37 failed in both. Measured features from reconstructed original RGB and the human masks, with no new inference, model fitting, or official test images.

Local contrast = median along the path of (nearby annotated-background median green intensity minus centerline green intensity), on the original 0–255 scale. Nearby means a 5–9 pixel ring excluding pixels within 2 pixels of any annotated vessel and outside the field of view. A minimum of 12 eligible background pixels was required per sampled node, with at least 10 sampled nodes per path. Width proxy = median Euclidean distance transform on the annotated vessel centerline in pixels, not a physical diameter. Outcomes joined by image ID and frozen path index. Comparison is made within each image, including comparisons among paths with the same median width proxy.

| DRIVE image | Connected both | Failed both | Median local contrast, connected | Median local contrast, failed | Same-width comparisons | Fraction favoring connected for contrast, ties half |
|---|---:|---:|---:|---:|---:|---:|
| 21 | 34 | 4 | 11.5 | 4.0 | 72 | 86.8% |
| 25 | 21 | 15 | 6.0 | 2.0 | 57 | 82.5% |
| 27 | 29 | 9 | 11.0 | 2.0 | 135 | 94.4% |
| 29 | 22 | 9 | 12.0 | 3.0 | 63 | 100.0% |

Equal-image averages of the within-image comparison fractions: contrast 94.6%, median width proxy 80.4%, contrast conditional on exact median width proxy 90.9%, straightness 57.0%, and FOV clearance 48.2%. These are descriptive comparison fractions, not predictive accuracy or independent repeats. The 327 same-width comparisons reuse segments. No p-values or population-level conclusion. Only four images, a selected checkpoint, predefined seam-crossing candidates rather than all vessels, one observer, and one original threshold. Local contrast is associated with the misses; neither causation nor a mechanism is established.

## Closest literature and novelty boundary
| Work | Already studied | Implication |
|---|---|---|
| [SGMA-Net](https://doi.org/10.1016/j.eswa.2026.134242) | Mamba-attention and sparse loss targeting thin, faint retinal vessels | A low-contrast U-PEN module or generic thin-vessel weighting is not a novelty claim. |
| [Amarnath, input resolution and width-stratified sensitivity](https://doi.org/10.1007/s10278-026-02135-3) | Width effects and native resolution across five datasets | Reporting results by caliber alone is not a contribution. |
| [MS-LSDNet and skeleton reconnection](https://www.sciencedirect.com/science/article/pii/S0010482522011246) and [hysteresis classification](https://doi.org/10.1016/j.compmedimag.2012.02.002) | Adaptive thresholding and reconnection | Ordinary threshold changes and hysteresis are strong controls, not new methods. |
| [MaskVSC](https://doi.org/10.1109/TMI.2025.3538336) and [CAPE](https://doi.org/10.1007/978-3-032-05162-2_18) | Vessel completion and path losses; CAPE penalizes breaks and false links | A graph-path loss or generic reconnection is insufficient. |
| [Learning to Reconnect, MICCAI ShapeMI 2026](https://papers.miccai.org/miccai-2026-sat/ShapeMI_007.html) | Classification of candidate retinal paths from image evidence on FIVES | Path evidence plus a classifier is not new. The official workshop page lists no DOI at the time checked. |
| [FIVES dataset](https://doi.org/10.1038/s41597-022-01564-3) | Independent retinal vessel labels with image-quality variation | Possible external check, subject to access and a separately fixed evaluation protocol. |

This focused search rules out broad novelty claims. It does not establish that no paper studies the narrower question below.

## Proposed next diagnostic and research question (not executed)
**Question:** On the fixed baseline, how many faint annotated connections are recoverable by changing threshold alone before known separate vessels start to be falsely joined?

1. Recompute and save the original Hann probability maps with the frozen checkpoint and layouts. Reproduce all 143 binary outcomes at 0.5 before any further interpretation. No optimizer or updates.
2. Before inspecting new scores, define hard negative pairs: nearby, similar-width endpoints on separate local annotated strands, with no connecting route inside the allowed corridor. Record excluded ambiguous cases. Match candidates by image, endpoint separation and estimated local caliber. Include a second observer or manual adjudication on a later independent set where permitted; one development mask is not perfect truth.
3. Sweep thresholds on the same maps and report true connections recovered against false bridges, by image. Compare global threshold and hysteresis; include a simple contrast-preprocessing control if testing a later method. A threshold that improves true connections only by adding false bridges does not solve the problem. Treat the diagnostic as exploratory, not as a tuned test-set claim.
4. Only pursue a new method if there is a repeatable residual improvement opportunity on independent data, beyond ordinary thresholding and the closest controls. Confirm novelty against the closest path-classification and topology methods before implementation. If simple controls explain the misses or no reliable negatives can be defined, stop.

Compute: The executed audit ran on CPU using saved artifacts. The next diagnostic needs the existing checkpoint for a bounded inference pass and CPU scoring only. No training, external-test access, implementation or publication approval is implied.
