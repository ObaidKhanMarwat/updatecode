# Frozen cross-backbone candidate, development use only
Existing Little W-Net .50 predictions detect 26 of 125 paths missed by all
previous U-PEN contrast policies across 10 of 12 children. This is descriptive
complementarity, not evidence that a fused prediction recovers those paths.

Re-evaluate all 28 already studied CHASE eyes, group 03–14 for the prespecified
decision. Keep U-PEN RGB correction, resize, and CLAHE skeleton transfer as
the strong primary baseline. Use the released DRIVE-trained Little W-Net
checkpoint (Galdran et al. 10.1038/s41598-022-09675-y), native 512px and four flip
preprocessing. No architecture ranking claim; identical data and path checks.
The candidate adds a frozen auxiliary detector's narrow centerline fragments to
the primary mask. Shared geometry gates require attachment to one or two
primary components, length 3–80 pixels and elongated support. Within accepted
candidates, a conservative relative veto requires the 20th-percentile donor
response exceed the strongest parallel offset by .08. This may reject real
nearby parallel vessels. Use identical candidate maps for: single detectors,
plain union, probability average, all donor centerlines, geometry plus absolute
confidence, and matched-added-pixel U-PEN or W-Net ranking. No thresholds tuned
on the external independent test. Orientation/geodesic and graph fusion are
established; this narrow same-bank local veto is not a verified novel advance.

Gate: ≥15 extra checked positives versus strongest eligible control and primary,
≥8 of 12 children improve over both, no newly checked negative joins vs primary
(same 266 negatives), and <=1pp loss in both observers' Dice and precision vs
primary and strongest acceptable control. Strongest eligible control itself
must stay within those non-inferiority and checked join limits vs primary.
Report all candidates including if strong W-Net alone dominates; no final test
unless a future locked protocol clears the development gate and novelty review.

The candidate donor bank is the support-connected (.15) portion of Little
W-Net seeded at .50. The simple standalone centerline comparator instead
takes all .15 skeleton pixels, matching the prior archived control. Binary
methods have no calibrated probabilities; AP is not reported for them.
