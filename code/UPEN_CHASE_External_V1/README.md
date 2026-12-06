# CHASE_DB1 threshold transfer
Baseline transfer only: evaluate the SHA-verified DRIVE epoch 19 checkpoint at 0.50 and 0.15. All 28 CHASE eyes, both observers, 14 child pairs; no adaptation, new training, threshold tuning or official DRIVE test images. See source/ATTRIBUTION.md.

968 positive paths satisfied the fixed corridor under both observers. 314 matched negative pairs were supported at both endpoints but disconnected under both annotations within the corridor. Freeze used no predictions. Report all positives and the matched subset separately; not all positives have negatives. The separate-vessel set checks local connectivity relative to two references, not all possible false joins or clinical safety.

Keep resolution native, use the same 192-pixel tiling and Hann stride 128 as the DRIVE diagnostic, and use phase 0,0 for the whole-image measures. Use a derived image-only field of view, not an official reference FOV. Compare the within-child probability of connectivity changes and whole-image outcomes; use both eyes before equal child averaging, with a paired child bootstrap for descriptive intervals.

CPU reference and geometry checks passed. A synthetic probability map exercised one-eye scoring and aggregation. No CHASE predictions were run when the cell was prepared. Archive can be attached intact or as 84 original verified members. Public release is licensed CC BY 4.0, with credit included in source/ATTRIBUTION.md.
