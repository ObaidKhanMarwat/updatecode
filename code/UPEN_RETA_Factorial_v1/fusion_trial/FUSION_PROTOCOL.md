RETA development follow-up; no training or independent tests.
Candidate = budgeted thin donor mask ranked by raw green local contrast using a fixed Gaussian-4 background estimate.
Fixed controls: native+RGB; resized+RGB; mask union; all donor centerline; matching donor-confidence ranks.
Primary budget 75% of donor-only centerline pixels per image, fixed after CPU proxy and before U-PEN fusion; other budgets descriptive sensitivity.
Exact source anchors checked in each eye. Positive bank 857 frozen paths; 288 precomputed reference-negative local corridors, not a whole-image false-join rate.
Preliminary pass: at least 4 added positive paths over both native and confidence at 75%, wins over confidence on >=3 eyes, <=1 pp precision loss and <=0.5 pp Dice loss against native, no more new checked joins than either confidence or all-centerline, and at least as many positive connections as all-centerline.
Pass only merits further development; it does not establish novelty or independence. No threshold tuning.
