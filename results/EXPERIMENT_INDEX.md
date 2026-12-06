# Verified experiment index: 6 December 2026 course freeze

| Study | What was actually run | Where to look |
|---|---|---|
| 60-epoch DRIVE baseline | Training on the documented 16/4 split. Best checkpoint epoch 19. AMP failure at epoch 6 was diagnosed and restart completed. | `DRIVE_baseline_run_record.json`, baseline training/setup code |
| DRIVE tiling, cutoff, and post-processing | Frozen-development inference, paired same-path regions, Hann vs uniform, cutoff/precision analyses | `established/`, `drive_diagnostic/` |
| CHASE_DB1 | Frozen transfer exploration, two-observer split, patient-aware aggregation, scale/RGB controls, local contrast and repair comparisons | `established/`, `chase/`, `legacy_development_experiments.zip` |
| Natural and synthetic contrast | Controlled model input edits, fit-only and local synthetic perturbations where explicitly noted | `contrast/` and `legacy_development_experiments.zip` |
| RETA | Frozen U-PEN four-way comparison, Little W-Net comparator, fusion no-go, shared miss/threshold and geometry/contrast audits, directed edit audit | `reta/` and `late_reta/` |
| DRIVE matched hard-pair training | 32 updates per arm ×4 arms, all checked; independent score=111, ordinary=108, matched=106, shuffled=104 connected/143 on development | `hard_pair/UPEN_DRIVE_Hard_Pair_Results.zip` and `hard_pair/verified_pilot.json` |
| DRIVE fit-only frozen hardness follow-up | CPU proxy on 251 fit pairs; no development or official test used. U-PEN GPU follow-up was not verified at the cutoff and is not a result. | `hard_pair/wnet_fit_proxy.json` |

No official test results or validated new method. The failed candidates are intentionally preserved. The baseline metrics ledger transcribes completed run output and does not fabricate loss curves or unavailable checkpoint binaries.
