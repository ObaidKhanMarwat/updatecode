# U-PEN Mamba | DRIVE baseline run plan v1

**Status:** Planned, not executed. The user authorized preparing this plan, not model training. The published baseline is the reference; this run is a documented reimplementation. The proposed seam-learning method is outside this plan.

## What was actually verified
- The clean DRIVE archive matched its recorded SHA-256; all 60 raw files (images, vessel masks, FOV masks) were verified. The new image-level split and patch index were independently checked for overlap. The original upstream remains at commit `6de4e892140af468c7625ea111796160d52cec7c`.
- On one Kaggle Tesla T4, the full model produced 192×192, 96×96, and 48×48 outputs on a synthetic input. Its 21,651,030 trainable parameters matched the paper's count. That does not establish equivalent model quality or an exact replication.
- One real batch of eight training patches passed forward/loss and backward-only checks: weighted Dice–BCE **2.692014**; finite Mamba gradients; **8,131.62 MiB** peak allocated with FP32, evaluation mode, no optimizer; **11.815 s** for the first forward plus backward. No weights were updated. This is not a training memory forecast, accuracy score, or steady-state speed estimate.

## Frozen input split and comparison settings
| Role | Original DRIVE image IDs | Use |
|---|---|---|
| Training | 22, 23, 24, 26, 28, 30–40 | 1,200 fixed 192×192 patch locations, 75 per image; only split allowed to update weights |
| Internal validation | 21, 25, 27, 29 | 300 fixed validation patches; 120 tiles covering all four images for separate whole-image scoring |
| Official test | 01–20 | Held out. Not mounted, scored, or used for tuning in the pilot. Official labels are withheld; any future challenge submission requires separate approval. |

- Train and validation images are matched to vessel masks by ID. FOV means the camera's valid field of view; preserve its mask alongside each input. Use the existing coordinates and checksum manifest, not a regenerated split. Never alias official test files to the upstream folder named test.
- One T4, visible as CUDA device 0; seed 42 for the pilot. Freeze the observed Kaggle stack (Python 3.13.16, PyTorch 2.11.0+cu130, Mamba 2.3.2.post1 and causal-conv1d 1.6.2.post1 from the verified offline wheel pair). Record actual package versions and Git source/diff in each run.
- Model: filters [64, 128, 256, 512], code parameter num_dim=256, eight Mamba states, dropout 0.2, dilation 2, SE reduction 16. The code's num_dim is not proof that the paper's internal MGC projection is implemented identically.
- Configure 60 epochs only for a later authorized full run; batch 8; AdamW at 1e-4 learning rate and 1e-5 weight decay; no new loss or proposed topology changes. Keep Dice–BCE with scale weights 1.0, 0.5, 0.25 and the upstream bilinear label resizing. Use one consistent paper-aligned training augmentation policy: seeded 0°, 90°, 180° or 270° rotation and optional horizontal flip, applied identically to image and mask. No validation augmentation. This is an explicit reimplementation setting, not a claim about the authors' code defaults.
- Use CUDA FP16 autocast with gradient scaling in the FP16 pilot. Run in training mode only after approval. Keep scheduler ReduceLROnPlateau (mode=min, factor=0.5, patience=2) for the full run, driven by fixed validation patch loss. Remove the obsolete verbose keyword in a separate compatibility copy. Record all changes.

## Scoring and checkpoint selection
1. Select the full-run checkpoint by lowest internal validation patch loss, not by test performance. Keep the earlier checkpoint on ties. Loss and technical checks, not accuracy, are the only metrics that the short pilot is needed to establish.
2. Report patch-level pooled Dice as a public-code comparison. Keep this separate from whole-image Dice and foreground IoU. For whole-image internal validation, stitch sigmoid probabilities with one predeclared blending rule (uniform overlap for the primary baseline), then threshold at >0.5. Keep center-weighted blending for the separately planned seam analysis with the same predictions. Restrict full-image scoring to the FOV. Calculate Dice and IoU per image, report all four values and their mean, and mark a zero-union case undefined with an explicit count. Do not silently equate foreground IoU to the paper's unverified mIoU.
3. Four validation images are for development, not publication-grade external confirmation. No claims of improvement or equivalence from a pilot or this small internal split. Future external evaluation (for example FIVES) and repeated runs remain separate approvals.

## Bounded pilot and GPU budget (not approved to run)
- Prepare a runner and private checked inputs first. Run only after approval of the baseline methodology and clarification of the user's training/novelty gate. This pilot **would update disposable model weights**; it is not another no-update diagnostic. Keep its outputs separate and never reuse pilot weights for the full baseline.
- At most **30 batch updates**, including **5 warm-up batches** excluded from speed summaries, or **15 minutes of pilot runtime**, whichever comes first. Start only when at least 15 minutes of current Kaggle GPU quota is available; no automatic restart or scheduling. Log median and 90th-percentile step time, number of timed batches, skipped scaler updates, peak CUDA allocated/reserved, minimum free VRAM, and whether every loss/gradient/update is finite. If time permits, measure a small fixed validation subset for timing only, without using its scores as results.
- Stop on a nonfinite loss or gradient, skipped scaler update, CUDA error, more than 12 GiB reserved, or less than 2 GiB free. Do not quietly change precision, batch size, or data. If batch 8 fails, report the reason and propose a separately labeled smaller-batch protocol. Require at least 10 valid timed batches before proposing a full-run estimate.
- The intended full run has 1,200 ÷ 8 = **150 training batches per epoch**, i.e. **9,000** across 60 epochs. For illustration only, 1 s/batch would be 2.5 GPU hours of training steps; 2 s/batch would be 5 hours. Neither is a prediction. Once measured, estimate 9,000 × observed steady-state step time, add measured validation/checkpoint/setup costs and 20% contingency. Do not commit to the full run without approval and a fresh quota check.

## Reproducibility and next approvals
Log the raw archive and split/index checksums, exact source/diff, wheel hashes and versions, seed, hardware, settings, per-step diagnostics, and exit reason. If a later full run is approved, store newest and best checkpoint separately and include optimizer/scaler state for resume. Verify persistence before ending the session; do not rely on the live working directory to survive a reset. Preserve all previous files and publish nothing automatically.

**Next approval requested now:** prepare the baseline pilot runner and the offline Kaggle inputs, then validate their structure without training. Executing even the 30-update pilot requires separate explicit approval.

Sources: [baseline paper](https://arxiv.org/abs/2609.24049) · [pinned training code](https://github.com/areyesan/UPEN_Mamba/blob/6de4e892140af468c7625ea111796160d52cec7c/scripts/upen_mamba_train.py) · [DRIVE evaluation rules](https://drive.grand-challenge.org/DRIVE/).
