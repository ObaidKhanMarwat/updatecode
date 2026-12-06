# U-PEN Mamba | full DRIVE baseline runner, version 1

Preparation only. The GPU training path was **not run**. Do not execute it
until the user explicitly approves baseline training under their methodology
and novelty rule. Keep the notebook, data, and checkpoints private.

This is a small add-on to the **UPEN DRIVE Pilot Offline** and verified wheel
datasets already attached to the notebook. It contains no retinal images,
trained weights, or test labels. Preserve the pinned upstream code and all
earlier results.

## How the runner works
- The default command performs only input and source checks. It does not
  import PyTorch or run a model: `python baseline_runner.py --inputs PATH`.
- A later separately authorized session would use one T4, the same 16 training
  images and four validation images, 1,200 training patches, 60 total epochs,
  and the same offline Python/PyTorch/Mamba stack. A session defaults to five
  epochs so persistence can be tested early. There is a hard total limit of 60.
- Each completed epoch records training loss, validation loss, pooled patch
  Dice, the learning rate, and timings. Validation never updates weights.
  Lower validation loss selects the best; ties keep the earlier epoch.
- The checkpoint called latest.pt includes full current and best weights,
  optimizer, scaler, scheduler, RNG states, epoch history, and the protocol
  fingerprint. The best.pt file is a separate inference-only checkpoint.
  An interruption during a save should leave the prior latest.pt intact.
  If interruption follows the latest commit but precedes best or history
  export, the next session regenerates them from latest.pt.
- Only resume a checkpoint created by this runner. Start a new output folder
  and give the prior latest.pt as the resume input; it is never rewritten.
  Different input data or settings, gap in epoch history, or mismatched
  protocol fingerprint stop the resume. Rebuild all inputs from the same kit.
- Download latest.pt, best.pt and history.csv from Kaggle Output or save them
  to separately approved, durable private storage before ending the session.
  A live Kaggle working directory is not itself an off-session backup. These
  checkpoints can be hundreds of MB; do not send them into the Dot chat.
- At 60 epochs only, score the selected checkpoint on the same four internal
  validation images. Average overlapping tile probabilities, threshold at
  >0.5 and mask to the valid retinal region. Report per-image and mean Dice
  and foreground IoU, not the paper's unspecified mIoU. Official test IDs
  01–20 are not used. No proposed seam or topology loss is implemented.

## Validation actually completed
The offline CPU dry run rechecked data roles, file hashes, and array shapes
against the existing verified DRIVE input tree. Dummy tests check resume
metadata, continuity and earlier-epoch ties, an interrupted atomic save,
foreground counts, overlap averaging, and rejection of missing coverage.
The full model training, CUDA checkpoint serialization and a real GPU
save/resume cycle have not been executed. The first authorized segment should
verify the actual saved files before committing to the remaining epochs.
