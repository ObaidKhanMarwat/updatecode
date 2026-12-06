# Prespecified RETA development audit
Frozen Little W-Net (released DRIVE-only checkpoint), 512 RGB preprocessing,
four flips, fixed .5 cutoff, native mask coordinates. Run on the hash-selected
12 RETA training images. Compare raw and existing source-RGB matching without
target parameters. Record per-eye Dice, precision and recall, and frozen
label-defined positive path connectivity. Use same reference path extractor
as source DRIVE audit with fixed native-pixel settings (not physical caliber).
No negative-path claims with a single annotation unless independently checked.

Transfer of mechanism: on fixed reference paths only, compare strong localized
vessel contrast suppression and same-count/off-vessel edits on raw RGB. Pre-
score site selection; report any eye with <4 eligible edits as excluded only
from the perturbation endpoint. Signed matched-control effect computed per eye,
not independent paths. Record all images and inclusion counts. These are fresh
development images, not independent final testing. Neither U-PEN nor the W-Net
is retrained, and no operating points are selected on RETA.
