# Matched-local-perturbation fine-tuning pilot, development only
Motivation: frozen U-PEN lost 9 of 70 checked positive connections versus
an identical off-vessel perturbation, with a loss in each of the four DRIVE
development eyes. Little W-Net lost five on exactly the same intervention.
This supports sensitivity to the controlled local edit, not real camera causality.

Use only 16 DRIVE training eyes for training. Hold out the same four development
eyes and locked 70 intervention checks. Construct clear/on-vessel/off-vessel
triplets from the same source image; the last two use exact equal RGB edits.
The edit is geometry preserving and local; do not use external data.
Three arms have exactly the same 64 updates, same 2 paths per update, same
weights at start, same three input views, frozen backbone, and same last-decoder
trainable parameter set (604,938 parameters). Training dose .50. Evaluate
strong on/off .70, plus .35 and clear, on the locked 70 development paths;
monitor predeclared negative pairs and both native and stressed whole-image
precision, recall and Dice. No new method parameters at inference.

A: masked Dice+BCE, averaged across three views.
B: A plus 0.20 × absolute positive-path bottleneck penalty on the on-vessel view.
C: A plus 0.10 × absolute term and 0.10 × max(0, stopgrad(off-vessel path
bottleneck) - on-vessel bottleneck). Use the same points on both views.
Ordinary augmentation (A), same-budget absolute path supervision (B), and
the strongest eligible frozen RGB control are explicit controls. MaskVSC
(10.1109/TMI.2025.3538336) already uses synthetic breaks and topology loss;
the proposed difference is an exactly edit-matched off-vessel reference.
Novelty and generalization are not assured.

Pass only if C yields >=3 more connected paths under stronger on-vessel
stress than the best control, wins on >=3 eyes, adds no new checked negatives
versus that control and reduces neither clear nor stressed mean Dice by more
than 1 point relative to the best competing score at that view. Do not tune
after seeing the results or access an independent test in this cell.
