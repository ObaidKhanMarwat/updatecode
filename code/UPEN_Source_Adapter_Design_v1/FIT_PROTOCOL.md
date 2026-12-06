# Pre-fit source screen
16 fit eyes only, at 12,000 paired source pixels per eye, selected uniformly
inside field-of-view with per-eye fixed seeds. Four source development eyes
untouched by fit; no CHASE or official test labels read. No edits to backbone.
Two nominal predictions per camera realization, for two camera realizations.
Regularized logistic heads correct the short-view logit. Fixed probability
threshold 0.5 (for masks), 2048-bin AP also measured.

The full six-column head uses primary logit, disagreement with secondary,
disagreement magnitude, predicted local support-width proxy and its interaction
with disagreement, plus intercept. The candidate also uses precisely paired
stress locations where the original primary prediction scored correct-class
probability >=0.8 and the magnified one <0.65: teach the magnified corrected
probability to match the accurate original frozen probability. Weight 0.08,
L2 weight 0.002. Same-capacity controls omit the pair loss or use a hard
label on the exact same pixels with the same weight. Other controls:
ordinary two-logit stack, fixed single views, mean, union, simple cross-scale
centerline transfer. Same cached predictions for every two-view policy.

Pass for further investigation only if candidate exceeds best magnified
control by at least one Dice point, lifts at least three of four eyes,
does not lower AP, loses no more than one precision point against that
control, and loses no more than one Dice point against the strongest native
control. No inferential statistics with only four development eyes. If failed,
do not change tests or open independent data. This screen does not claim
improved connectivity: separate path metrics and an untouched dataset would
be required for a publishable claim.
