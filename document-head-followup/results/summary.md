# Follow-up results

The trained SigLIP head retains an advantage on the 480 pages outside the historical core. Correcting class-score offsets recovers part of the zero-shot deficit. A transferred confidence cutoff improves accepted document accuracy but accepts every saved blank/noise control.

## Frozen decisions

- Remainder probe advantage: supported under the exploratory rule, +23.51 macro-F1 points, paired 95% CI [19.32, 27.94].
- Offset-only improvement: supported under the exploratory rule, +9.45 points [5.87, 13.20]. Temperature alone preserves all predictions. Adding temperature to offsets gives +9.24 points [5.73, 12.91].
- At least 90% accepted accuracy: unresolved. Probe cutoff 0.757564 accepts 283/480, with 260 correct: 91.87% [88.10, 94.52], Wilson 95%. All six invalid controls pass. Zero-shot has no qualifying core cutoff.

The probe scores 0.7675 on the remainder versus 0.5324 for zero-shot and 0.6269 for offset-only correction. The probe corrects 126 zero-shot errors and introduces 27 errors, net 99 additional correct predictions. It retains a 14.07-point F1 lead [9.87, 18.31] over offsets, with a larger label budget and a different classifier.

## Interpretation boundaries

This is a retrospective saved-output experiment. The 160-page core fits transformations and chooses cutoffs; the remaining 480 are excluded from those fits. Historical predictions were already available. There is no fresh model inference, newly sampled test set, repeated training seed, or controlled architectural comparison. Conditional bootstrap intervals use 5,000 class-stratified paired draws, seed 20261024, with no multiplicity correction. The classification score corrections do not establish why the original scores were biased. The probe and offsets have unequal label budgets.

## Artifacts and checks

`summary.json` contains exact numbers, fitted parameters, per-class outcomes, ECE sensitivity and input hashes. `predictions.jsonl` contains every output; `bootstrap.npz` contains uncertainty draws. The three CSV/PNG pairs are publication tables, visually inspected. `validation.json` records independent sklearn F1/log-loss checks and artifact checks.

The timing pilot used 100 bootstrap draws, 0.193 seconds and 82.1 MB peak RSS. The final run used 3.419 seconds and 83.1 MB peak RSS, at most two numerical threads. These are analysis timings, not image-model performance measurements.
