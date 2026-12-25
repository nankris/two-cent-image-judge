# What training changes in document classification

Three CPU experiments extend the saved document predictions: a 480-page remainder check, a class-offset versus temperature ablation, and a frozen confidence-cutoff transfer test. They do not invoke models or require original scans. See [the frozen plan](../PLAN.md) for hypotheses, margins, power approximations and budgets.

## Reproduce

From the repository root, with Python, NumPy and SciPy installed:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
  python document-head-followup/analyze.py --output reproduced
```

Outside this workspace, use your Python executable and omit the resource wrapper; retain the two-thread environment. Exact library versions are saved in the summary. The script takes only the manifest and the five named saved-output files, whose SHA256 hashes are recorded. No network or credentials are needed.

The first ten manifest IDs per class make up the historical 160-page core. Each other page belongs to the 480-page remainder. The core fits the new score transforms and selects confidence cutoffs. The remainder evaluates them. All classes and all original supervised/zero-shot predictions are retained. Temperature-only must preserve every argmax; input labels, probability sums and partitions are asserted.

## Artifacts

- `pilot/`: a timing pilot with 100 bootstrap draws; its numerical outputs are not publication estimates.
- `results/summary.json`: 5,000-draw estimates, intervals, parameters, per-class corrections, routing outcomes, input hashes and runtime/RSS.
- `results/predictions.jsonl`: all 640 aligned labels, partitions and per-arm probability vectors, including the fitted score transforms.
- `results/bootstrap.npz`: paired bootstrap macro-F1 draws for each partition and arm.
- `render.py`: builds the publication tables from the summary and historical core results.
- `results/*.csv` and `results/*.png`: tables and figures.

## What these experiments can establish

This is retrospective analysis of already collected benchmark outputs. The remainder is held out from fitting the new transforms, but was not hidden from the original evaluation. Bootstrap intervals resample pages within each class and condition on the fitted classifier and score transforms; they omit training-sample uncertainty, related documents, and model/prompt variation. The comparisons are exploratory, without multiplicity adjustment.

Class offsets alter the relative preference for labels; temperature scales all log scores uniformly and cannot change the winning label. Offset improvements identify a correctable score bias, not its cause. The existing probe also changes the feature-to-label boundary and has a larger supervision budget, so a residual gap cannot be attributed solely to richer features.

The routing cutoff targets 90% empirical accuracy on at least 30 core pages. Its Wilson interval on the remainder measures in-domain accepted accuracy, not robustness to invalid scans. Blank/noise controls are six constructed inputs, not a representative out-of-distribution dataset. No production safety claim follows from this exercise.

The recorded analysis environment is Python 3.12.15, NumPy 2.5.4 and SciPy 1.18.1. Rendering additionally uses the shared `table2png.py` helper, Node, Chrome and its declared `puppeteer-core` dependency. Historical float probability sums differ from one by at most 0.000000209; independent log-loss checks agree within 0.000001 without altering saved probabilities.
