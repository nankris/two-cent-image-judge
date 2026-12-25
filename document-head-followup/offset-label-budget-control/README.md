# Label-budget-matched offset baseline

Question: the trained probe saw 800 labelled pages (plus 400 to choose regularization), while the label-offset correction was fitted on only 160. Is the remaining probe advantage just a larger label budget?

Design (frozen in `PLAN.md`, section "2026-10-26 second pass", before scoring): pool all 640 saved pages; 4 stratified folds (10 pages per class each), 20 random repeats (seed 20261026); refit per-label offsets (same objective as the main analysis) on 10, 20 or 30 labelled pages per class, then predict the held-out fold. Macro-F1 is computed on the pooled out-of-fold predictions for all 640 pages. The probe's saved predictions are unchanged.

Result (`summary.json`): offsets reach 0.609 macro-F1 at 160, 320 and 480 labels (0.608–0.609 mean; each setting varies 0.600–0.619 across repeats). Zero-shot is 0.510, the probe 0.760. Probe minus 480-label offsets: 15.2 points [11.6, 18.8]. Frozen rule outcome: **gap persists** (lower bound above 5 points). The curve does not rise with more labels (the monotone-rise check is false), so label offsets saturate near +10 points; more labels do not help this 16-parameter correction.

Limits: the probe still had more labels than 480; folds reuse the same 640 pages so repeats are not independent; intervals condition on saved outputs; 16 offsets cannot capture feature-level errors, so this says nothing about a richer calibration model (e.g. a full linear map on the SigLIP logits) trained on the same labels.

Files: `run.py` (analysis, ~7 s, 2 threads), `render.py` (table), `summary.json`, `oof_predictions.jsonl` (all out-of-fold predictions), `bootstrap.npz`, `offset_label_budget.{csv,png}`.
Reproduce: `OMP_NUM_THREADS=2 python document-head-followup/offset-label-budget-control/run.py` from the repo root.
