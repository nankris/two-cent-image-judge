# Offset correction versus probe: unequal label budgets

**What.** The earlier document follow-up compared a probe trained on 800 labelled pages (plus 400 used to choose regularization) with a label-offset correction fitted on 160. The gap between them could be a label-budget artefact.

**Check.** A label-budget-matched control (`document-head-followup/offset-label-budget-control/`) refit offsets with 160, 320 and 480 labels using held-out folds. Offsets plateau at 0.609 macro-F1; the probe stays 15.2 points higher [11.6, 18.8]. The frozen rule outcome is "gap persists".

**Residual limit.** The probe still had more labels than 480, and the control does not try a richer calibration model (such as a full linear map) at the same budget.

**Number audit.** 48 quoted numbers were recomputed from raw outputs (`verification/number_audit_2026-10-26.md`); no numeric mismatches. Wording fixes only: "the probe used 1,200 labels" style phrasing was avoided because 400 pages only chose regularization; "explains part of the deficit" softened to "recovered part of the gap".
