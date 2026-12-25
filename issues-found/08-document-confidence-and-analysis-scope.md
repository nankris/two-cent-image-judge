# Confidence extraction and retrospective analysis scope

**What.** Qwen's saved probabilities use first-label-token evidence and prefix splitting, whereas d1 supplies choice probabilities. The original core was source ordered and reduced after the initial design. A low confidence-error score does not validate rejection of invalid scans.

**Evidence.** `_shared/vdec.py` constructs the token proxy; `code/prep_data.py` assigns source-ordered IDs; the root README records sample reductions. The stored blank controls contain confident predictions without valid document labels.

**Impact.** The original calibration difference describes the two extraction pipelines, not an intrinsic model property. The small core cannot support general model rankings or production confidence cutoffs. An interval above zero is weaker than an interval above a ten-point margin.

**Fix/status.** The rewritten article distinguishes these claims. `document-head-followup/` measures the supervised/zero-shot gap on the remaining pages, tests score transformations fitted only on the core, and evaluates frozen confidence cutoffs on the remainder and saved invalid-input controls. Those analyses are retrospective and use conditional, unadjusted intervals. Complete-label Qwen scoring, d1 option-order controls, source separation and new model seeds remain untested; no calibration-superiority or deployment-readiness claim is made.
