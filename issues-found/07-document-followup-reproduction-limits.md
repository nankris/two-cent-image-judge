# Historical image and embedding artifacts are absent

**What.** The current checkout contains the document manifest and saved predictions, but not the referenced original scans or SigLIP embedding caches. The historical review's statement that all image files existed describes an earlier environment.

**Evidence.** `data/` contains only `manifest.csv`; no `results/cache/` embeddings are present. `code/run_torch_arms.py` expects these embeddings or the referenced scan files. Model revisions were not pinned in the original runner.

**Impact.** The saved-output analyses are reproducible, but fresh image inference, training-size curves, repeated probe fits, near-duplicate checks and matched preprocessing cannot be reconstructed offline from this checkout alone.

**Status.** The new `document-head-followup/` explicitly limits itself to saved outputs, records input hashes and stores all transformed scores. It does not claim repeated model inference or fresh training. Historical artifacts are unchanged. Recovering data and model provenance remains necessary before new image-model comparisons.

**Figure tooling.** The first table render failed because the shared renderer's `puppeteer-core` dependency was absent. Installing the dependencies declared by its package manifest repaired rendering. No numerical analysis failed or required a changed decision rule.
