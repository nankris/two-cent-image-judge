# Number audit — document post (2026-10-26)

48 claims checked against saved raw outputs by `number_audit_2026-10-26.py` (independent recomputation; fresh bootstrap seed 777, 5,000 draws, so recomputed CI endpoints agree within ~0.8 points rather than exactly). Mismatches found: 0. Items fixed in the post: wording only (see REVIEW), no numeric changes.

| claim | value in post | source file | recomputed | status |
|---|---|---|---|---|
| core d1: n / accuracy / macro-F1 (image PNG) | 160  / 58.8% / 0.606 | `results/raw/d1.jsonl; results/summary.json` | 160 / 58.8% / 0.606 | OK |
| core d1-omni: n / accuracy / macro-F1 (image PNG) | 160  / 10.0% / 0.048 | `results/raw/d1-omni.jsonl; results/summary.json` | 160 / 10.0% / 0.048 | OK |
| core qwen3-vl-2b: n / accuracy / macro-F1 (image PNG) | 157  / 61.1% / 0.598 | `results/raw/qwen3-vl-2b.jsonl; results/summary.json` | 157 / 61.1% / 0.598 | OK |
| core siglip-zs: n / accuracy / macro-F1 (image PNG) | 160  / 46.2% / 0.436 | `results/raw/siglip-zs.jsonl; results/summary.json` | 160 / 46.2% / 0.436 | OK |
| core siglip-probe: n / accuracy / macro-F1 (image PNG) | 160  / 74.4% / 0.735 | `results/raw/siglip-probe.jsonl; results/summary.json` | 160 / 74.4% / 0.735 | OK |
| core dit-ft: n / accuracy / macro-F1 (image PNG) | 160  / 91.9% / 0.919 | `results/raw/dit-ft.jsonl; results/summary.json` | 160 / 91.9% / 0.919 | OK |
| core d1 ECE (15 bins; in table image) | 0.154 | `results/raw; _shared/stats.py` | 0.154 | OK |
| core d1-omni ECE (15 bins; in table image) | 0.294 | `results/raw; _shared/stats.py` | 0.294 | OK |
| core qwen3-vl-2b ECE (15 bins; in table image) | 0.311 | `results/raw; _shared/stats.py` | 0.311 | OK |
| core siglip-zs ECE (15 bins; in table image) | 0.075 | `results/raw; _shared/stats.py` | 0.075 | OK |
| core siglip-probe ECE (15 bins; in table image) | 0.096 | `results/raw; _shared/stats.py` | 0.096 | OK |
| core dit-ft ECE (15 bins; in table image) | 0.101 | `results/raw; _shared/stats.py` | 0.101 | OK |
| core paired macro-F1 d1 - siglip-zs (points) [CI] | 17.0 [9.0, 24.7] | `results/summary.json (stored); recompute seed 777, 5000 draws` | 17.0 [8.7, 24.9] n=160 | OK |
| core paired macro-F1 d1 - qwen3-vl-2b (points) [CI] | 1.3 [-6.6, 8.8] | `results/summary.json (stored); recompute seed 777, 5000 draws` | 1.3 [-6.4, 8.6] n=157 | OK |
| core paired macro-F1 siglip-probe - d1 (points) [CI] | 12.9 [5.5, 22.1] | `results/summary.json (stored); recompute seed 777, 5000 draws` | 12.9 [5.2, 21.7] n=160 | OK |
| probe correct on remainder | 369 / 480 | `raw siglip-probe.jsonl` | 369 | OK |
| zero-shot correct on remainder | 270 / 480 | `raw siglip-zs.jsonl` | 270 | OK |
| probe fixed zero-shot errors (remainder) | 126 | `raw` | 126 | OK |
| probe broke zero-shot-correct (remainder) | 27 | `raw` | 27 | OK |
| net gain | 99 pages | `raw` | 99 | OK |
| remainder zero-shot macro-F1 | 0.532 | `raw` | 0.532 | OK |
| remainder probe macro-F1 | 0.768 | `raw` | 0.7675 | OK |
| probe - zero-shot, remainder (points) [CI] | 23.5 [19.3, 27.9] | `document-head-followup/results/summary.json` | 23.5 | OK |
|   CI recompute (fresh seed) | [19.3, 27.9] | `bootstrap seed 777` | [19.4, 27.9] | OK |
| full 640 probe / zero-shot macro-F1 | 0.760 / 0.510 | `raw` | 0.760 / 0.510 | OK |
| zero-shot core macro-F1 0.436 vs remainder 0.532 | 0.436 -> 0.532 | `raw` | 0.436 -> 0.532 | OK |
| label offsets, remainder macro-F1 (refit on core) | 0.627 | `refit from raw` | 0.6269 | OK |
| label offsets correct | 305 / 480 | `refit` | 305 | OK |
| offsets gain over zero-shot (points) | 9.4 [5.9, 13.2] | `summary.json; refit` | 9.4 | OK |
|   CI recompute | [5.9, 13.2] | `seed 777` | [5.9, 13.1] | OK |
| probe - offsets (points) | 14.1 [9.9, 18.3] | `summary.json; refit` | 14.1 | OK |
|   CI recompute | [9.9, 18.3] | `seed 777` | [9.9, 18.2] | OK |
| 15-bin ECE zero-shot -> offsets (remainder) | 0.056 -> 0.151 | `refit` | 0.056 -> 0.151 | OK |
| reports: zero-shot vs probe correct of 30 | 21 vs 14 | `raw` | 21 vs 14 | OK |
| resumes: zero-shot vs probe correct of 30 | 12 vs 27 | `raw` | 12 vs 27 | OK |
| probe cutoff chosen on core | 0.758 | `summary.json routing` | 0.7576 | OK |
| core accepted / correct | 91 / 82 | `raw` | 91 / 82 | OK |
| remainder accepted / correct / coverage / accuracy | 283 / 260 / 59.0% / 91.9% | `raw` | 283 / 260 / 59.0% / 91.9% | OK |
| Wilson 95% interval | 88.1-94.5% | `raw` | 88.1-94.5% | OK |
| controls accepted by probe cutoff | 6 of 6 (white 97.4%) | `results/raw/siglip_controls.jsonl` | 6 of 6; white 97.4% | OK |
| zero-shot has no qualifying cutoff | none | `raw` | 0 qualifying | OK |
| pages / classes / per-class on remainder | 640; 16; 480 remainder = 30/class | `manifest.csv` | 640; 16; 480; {np.int64(30)} | OK |
| Qwen completed core pages / failed | 157 / 3 | `raw qwen3-vl-2b.jsonl` | 157 / 3 | OK |
| 5,000 bootstrap draws | 5000 | `summary.json` | 5000 | OK |
| probe training/validation labels | 800 / 400 | `README.md pre-registration; code/prep_data.py` | documented | OK (documentation, not recomputable offline) |
| 512 px cap for d1/Qwen; SigLIP/DiT own processors on originals | 512; originals | `code/score.py:87, _shared/vdec.py, code/run_torch_arms.py (img() opens original)` | documented | OK (code read) |
| subtitle length (<=190) | <=190 | `post.final.md` | 174 | OK |
| stored probe-zs diff & CI | 0.2351 [0.1932, 0.2794] | `document-head-followup/results/summary.json` | 0.2351 | OK |

New numbers from the second-pass control (`document-head-followup/offset-label-budget-control/summary.json`):

| claim | value in post | recomputed | status |
|---|---|---|---|
| offsets F1 at 160/320/480 labels | 0.609 at each | 0.609 / 0.608 / 0.609 | OK |
| probe minus 480-label offsets | 15.2 [11.6, 18.8] | 15.2 [11.6, 18.8] | OK |
| zero-shot / probe on 640 | 0.510 / 0.760 | audited above | OK |
