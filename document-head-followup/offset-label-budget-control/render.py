"""Render the control table from summary.json."""
import os
import json,sys
from pathlib import Path
sys.path.insert(0, os.environ.get('TABLE_TOOLS', ''))  # optional table2png helper directory
from table2png import render_table
H=Path(__file__).resolve().parent; s=json.loads((H/'summary.json').read_text())
rows=[['Unchanged zero-shot','0',f"{s['zero_shot_f1_640']:.3f}",'—']]
for n,b in s['by_labels'].items():
 lo,hi=b['probe_minus_offsets_ci95']; rows.append([f'Label offsets',n,f"{b['mean_f1']:.3f} ({b['min_f1']:.3f}–{b['max_f1']:.3f})",f"{100*b['probe_minus_offsets']:.1f} [{100*lo:.1f}, {100*hi:.1f}]"])
rows.append(['Trained probe','800 (+400 to pick regularization)',f"{s['probe_f1_640']:.3f}",'0'])
render_table(['Setup','Labels used','Macro-F1, all 640 pages','Probe minus setup, points [95% CI]'],rows,str(H/'offset_label_budget.png'),title='More labels did not help the offset correction',footnote='Offsets refit on held-out folds, 20 repeats; range is across repeats. Interval: 2,000 class-stratified bootstrap draws.',width=1000)
import csv; csv.writer(open(H/'offset_label_budget.csv','w')).writerows([['setup','labels','macro_f1','probe_minus_setup']]+rows)
