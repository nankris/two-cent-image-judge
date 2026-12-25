"""Render publication tables directly from saved summaries."""
import os
import csv,json,sys,shutil
from pathlib import Path
sys.path.insert(0, os.environ.get('TABLE_TOOLS', ''))  # optional table2png helper directory
from table2png import render_table
HERE=Path(__file__).resolve().parent
s=json.loads((HERE/'results/summary.json').read_text()); old=json.loads((HERE.parent/'results/summary.json').read_text())
OUT=HERE/'results'
def table(name,header,rows,title,footnote):
 with open(OUT/(name+'.csv'),'w') as f:
  w=csv.writer(f);w.writerow(header);w.writerows(rows)
 render_table(header,rows,str(OUT/(name+'.png')),title=title,footnote=footnote,width=1000)
rows=[]
for a,label in [('d1','d1 3B'),('qwen3-vl-2b','Qwen3-VL 2B'),('siglip-zs','SigLIP2 zero-shot'),('siglip-probe','SigLIP2 probe'),('dit-ft','DiT fine-tuned'),('d1-omni','d1-omni 600M')]:
 m=old['arms'][a]; f=m['macro_f1'];rows.append([label,str(m['n']),f"{100*m['acc'][0]:.1f}%",f'{f[0]:.3f} [{f[1]:.3f}, {f[2]:.3f}]'])
table('document_core',['Setup','Pages','Accuracy','Macro-F1 [95% CI]'],rows,'The original matched core','Historical results; 2,000 stratified bootstrap draws. Qwen excludes three failed requests.')
rows=[]
for a,label in [('siglip-zs','Unchanged zero-shot'),('temperature','Temperature only'),('bias','Label offsets only'),('temperature_bias','Temperature + offsets'),('siglip-probe','Trained image-feature probe')]:
 m=s['partitions']['remainder']['arms'][a];lo,hi=m['macro_f1_ci95'];rows.append([label,f"{m['correct']}/480",f"{m['macro_f1']:.3f} [{lo:.3f}, {hi:.3f}]",f"{m['nll']:.3f}"])
table('document_ablation',['Setup','Correct','Macro-F1 [95% CI]','Log loss'],rows,'What changes on the remaining 480 pages?','Transforms fitted on 160 core pages. Probe used 800 training + 400 validation pages. Lower log loss is better.')
r=s['routing']['siglip-probe'];lo,hi=r['wilson_ci95']
rows=[['Cutoff chosen on core',f"{r['threshold']:.3f}"],['Core accepted / correct',f"{r['core_accepted']} / {r['core_correct']}"],['Remaining pages accepted',f"{r['test_accepted']} / 480 ({100*r['test_coverage']:.1f}%)"],['Accepted accuracy',f"{100*r['test_accuracy']:.1f}% [{100*lo:.1f}, {100*hi:.1f}]"],['Blank/noise controls accepted',f"{sum(x['accepted'] for x in r['controls'])} / {len(r['controls'])}"]]
table('document_routing',['Probe confidence policy','Result'],rows,'Confidence filters errors—and lets blank pages through','Cutoff targets 90% empirical core accuracy with at least 30 accepted pages. Interval is Wilson 95%.')
