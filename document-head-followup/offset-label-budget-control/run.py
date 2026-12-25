"""Label-budget-matched offset baseline on saved zero-shot scores; no model calls."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='2'
import csv,json,sys,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).parent
sys.path.insert(0,str(ROOT/'code')); from labels import KEYS
t0=time.perf_counter()
man=list(csv.DictReader(open(ROOT/'data/manifest.csv')))
rows=sorted([r for r in man if r['split']=='test'],key=lambda r:r['id'])
y=np.array([KEYS.index(r['label']) for r in rows]); ids=[r['id'] for r in rows]
def load(arm):
 rec={r['id']:r for r in map(json.loads,open(ROOT/f'results/raw/{arm}.jsonl')) if 'probs' in r and not r.get('error')}
 return np.array([[rec[i]['probs'][k] for k in KEYS] for i in ids])
zs=load('siglip-zs'); pr=load('siglip-probe'); logp=np.log(np.clip(zs,1e-12,1))
def fit(ix):
 def obj(b):
  b=b-b.mean(); z=logp[ix]+b
  return float(np.mean(logsumexp(z,axis=1)-z[np.arange(len(ix)),y[ix]])+0.01*np.mean(b*b))
 o=minimize(obj,np.zeros(16),method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-12}); assert o.success
 return o.x-o.x.mean()
def f1(a,b):
 cm=np.bincount(a*16+b,minlength=256).reshape(16,16); den=cm.sum(0)+cm.sum(1)
 return float(np.divide(2*np.diag(cm),den,out=np.zeros(16),where=den>0).mean())
R=20; sizes=[10,20,30]; rng=np.random.default_rng(20261026)
preds={s:np.zeros((R,640),int) for s in sizes}
for r in range(R):
 fold=np.zeros(640,int)
 for k in range(16):
  ix=rng.permutation(np.where(y==k)[0]); fold[ix]=np.arange(40)//10
 for f in range(4):
  test=np.where(fold==f)[0]; pool=np.where(fold!=f)[0]
  for s in sizes:
   tr=np.concatenate([rng.permutation(pool[y[pool]==k])[:s] for k in range(16)])
   preds[s][r,test]=(logp[test]+fit(tr)).argmax(1)
f1s={s:[f1(y,preds[s][r]) for r in range(R)] for s in sizes}
acc={s:[float((preds[s][r]==y).mean()) for r in range(R)] for s in sizes}
pf=f1(y,pr.argmax(1)); zf=f1(y,zs.argmax(1))
groups=[np.where(y==k)[0] for k in range(16)]
D=2000; bs={'probe':[],'zs':[],**{s:[] for s in sizes}}
for _ in range(D):
 smp=np.concatenate([rng.choice(g,len(g)) for g in groups])
 bs['probe'].append(f1(y[smp],pr[smp].argmax(1))); bs['zs'].append(f1(y[smp],zs[smp].argmax(1)))
 for s in sizes: bs[s].append(np.mean([f1(y[smp],preds[s][r][smp]) for r in range(R)]))
bs={k:np.array(v) for k,v in bs.items()}
pc=lambda a:np.percentile(a,[2.5,97.5]).tolist()
res={'design':'4-fold stratified, 20 repeats, offsets fit on 10/20/30 labelled pages per class, evaluated on held-out folds over all 640 pages','seed':20261026,'bootstrap_draws':D,
 'zero_shot_f1_640':zf,'probe_f1_640':pf,'probe_minus_zs':{'diff':pf-zf,'ci95':pc(bs['probe']-bs['zs'])},'by_labels':{}}
for s in sizes:
 m=float(np.mean(f1s[s])); d=pf-m; ci=pc(bs['probe']-bs[s]); g=m-zf
 res['by_labels'][str(16*s)]={'mean_f1':m,'min_f1':min(f1s[s]),'max_f1':max(f1s[s]),'mean_accuracy':float(np.mean(acc[s])),'f1_ci95':pc(bs[s]),
  'gain_over_zs':g,'gain_ci95':pc(bs[s]-bs['zs']),'probe_minus_offsets':d,'probe_minus_offsets_ci95':ci}
d=res['by_labels']['480']
res['decision']='gap largely supervision budget' if d['probe_minus_offsets']<=0.05 else 'gap persists' if d['probe_minus_offsets_ci95'][0]>0.05 else 'unresolved'
means=[res['by_labels'][str(16*s)]['mean_f1'] for s in sizes]; res['monotone_rise']=bool(means[0]<means[1]<means[2])
res['runtime_seconds']=time.perf_counter()-t0
(OUT/'summary.json').write_text(json.dumps(res,indent=2)+'\n')
with open(OUT/'oof_predictions.jsonl','w') as f:
 for r in range(R):
  for s in sizes: f.write(json.dumps({'repeat':r,'labels':16*s,'pred':[KEYS[i] for i in preds[s][r]]})+'\n')
np.savez_compressed(OUT/'bootstrap.npz',**{str(k):v for k,v in bs.items()})
print(json.dumps(res,indent=1))
