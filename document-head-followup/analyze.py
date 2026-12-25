"""Retrospective, frozen score-transform and routing experiments; no model calls."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[key]='2'
os.environ['TOKENIZERS_PARALLELISM']='false'
import argparse,csv,hashlib,json,time,resource,sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code')); from labels import KEYS
sys.path.insert(0,str(ROOT)); from _shared.stats import ece
p=argparse.ArgumentParser(); p.add_argument('--draws',type=int,default=5000); p.add_argument('--output',default='results'); args=p.parse_args()
OUT=Path(__file__).parent/args.output; OUT.mkdir(exist_ok=True)
t0=time.perf_counter()
man=list(csv.DictReader(open(ROOT/'data/manifest.csv')))
rows=sorted([r for r in man if r['split']=='test'],key=lambda r:r['id'])
y=np.array([KEYS.index(r['label']) for r in rows]); ids=[r['id'] for r in rows]
core=np.concatenate([np.where(y==k)[0][:10] for k in range(16)]); rem=np.array(sorted(set(range(640))-set(core)))
assert len(rows)==640 and len(core)==160 and len(rem)==480 and not set(core)&set(rem)
inputs=['data/manifest.csv','results/raw/siglip-zs.jsonl','results/raw/siglip-probe.jsonl','results/raw/dit-ft.jsonl','results/raw/siglip_controls.jsonl']
P={}
for arm in ['siglip-zs','siglip-probe','dit-ft']:
 records={r['id']:r for r in map(json.loads,open(ROOT/f'results/raw/{arm}.jsonl')) if 'probs' in r and not r.get('error')}
 assert all(records[r['id']]['label']==r['label'] for r in rows)
 a=np.array([[records[i]['probs'][k] for k in KEYS] for i in ids]); assert np.isfinite(a).all() and (a>=0).all() and np.allclose(a.sum(1),1,atol=1e-5)
 assert all(KEYS[a[j].argmax()]==records[i]['pred'] for j,i in enumerate(ids))
 P[arm]=a
logp=np.log(np.clip(P['siglip-zs'],1e-12,1))
fits={}
for name,use_t,use_b in [('temperature',True,False),('bias',False,True),('temperature_bias',True,True)]:
 def unpack(v):
  T=np.exp(v[0]) if use_t else 1.; b=v[int(use_t):] if use_b else np.zeros(16); return T,b-b.mean()
 def objective(v):
  T,b=unpack(v); z=logp[core]/T+b
  return float(np.mean(logsumexp(z,axis=1)-z[np.arange(160),y[core]])+0.01*np.mean(b*b))
 init=np.zeros(int(use_t)+16*int(use_b)); bounds=([(-4,4)] if use_t else [])+([(None,None)]*16 if use_b else [])
 opt=minimize(objective,init,method='L-BFGS-B',bounds=bounds,options={'maxiter':1000,'ftol':1e-12})
 assert opt.success,opt.message
 T,b=unpack(opt.x); P[name]=softmax(logp/T+b,axis=1)
 fits[name]={'temperature':float(T),'bias':dict(zip(KEYS,b.tolist())),'objective':float(opt.fun),'success':bool(opt.success),'iterations':int(opt.nit)}
assert np.array_equal(P['temperature'].argmax(1),P['siglip-zs'].argmax(1))
def f1(a,b):
 cm=np.bincount(a*16+b,minlength=256).reshape(16,16); den=cm.sum(0)+cm.sum(1)
 return float(np.divide(2*np.diag(cm),den,out=np.zeros(16),where=den>0).mean())
def metrics(a,ix):
 pred=a[ix].argmax(1); conf=a[ix].max(1); correct=pred==y[ix]
 return {'n':len(ix),'correct':int(correct.sum()),'accuracy':float(correct.mean()),'macro_f1':f1(y[ix],pred),'nll':float(-np.log(np.clip(a[ix,np.array(y[ix])],1e-12,1)).mean()),'ece':{str(b):ece(conf,correct,b) for b in [5,10,15,20]}}
summary={'design':'Retrospective saved-output experiments; core used for fitting, remainder for evaluation','bootstrap_draws':args.draws,'fits':fits,'partitions':{},'input_sha256':{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in inputs}}
rng=np.random.default_rng(20261024); draws={}
for part,ix in [('core',core),('remainder',rem),('full',np.arange(640))]:
 arms=list(P) if part=='remainder' else ['siglip-zs','siglip-probe','dit-ft']
 stats={a:metrics(P[a],ix) for a in arms}; bs={a:[] for a in arms}; groups=[ix[y[ix]==k] for k in range(16)]
 for _ in range(args.draws):
  sample=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
  for a in arms: bs[a].append(f1(y[sample],P[a][sample].argmax(1)))
 for a in arms:
  draws[part+'_'+a]=np.array(bs[a]); stats[a]['macro_f1_ci95']=np.percentile(bs[a],[2.5,97.5]).tolist()
 comparisons={}
 for a,b in [('siglip-probe','siglip-zs')]+([('bias','siglip-zs'),('temperature_bias','siglip-zs'),('siglip-probe','bias')] if part=='remainder' else []):
  d=np.array(bs[a])-bs[b]; ci=np.percentile(d,[2.5,97.5]).tolist(); comparisons[a+'_minus_'+b]={'difference':stats[a]['macro_f1']-stats[b]['macro_f1'],'ci95':ci,'positive_ci':bool(ci[0]>0)}
 summary['partitions'][part]={'arms':stats,'comparisons':comparisons}
# Mechanism diagnostics are descriptive, with every class retained.
class_rows=[]
for k in range(16):
 ix=rem[y[rem]==k]; z=P['siglip-zs'][ix].argmax(1)==k; q=P['siglip-probe'][ix].argmax(1)==k
 class_rows.append({'class':KEYS[k],'n':len(ix),'zero_shot_correct':int(z.sum()),'probe_correct':int(q.sum()),'probe_fixes':int((~z&q).sum()),'probe_regressions':int((z&~q).sum())})
summary['class_diagnostics']=class_rows
controls=list(map(json.loads,open(ROOT/'results/raw/siglip_controls.jsonl')))
def wilson(k,n):
 if not n:return [None,None]
 z=1.95996398454; mid=(k/n+z*z/(2*n))/(1+z*z/n); half=z*np.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/(1+z*z/n); return [mid-half,mid+half]
summary['routing']={}
for arm in ['siglip-zs','siglip-probe']:
 a=P[arm]; c=a.max(1); correct=a.argmax(1)==y; thresholds=[]
 for threshold in sorted(set(c[core])):
  chosen=core[c[core]>=threshold]
  if len(chosen)>=30 and correct[chosen].mean()>=.9: thresholds.append(float(threshold))
 if not thresholds: summary['routing'][arm]={'available':False}; continue
 threshold=thresholds[0]; chosen=rem[c[rem]>=threshold]; kc=int(correct[chosen].sum()); interval=wilson(kc,len(chosen))
 ctrl=[{'id':r['id'],'confidence':max(r['probs'].values()),'accepted':max(r['probs'].values())>=threshold} for r in controls if r['arm']==arm]
 summary['routing'][arm]={'available':True,'threshold':threshold,'core_accepted':int((c[core]>=threshold).sum()),'core_correct':int(correct[core[c[core]>=threshold]].sum()),'test_accepted':len(chosen),'test_correct':kc,'test_coverage':len(chosen)/480,'test_accuracy':kc/len(chosen) if len(chosen) else None,'wilson_ci95':interval,'decision':'supported' if interval[0] is not None and interval[0]>=.9 else 'failed' if interval[1] is not None and interval[1]<.9 else 'unresolved','controls':ctrl}
with open(OUT/'predictions.jsonl','w') as f:
 for j,i in enumerate(ids):
  f.write(json.dumps({'id':i,'partition':'core' if j in core else 'remainder','label':KEYS[y[j]],'arms':{a:{'pred':KEYS[p[j].argmax()],'probs':dict(zip(KEYS,p[j].tolist()))} for a,p in P.items()}})+'\n')
np.savez_compressed(OUT/'bootstrap.npz',**draws)
summary['runtime_seconds']=time.perf_counter()-t0; summary['peak_rss_mb']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
summary['versions']={'python':sys.version,'numpy':np.__version__}
import scipy; summary['versions']['scipy']=scipy.__version__
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({'runtime_seconds':summary['runtime_seconds'],'peak_rss_mb':summary['peak_rss_mb'],'remainder':summary['partitions']['remainder'],'routing':summary['routing']},indent=2))
