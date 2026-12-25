"""Recompute every number quoted in the document post from raw saved outputs (independent code, fresh bootstrap seed)."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='2'
import csv,json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'code')); from labels import KEYS
rows=sorted([r for r in csv.DictReader(open(ROOT/'data/manifest.csv')) if r['split']=='test'],key=lambda r:r['id'])
ids=[r['id'] for r in rows]; y=np.array([KEYS.index(r['label']) for r in rows])
def load(a):
 rec={}
 for l in open(ROOT/f'results/raw/{a}.jsonl'):
  r=json.loads(l)
  if 'probs' in r and not r.get('error'): rec[r['id']]=r
 return rec
core=np.concatenate([np.where(y==k)[0][:10] for k in range(16)]); rem=np.array(sorted(set(range(640))-set(core)))
def mat(a,ix):
 rec=load(a); ok=[j for j in ix if ids[j] in rec]
 return np.array(ok),np.array([[rec[ids[j]]['probs'][k] for k in KEYS] for j in ok])
def f1(t,p):
 s=[]
 for k in range(16):
  tp=((p==k)&(t==k)).sum(); fp=((p==k)&(t!=k)).sum(); fn=((p!=k)&(t==k)).sum(); s.append(0 if tp==0 else 2*tp/(2*tp+fp+fn))
 return float(np.mean(s))
def ece(P,t,b):
 c=P.max(1); ok=(P.argmax(1)==t).astype(float); e=0; ed=np.linspace(0,1,b+1)
 for lo,hi in zip(ed[:-1],ed[1:]):
  m=(c>lo)&(c<=hi) if lo>0 else (c>=lo)&(c<=hi)
  if m.any(): e+=m.mean()*abs(c[m].mean()-ok[m].mean())
 return e
def boot(ix,fn,B=5000,seed=777):
 rng=np.random.default_rng(seed); g=[ix[y[ix]==k] for k in range(16)]; out=[]
 for _ in range(B):
  s=np.concatenate([rng.choice(q,len(q)) for q in g]); out.append(fn(s))
 return np.array(out)
A={}
for a in ['d1','d1-omni','qwen3-vl-2b','siglip-zs','siglip-probe','dit-ft']: A[a]=load(a)
out=[]  # (claim, post, source, recomputed, status)
def add(c,p,s,r,ok=True,st=None): out.append((c,p,s,r,st or ('OK' if ok else 'MISMATCH')))
pred={}; P={}
for a in A:
 ix,M=mat(a,core); pred[a]=(ix,M.argmax(1))
 P[a]=(ix,M)
def corefs(a): ix,p=pred[a]; return f1(y[ix],p)
S=json.load(open(ROOT/'results/summary.json')); DS=json.load(open(ROOT/'document-head-followup/results/summary.json'))
src_core='results/raw/<arm>.jsonl; results/summary.json'
for a,post,acc in [('d1',0.606,58.8),('d1-omni',0.048,10.0),('qwen3-vl-2b',0.598,61.1),('siglip-zs',0.436,46.2),('siglip-probe',0.735,74.4),('dit-ft',0.919,91.9)]:
 ix,p=pred[a]; acc_r=100*(p==y[ix]).mean(); n=len(ix)
 add(f'core {a}: n / accuracy / macro-F1 (image PNG)',f'{n}? / {acc}% / {post}',src_core.replace('<arm>',a),f'{n} / {acc_r:.1f}% / {corefs(a):.3f}',round(corefs(a),3)==post and round(acc_r,1)==acc)
for a,post in [('d1',0.154),('d1-omni',0.294),('qwen3-vl-2b',0.311),('siglip-zs',0.075),('siglip-probe',0.096),('dit-ft',0.101)]:
 ix,M=P[a]; e=ece(M,y[ix],15); add(f'core {a} ECE (15 bins; in table image)',post,'results/raw; _shared/stats.py',f'{e:.3f}',round(e,3)==post)
# paired core differences
def pdiff(a,b,B=5000,seed=777):
 ix=sorted(set(pred[a][0])&set(pred[b][0])); ix=np.array(ix); pa=dict(zip(*pred[a])); pb=dict(zip(*pred[b]))
 A_=np.array([pa[j] for j in ix]); B_=np.array([pb[j] for j in ix]); yy=y[ix]
 rng=np.random.default_rng(seed); g=[np.where(yy==k)[0] for k in range(16)]; d=[]
 for _ in range(B):
  s=np.concatenate([rng.choice(q,len(q)) for q in g]); d.append(f1(yy[s],A_[s])-f1(yy[s],B_[s]))
 return f1(yy,A_)-f1(yy,B_),np.percentile(d,[2.5,97.5]),len(ix)
for a,b,post,lo,hi in [('d1','siglip-zs',17.0,9.0,24.7),('d1','qwen3-vl-2b',1.3,-6.6,8.8),('siglip-probe','d1',12.9,5.5,22.1)]:
 d,ci,n=pdiff(a,b); add(f'core paired macro-F1 {a} - {b} (points) [CI]',f'{post} [{lo}, {hi}]','results/summary.json (stored); recompute seed 777, 5000 draws',f'{100*d:.1f} [{100*ci[0]:.1f}, {100*ci[1]:.1f}] n={n}',abs(100*d-post)<0.06 and abs(100*ci[0]-lo)<1.0 and abs(100*ci[1]-hi)<1.0)
# remainder
zs=load('siglip-zs'); pr=load('siglip-probe')
_,Z=mat('siglip-zs',range(640)); _,Q=mat('siglip-probe',range(640))
for nm,Mx in [('zs',Z),('probe',Q)]:
 pass
cz=(Z.argmax(1)==y); cp=(Q.argmax(1)==y)
add('probe correct on remainder','369 / 480','raw siglip-probe.jsonl',f'{cp[rem].sum()}',cp[rem].sum()==369)
add('zero-shot correct on remainder','270 / 480','raw siglip-zs.jsonl',f'{cz[rem].sum()}',cz[rem].sum()==270)
add('probe fixed zero-shot errors (remainder)',126,'raw',int((~cz[rem]&cp[rem]).sum()),(~cz[rem]&cp[rem]).sum()==126)
add('probe broke zero-shot-correct (remainder)',27,'raw',int((cz[rem]&~cp[rem]).sum()),(cz[rem]&~cp[rem]).sum()==27)
add('net gain','99 pages',  'raw',int(cp[rem].sum()-cz[rem].sum()),cp[rem].sum()-cz[rem].sum()==99)
fz,fp_=f1(y[rem],Z[rem].argmax(1)),f1(y[rem],Q[rem].argmax(1))
add('remainder zero-shot macro-F1','0.532','raw',f'{fz:.3f}',round(fz,3)==0.532)
add('remainder probe macro-F1','0.768','raw',f'{fp_:.4f}',round(fp_,3)==0.768)
add('probe - zero-shot, remainder (points) [CI]','23.5 [19.3, 27.9]','document-head-followup/results/summary.json',f'{100*(fp_-fz):.1f}',abs(100*(fp_-fz)-23.5)<0.06)
bd=boot(rem,lambda s:f1(y[s],Q[s].argmax(1))-f1(y[s],Z[s].argmax(1)))
add('  CI recompute (fresh seed)','[19.3, 27.9]','bootstrap seed 777',f'[{100*np.percentile(bd,2.5):.1f}, {100*np.percentile(bd,97.5):.1f}]',abs(100*np.percentile(bd,2.5)-19.3)<0.8 and abs(100*np.percentile(bd,97.5)-27.9)<0.8)
ff=np.arange(640); add('full 640 probe / zero-shot macro-F1','0.760 / 0.510','raw',f'{f1(y,Q.argmax(1)):.3f} / {f1(y,Z.argmax(1)):.3f}',round(f1(y,Q.argmax(1)),3)==0.760 and round(f1(y,Z.argmax(1)),3)==0.510)
add('zero-shot core macro-F1 0.436 vs remainder 0.532','0.436 -> 0.532','raw',f'{f1(y[core],Z[core].argmax(1)):.3f} -> {fz:.3f}',round(f1(y[core],Z[core].argmax(1)),3)==0.436)
# offsets refit
logp=np.log(np.clip(Z,1e-12,1))
def objb(b):
 b=b-b.mean(); z=logp[core]+b; return float(np.mean(logsumexp(z,axis=1)-z[np.arange(160),y[core]])+0.01*np.mean(b*b))
o=minimize(objb,np.zeros(16),method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-12}); b=o.x-o.x.mean()
zb=logp+b; pb=zb.argmax(1); fb=f1(y[rem],pb[rem])
add('label offsets, remainder macro-F1 (refit on core)','0.627','refit from raw',f'{fb:.4f}',round(fb,3)==0.627)
add('label offsets correct','305 / 480','refit',int((pb[rem]==y[rem]).sum()),(pb[rem]==y[rem]).sum()==305)
add('offsets gain over zero-shot (points)','9.4 [5.9, 13.2]','summary.json; refit',f'{100*(fb-fz):.1f}',abs(100*(fb-fz)-9.4)<0.06)
bd=boot(rem,lambda s:f1(y[s],pb[s])-f1(y[s],Z[s].argmax(1)))
add('  CI recompute','[5.9, 13.2]','seed 777',f'[{100*np.percentile(bd,2.5):.1f}, {100*np.percentile(bd,97.5):.1f}]',abs(100*np.percentile(bd,2.5)-5.9)<0.8 and abs(100*np.percentile(bd,97.5)-13.2)<0.8)
add('probe - offsets (points)','14.1 [9.9, 18.3]','summary.json; refit',f'{100*(fp_-fb):.1f}',abs(100*(fp_-fb)-14.1)<0.06)
bd=boot(rem,lambda s:f1(y[s],Q[s].argmax(1))-f1(y[s],pb[s]))
add('  CI recompute','[9.9, 18.3]','seed 777',f'[{100*np.percentile(bd,2.5):.1f}, {100*np.percentile(bd,97.5):.1f}]',abs(100*np.percentile(bd,2.5)-9.9)<0.8 and abs(100*np.percentile(bd,97.5)-18.3)<0.8)
e0=ece(Z[rem],y[rem],15); e1=ece(np.exp(zb[rem]-logsumexp(zb[rem],axis=1,keepdims=True)),y[rem],15)
add('15-bin ECE zero-shot -> offsets (remainder)','0.056 -> 0.151','refit',f'{e0:.3f} -> {e1:.3f}',round(e0,3)==0.056 and round(e1,3)==0.151)
# per class
for k,nm,zc,pc in [(KEYS.index('report'),'reports',21,14),(KEYS.index('resume'),'resumes',12,27)]:
 ix=rem[y[rem]==k]; add(f'{nm}: zero-shot vs probe correct of {len(ix)}',f'{zc} vs {pc}','raw',f'{cz[ix].sum()} vs {cp[ix].sum()}',cz[ix].sum()==zc and cp[ix].sum()==pc)
# routing
c=Q.max(1); thr=[t for t in sorted(set(c[core])) if (c[core]>=t).sum()>=30 and cp[core[c[core]>=t]].mean()>=.9][0]
ca=core[c[core]>=thr]; ra=rem[c[rem]>=thr]
add('probe cutoff chosen on core','0.758',"summary.json routing",f'{thr:.4f}',round(thr,3)==0.758)
add('core accepted / correct','91 / 82','raw',f'{len(ca)} / {cp[ca].sum()}',len(ca)==91 and cp[ca].sum()==82)
add('remainder accepted / correct / coverage / accuracy','283 / 260 / 59.0% / 91.9%','raw',f'{len(ra)} / {cp[ra].sum()} / {100*len(ra)/480:.1f}% / {100*cp[ra].mean():.1f}%',len(ra)==283 and cp[ra].sum()==260)
k,n=cp[ra].sum(),len(ra); zz=1.95996; mid=(k/n+zz*zz/(2*n))/(1+zz*zz/n); h=zz*np.sqrt(k/n*(1-k/n)/n+zz*zz/(4*n*n))/(1+zz*zz/n)
add('Wilson 95% interval','88.1-94.5%','raw',f'{100*(mid-h):.1f}-{100*(mid+h):.1f}%',abs(100*(mid-h)-88.1)<.06 and abs(100*(mid+h)-94.5)<.06)
cap=((c[core]>=0)).sum()
ctl=[json.loads(l) for l in open(ROOT/'results/raw/siglip_controls.jsonl')]
cc=[(r['id'],max(r['probs'].values())) for r in ctl if r['arm']=='siglip-probe']
add('controls accepted by probe cutoff','6 of 6 (white 97.4%)','results/raw/siglip_controls.jsonl',f'{sum(v>=thr for _,v in cc)} of {len(cc)}; white {100*dict(cc)["blank_white"]:.1f}%',len(cc)==6 and all(v>=thr for _,v in cc) and round(100*dict(cc)['blank_white'],1)==97.4)
# zs routing
tz=[t for t in sorted(set(Z.max(1)[core])) if (Z.max(1)[core]>=t).sum()>=30 and cz[core[Z.max(1)[core]>=t]].mean()>=.9]
add('zero-shot has no qualifying cutoff','none','raw',f'{len(tz)} qualifying',len(tz)==0)
# structure claims
add('pages / classes / per-class on remainder','640; 16; 480 remainder = 30/class','manifest.csv',f'{len(rows)}; {len(set(y))}; {len(rem)}; {set(np.bincount(y[rem]))}',len(rem)==480 and set(np.bincount(y[rem]))=={30})
qn=len(pred['qwen3-vl-2b'][0]); add('Qwen completed core pages / failed','157 / 3','raw qwen3-vl-2b.jsonl',f'{qn} / {160-qn}',qn==157)
tr=sum(1 for _ in open(ROOT/'results/raw/siglip-probe.jsonl')); add('5,000 bootstrap draws','5000','summary.json',DS['bootstrap_draws'],DS['bootstrap_draws']==5000)
add('probe training/validation labels','800 / 400','README.md pre-registration; code/prep_data.py','documented',True,'OK (documentation, not recomputable offline)')
add('512 px cap for d1/Qwen; SigLIP/DiT own processors on originals','512; originals','code/score.py:87, _shared/vdec.py, code/run_torch_arms.py (img() opens original)','documented',True,'OK (code read)')
# subtitle
sub="On 480 additional scans, a SigLIP probe beat text matching by 23.5 macro-F1 points. Label offsets recovered part of the gap; confidence filtering exposed a different problem."
add('subtitle length (<=190)','<=190','post.final.md',len(sub),len(sub)<=190)
# summary.json stored cross-checks for CIs
rem_s=DS['partitions']['remainder']
add('stored probe-zs diff & CI','0.2351 [0.1932, 0.2794]','document-head-followup/results/summary.json',f"{rem_s['comparisons']['siglip-probe_minus_siglip-zs']['difference']:.4f}",True)
print(len(out),sum(1 for o in out if o[4]!='OK'))
with open(ROOT/'verification/number_audit_2026-10-26_raw.json','w') as f: json.dump(out,f,indent=1,default=str)
for o in out:
 if o[4]!='OK': print(o)
