"""Paired cluster bootstrap of test-set TSS, resampling active regions (HARPs).

    python scripts/bootstrap_ci.py swansf      # or: synthetic

Writes results/<source>/bootstrap.json and prints per-partition TSS for SWAN-SF.
"""
import sys, json, numpy as np, torch, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, '.')
from flaredl.data import get_splits, Normalizer
from flaredl.baselines import Baseline, BASELINES
from flaredl.metrics import best_tss_threshold, confusion, tss, all_scores
from flaredl.evaluate import load_run
from flaredl.train import predict
src = sys.argv[1]
sp = get_splits(src, 'data')
(xtr,ytr,mtr),(xva,yva,_),(xte,yte,mte) = sp['train'],sp['val'],sp['test']
feats=list(mtr['feats'])
preds, thr = {}, {}
for b in BASELINES:
    bl=Baseline(b,feats).fit(xtr,ytr); thr[b]=best_tss_threshold(yva,bl.predict(xva)); preds[b]=bl.predict(xte)
    if b=='logreg':
        coef = bl.clf[-1].coef_[0]; order=np.argsort(-np.abs(coef))
        print('logreg top coefs', [(feats[i], round(float(coef[i]),2)) for i in order[:8]])
for m in ['lstm','cnn1d','mlp']:
    ck,model=load_run(f'runs/{src}/{m}', 'cpu'); norm=Normalizer.from_dict(ck['normalizer'])
    preds[m]=predict(model,norm(xte),'cpu'); thr[m]=ck['threshold']
groups = mte['ar'] if src=='swansf' else mte['ar']
ug = np.unique(groups); idx_by = {g: np.where(groups==g)[0] for g in ug}
rng=np.random.default_rng(0); B=1000
res={m:[] for m in preds}
for _ in range(B):
    gs = rng.choice(ug, len(ug)); ii=np.concatenate([idx_by[g] for g in gs])
    for m in preds: res[m].append(tss(*confusion(yte[ii],preds[m][ii],thr[m])))
out={}
for m in preds:
    a=np.array(res[m]); out[m]=dict(tss=float(tss(*confusion(yte,preds[m],thr[m]))), lo=float(np.percentile(a,2.5)), hi=float(np.percentile(a,97.5)))
# paired: logreg minus others
diff={}
for m in preds:
    if m=='logreg': continue
    d=np.array(res['logreg'])-np.array(res[m]); diff[m]=dict(mean=float(d.mean()), lo=float(np.percentile(d,2.5)), hi=float(np.percentile(d,97.5)), p_le0=float((d<=0).mean()))
J=dict(n_groups=int(len(ug)), B=B, ci=out, logreg_minus=diff); open(f"results/{src}/bootstrap.json","w").write(json.dumps(J, indent=1)); print(json.dumps(J, indent=1))
if src=='swansf':
    # per test partition
    from flaredl.data import load_swansf
    for k in (4,5):
        x,y,_=load_swansf('data',[k])
        n=len(y); sl = slice(0,n) if k==4 else slice(len(yte)-n, len(yte))
        print(k, y.mean(), {m: round(tss(*confusion(yte[sl],preds[m][sl],thr[m])),3) for m in preds})
