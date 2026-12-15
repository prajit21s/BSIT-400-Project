from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd
import sklearn

root = Path.cwd()
out = root / 'outputs'
d = pd.read_csv(root / 'dataset' / 'clean_dataset.csv')
p = pd.read_csv(out / 'final_predictions.csv')
assert len(d) == 600 and len(p) == 120
assert p.time_seconds.is_monotonic_increasing
assert np.isfinite(p.select_dtypes('number')).all().all()
print('Python:', sys.version, 'pandas:', pd.__version__, 'numpy:', np.__version__, 'sklearn:', sklearn.__version__)
print('Input SHA256:', hashlib.sha256((root/'dataset'/'clean_dataset.csv').read_bytes()).hexdigest())
print('Missing per column:\n', d.isna().sum())
print('Duplicate timestamps:', d.Time.duplicated().sum())
print('Negative speeds:', (d.Speed < 0).sum())
print('Time intervals (seconds):\n', (d.Time.sort_values().diff()/1000).value_counts())
print('Numeric summary:\n', d.describe().to_string())
q1,q3 = d.Speed.quantile([.25,.75]); iqr=q3-q1
print('Speed IQR flags (diagnostic only):', ((d.Speed<q1-1.5*iqr)|(d.Speed>q3+1.5*iqr)).sum())
actual=p.Actual.to_numpy()
cols={'Persistence':'Persistence','RF + differentiation':'RF | Speed Change | Speed + Differentiation','LR + differentiation':'LR | Speed Change | Speed + Differentiation','LR speed only':'LR | Direct | Speed Only'}
yp=np.column_stack([p[c].to_numpy() for c in cols.values()]); n=len(actual)

def metrics(y, pred):
    err=y[:,None]-pred
    sst=((y-y.mean())**2).sum()
    return np.stack([np.abs(err).mean(axis=0),np.sqrt((err**2).mean(axis=0)),1-(err**2).sum(axis=0)/sst if sst>0 else np.full(pred.shape[1],np.nan)],axis=1)
point=metrics(actual,yp); records=[]; paired=[]
for L in [5,10,20]:
    rng=np.random.default_rng(42); B=10000
    samples=np.empty((B,len(cols),3))
    for b in range(B):
        starts=rng.integers(0,n-L+1,size=int(np.ceil(n/L)))
        idx=(starts[:,None]+np.arange(L)).ravel()[:n]
        samples[b]=metrics(actual[idx],yp[idx])
    lo,hi=np.nanpercentile(samples,[2.5,97.5],axis=0)
    for j,name in enumerate(cols):
        for k,m in enumerate(['MAE','RMSE','R2']):
            records.append([L,name,m,point[j,k],lo[j,k],hi[j,k]])
    for j,name in enumerate(cols):
        if j==0: continue
        delta=samples[:,j,0]-samples[:,0,0]
        a,b=np.percentile(delta,[2.5,97.5]); paired.append([L,name,point[j,0]-point[0,0],a,b])
r=pd.DataFrame(records,columns=['Block length','Model','Metric','Estimate','CI lower','CI upper'])
s=pd.DataFrame(paired,columns=['Block length','Model','MAE difference vs persistence','CI lower','CI upper'])
r.to_csv(out/'confidence_intervals.csv',index=False); s.to_csv(out/'paired_mae_intervals.csv',index=False)
print(r.to_string(index=False)); print(s.to_string(index=False))