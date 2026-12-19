import pandas as pd, numpy as np, json, time, lightgbm as lgb, warnings, gc, os
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, average_precision_score
warnings.filterwarnings('ignore')
C=json.load(open('cols.json')); CATS=C['CATS']; BASE=C['BASE']; BUREAU=C['BUREAU']; ENG2=C['ENG2']
RICH=BASE+['fico','addr_state']+BUREAU
T=lambda s: pd.Timestamp(s)
# (train start, early-stop start, eval start, eval end)  -- month boundaries, all before the Q4-2015 test set
FOLDS=[('2013-08-01','2014-11-01','2015-01-01','2015-03-01'),('2013-08-01','2015-02-01','2015-04-01','2015-06-01'),('2013-08-01','2015-06-01','2015-08-01','2015-10-01')]
TEST=('2013-08-01','2015-08-01','2015-10-01','2016-01-01')
def parts(d,f,start=None):
    a,b,c,e=[T(x) for x in f]; a=T(start) if start else a
    i=d.issue_d
    return d[(i>=a)&(i<b)],d[(i>=b)&(i<c)],d[(i>=c)&(i<e)]
def cats(cols): return [c for c in cols if c in CATS+['addr_state']]
TUNED=dict(learning_rate=.03,num_leaves=31,min_child_samples=300,reg_lambda=20,colsample_bytree=.5)
def lgbm(tr,es,ev,cols,seed=1,w=None,**p):
    q=dict(objective='binary',metric='auc',n_estimators=3000,subsample=.8,subsample_freq=1,verbose=-1,n_jobs=10,random_state=seed); q.update(TUNED); q.update(p)
    m=lgb.LGBMClassifier(**q); m.fit(tr[cols],tr.is_default,sample_weight=w,eval_set=[(es[cols],es.is_default)],callbacks=[lgb.early_stopping(100,verbose=False)])
    return m.predict_proba(es[cols])[:,1],m.predict_proba(ev[cols])[:,1],m
