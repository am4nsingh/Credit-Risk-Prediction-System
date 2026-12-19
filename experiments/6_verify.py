# Rescores the test set from the saved model alone, then stress-tests the main claims.
# Run after 0a, 0b and 3 (needs compact.parquet and pnl.npy).
import sys; sys.path.insert(0,'..')
from harness import *
import joblib
from credit_risk import break_even_pd
A=joblib.load('../model_artifacts.joblib')
d=pd.read_parquet('compact.parquet'); d['pnl']=np.load('pnl.npy')[:,1]
full=d; d=d[d.issue_d>='2013-08-01']; te=d[d.issue_d>='2015-10-01']; tr=d[d.issue_d<'2015-08-01']
def enc(x):
    X=x.copy()
    for c in A['categorical_features']:
        m={v:i for i,v in enumerate(A['label_encoders'][c].classes_)}
        X[c]=x[c].astype(object).where(x[c].notna(),'Missing').replace({'nan':'Missing'}).map(m).fillna(-1).astype('int32')
    return X[A['feature_columns']]
X=enc(te); raw=A['model'].predict_proba(X)[:,1]; p=A['calibrator'].transform(raw); y=te.is_default.values
gr=te.sub_grade.astype(str).map(tr.groupby(tr.sub_grade.astype(str)).is_default.mean()).values
print('1 independent rescoring: n',len(te),'AUC %.4f grade %.4f'%(roc_auc_score(y,p),roc_auc_score(y,gr)))
print('  by month',{str(k):round(roc_auc_score(y[i],p[i]),4) for k,i in te.reset_index(drop=True).groupby(te.issue_d.dt.to_period('M').values).indices.items()})
loan=te.loan_amnt.values.astype(float); rng=np.random.RandomState(0)
print('2 profit with bootstrap CI, and the best hindsight cutoffs')
for fc in (0,.02,.04,.06):
    net=(te.pnl.values-fc*1.5*loan)/1e6; be=break_even_pd(loan,te.total_payment.values,**{**A['economics'],'funding_cost':fc}); a=p<be
    b=[]; 
    for _ in range(400):
        i=rng.randint(0,len(y),len(y)); b.append((net[i][a[i]].sum(),net[i][a[i]].sum()-net[i].sum()))
    q=np.percentile(b,[2.5,97.5],axis=0)
    g=[(net[gr<=c].sum(),(gr<=c).mean()) for c in np.unique(gr)]; m=max((net[p<c].sum(),c) for c in np.linspace(.03,.8,200)); gb=max(g+[(0,0)])
    print('  fc %.0f%%: model %.2f CI[%.1f,%.1f], minus approve-all CI[%.1f,%.1f] | best model cutoff %.2f@%.3f | best GRADE cutoff %.2f (approve %.0f%%)'%(fc*100,net[a].sum(),*q[:,0],*q[:,1],m[0],m[1],gb[0],100*gb[1]))
print('3 sensitivity at 4%: funded years')
for yrs in (1.0,1.25,1.5):
    net=(te.pnl.values-.04*yrs*loan)/1e6; a=p<break_even_pd(loan,te.total_payment.values,funded_years=yrs,**A['economics']); print('  %.2f yrs: approve %.0f%% model %.1f approve-all %.1f'%(yrs,100*a.mean(),net[a].sum(),net.sum()))
print('4 monotonic:',end=' ')
s=X.sample(2000,random_state=0)
for c,sgn in (('fico',-1),('annual_inc',-1),('dti',1)):
    s2=s.copy(); s2[c]=s2[c]*1.1; dlt=A['model'].predict_proba(s2)[:,1]-A['model'].predict_proba(s)[:,1]; print(c,'violations',int((dlt*sgn<-1e-9).sum()),end='; ')
print('\n5 why 0.661? same scoring windows, different training data')
for k,f in enumerate(FOLDS):
    t,e,v=parts(full,f); cut=v.issue_d.min()-pd.DateOffset(months=36); h=full[(full.issue_d<cut)&(full.term_in_months==36)]; sp=cut-pd.DateOffset(months=4); o,oe=h[h.issue_d<sp],h[h.issue_d>=sp]
    r=lambda a,b,cols:roc_auc_score(v.is_default,lgbm(a,b,v,cols,min_child_samples=100)[1])
    t36=t[t.term_in_months==36]; sm=t36.sample(len(o),random_state=1); es=e.sample(min(len(oe),len(e)),random_state=1)
    print('  fold %d old/known all %.4f old/known no-bureau %.4f | recent, same size, all %.4f no-bureau %.4f | n=%d'%(k,r(o,oe,RICH),r(o,oe,BASE),r(sm,es,RICH),r(sm,es,BASE),len(o)),flush=True)
