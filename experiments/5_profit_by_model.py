from harness import *
from sklearn.linear_model import LogisticRegression
d=pd.read_parquet('compact.parquet',columns=['issue_d','is_default','loan_amnt','total_payment','term_in_months']); d['pnl']=np.load('pnl.npy')[:,1]; d=d[d.issue_d<'2015-10-01']; d['interest']=d.total_payment-d.loan_amnt
lg=lambda p:np.log(p/(1-p)); sg=lambda z:1/(1+np.exp(-z)); B=lambda p:np.c_[np.log(p),-np.log(1-p)]
S={'sub_grade':['subgrade_only'],'LGBM':['lgb_rich'],'LGBM+Cat':['lgb_rich','catboost_rich'],'LGBM+TabM':['lgb_rich','tabm'],'LGBM+Cat+TabM':['lgb_rich','catboost_rich','tabm']}
for fc in (0,.02,.04,.06):
    R={}
    for k,f in enumerate(FOLDS):
        tr,es,ev=parts(d,f); t=tr[tr.term_in_months==36]; b,g=t[t.is_default==1],t[t.is_default==0]; LGD=-b.pnl.sum()/b.loan_amnt.sum(); CAP=g.pnl.sum()/g.interest.sum()
        F=fc*1.5*ev.loan_amnt.values; G=CAP*ev.interest.values-F; L=LGD*ev.loan_amnt.values+F; net=ev.pnl.values-F
        R.setdefault('approve all',[]).append((1,net.sum()/1e6))
        for n,m in S.items():
            q=[np.load(f'preds/{x}_{k}.npz') for x in m]; pe,pv=[sg(np.mean([lg(x[s]) for x in q],0)) for s in('es','ev')]
            p=LogisticRegression(C=1e6).fit(B(pe),es.is_default).predict_proba(B(pv))[:,1]; a=p<G/(G+L); R.setdefault(n,[]).append((a.mean(),net[a].sum()/1e6))
    print(f'funding cost {fc:.0%}/yr: '+' | '.join('%s appr %.0f%% $%.2fM'%(n,100*np.mean([x[0] for x in v]),np.sum([x[1] for x in v])) for n,v in R.items()))
