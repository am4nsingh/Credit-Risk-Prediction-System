from harness import *
from sklearn.linear_model import LogisticRegression
P='../dataset/accepted_2007_to_2018Q4.csv.gz'
if not os.path.exists('pnl.npy'):
    r=pd.read_csv(P,usecols=['loan_amnt','term','issue_d','loan_status','total_pymnt','recoveries','collection_recovery_fee'],low_memory=False)
    r['issue_d']=pd.to_datetime(r.issue_d,format='%b-%Y'); g=['Fully Paid','Does not meet the credit policy. Status:Fully Paid','Charged Off','Default','Does not meet the credit policy. Status:Charged Off']
    r=r[r.loan_status.isin(g)]; tm=r.term.str.extract(r'(\d+)')[0].astype(float); r=r[((T('2018-12-01')-r.issue_d).dt.days/30.44)>=tm].sort_values('issue_d',kind='stable')
    np.save('pnl.npy',np.c_[r.loan_amnt,r.total_pymnt-r.loan_amnt-r.collection_recovery_fee.fillna(0)])
d=pd.read_parquet('compact.parquet',columns=['issue_d','is_default','loan_amnt','total_payment','int_rate','term_in_months']); z=np.load('pnl.npy'); assert len(z)==len(d) and np.allclose(z[:,0],d.loan_amnt)
d['pnl']=z[:,1]; d=d[d.issue_d<'2015-10-01']; d['interest']=d.total_payment-d.loan_amnt
lg=lambda p:np.log(p/(1-p)); B=lambda p:np.c_[np.log(p),-np.log(1-p)]
out=[]
for k,f in enumerate(FOLDS):
    tr,es,ev=parts(d,f); t=tr[tr.term_in_months==36]; b,g=t[t.is_default==1],t[t.is_default==0]
    LGD=-b.pnl.sum()/b.loan_amnt.sum(); CAP=g.pnl.sum()/g.interest.sum()
    q=np.load(f'preds/lgb_rich_{k}.npz'); c=LogisticRegression(C=1e6).fit(B(q['es']),es.is_default); pe,pv=[c.predict_proba(B(q[s]))[:,1] for s in('es','ev')]
    L=lambda x:LGD*x.loan_amnt.values; G=lambda x:CAP*x.interest.values
    grid=np.linspace(.02,.8,300); thr=grid[np.argmax([x if (x:=(G(es)*(1-es.is_default.values)-L(es)*es.is_default.values)[pe<t_].sum()) is not None else 0 for t_ in grid])]
    old=.1655
    rules={'approve all':np.ones(len(ev),bool),'single cutoff %.3f'%thr:pv<thr,'per-loan break-even':pv<G(ev)/(G(ev)+L(ev))}
    c5=grid[np.argmin([5*((pe<t_)&(es.is_default.values==1)).sum()+((pe>=t_)&(es.is_default.values==0)).sum() for t_ in grid])]; rules['old 5:1 cutoff %.3f'%c5]=pv<c5
    print('fold %d  measured LGD %.3f  interest captured %.3f  implied ratio %.1f:1'%(k,LGD,CAP,L(t).mean()/G(t).mean()))
    for n,a in rules.items():
        print('   %-24s approve %5.1f%%  realized profit $%6.2fM  return %.2f%%  default rate %.1f%%'%(n,100*a.mean(),ev.pnl[a].sum()/1e6,100*ev.pnl[a].sum()/ev.loan_amnt[a].sum(),100*ev.is_default[a].mean()))
