from harness import *
import itertools
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
d=pd.read_parquet('compact.parquet',columns=['issue_d','is_default']); Y=[[x.is_default.values for x in parts(d,f)[1:]] for f in FOLDS]
lg=lambda p:np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6))); sg=lambda z:1/(1+np.exp(-z))
P={n:[np.load(f'preds/{n}_{k}.npz') for k in range(3)] for n in ['lgb_rich','lgb_rich_seed2','lgb_rich_recency','lr_rich','catboost_rich','tabm'] if os.path.exists(f'preds/{n}_2.npz')}
mix=lambda names,k,s: sg(np.mean([lg(P[n][k][s]) for n in names],0))
print('--- blends: equal-weight mean of log-odds'); sets=[[n] for n in P]+[list(c) for r in (2,3,4) for c in itertools.combinations([n for n in P if n in('lgb_rich','lr_rich','catboost_rich','tabm')],r)]
for s in sets:
    a=[roc_auc_score(Y[k][1],mix(s,k,'ev')) for k in range(3)]; print('%-48s %.4f | %s'%('+'.join(s),np.mean(a),' '.join('%.4f'%x for x in a)))
def ivap(pc,yc,p):
    g=np.unique(np.quantile(p,np.linspace(0,1,150))); o=[]
    for s in g:
        q=[IsotonicRegression().fit(np.r_[pc,s],np.r_[yc,l]).predict([s])[0] for l in (0,1)]; o.append(q[1]/(1-q[0]+q[1]))
    return np.interp(p,g,o)
def sig(F):
    def f(pc,yc,p): return LogisticRegression(C=1e6,max_iter=1000).fit(F(pc),yc).predict_proba(F(p))[:,1]
    return f
M={'none':lambda a,b,c:c,'platt':sig(lambda p:lg(p)[:,None]),'beta':sig(lambda p:np.c_[np.log(np.clip(p,1e-6,1)),-np.log(np.clip(1-p,1e-6,1))]),'isotonic':lambda a,b,c:IsotonicRegression(out_of_bounds='clip').fit(a,b).predict(c),'venn-abers':ivap}
def ece(y,p,n=20):
    i=np.argsort(p); return sum(len(b)*abs(y[b].mean()-p[b].mean()) for b in np.array_split(i,n))/len(y)
for names in [['lgb_rich'],['lgb_rich_weighted']]+([['lgb_rich','catboost_rich','tabm']] if 'tabm' in P and 'catboost_rich' in P else []):
    for n in names:
        if n not in P: P[n]=[np.load(f'preds/{n}_{k}.npz') for k in range(3)]
    print('--- calibration (fit on early-stop window, scored on next window):','+'.join(names))
    for m,f in M.items():
        r=[]
        for k in range(3):
            p=np.clip(f(mix(names,k,'es'),Y[k][0],mix(names,k,'ev')),1e-6,1-1e-6); y=Y[k][1]; r.append((log_loss(y,p),brier_score_loss(y,p),ece(y,p),roc_auc_score(y,p)))
        print('%-11s logloss %.5f brier %.5f ECE %.4f AUC %.4f'%(m,*np.mean(r,0)))
