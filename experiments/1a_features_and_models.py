from harness import *
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
d=pd.read_parquet('compact.parquet'); d=d[d.issue_d<'2015-10-01']   # test set is not even loaded
os.makedirs('preds',exist_ok=True); res={}
mono={'dti':1,'int_rate':1,'util_x_dti':1,'rate_x_dti':1,'annual_inc':-1,'income_to_loan_ratio':-1,'credit_history_days':-1,'fico':-1}
noprice=[c for c in RICH if c not in('int_rate','sub_grade','installment','rate_x_dti','total_payment','installment_to_loan','payment_to_income_ratio')]
def run(name,fn):
    t=time.time(); out=[]
    for k,f in enumerate(FOLDS):
        tr,es,ev=parts(d,f); pe,pv,info=fn(tr,es,ev); np.savez(f'preds/{name}_{k}.npz',es=pe,ev=pv); out.append((roc_auc_score(ev.is_default,pv),info)); gc.collect()
    a=[o[0] for o in out]; res[name]=a
    print('%-26s mean %.4f | %s | %s | %3.0fs'%(name,np.mean(a),' '.join('%.4f'%x for x in a),[o[1] for o in out],time.time()-t),flush=True)
L=lambda cols,**p:(lambda tr,es,ev:(lambda r:(r[0],r[1],r[2].best_iteration_))(lgbm(tr,es,ev,cols,**p)))
def spw(cols):
    def f(tr,es,ev):
        r=lgbm(tr,es,ev,cols,scale_pos_weight=float((tr.is_default==0).sum()/tr.is_default.sum())); return r[0],r[1],r[2].best_iteration_
    return f
def recency(tr,es,ev):
    age=(tr.issue_d.max()-tr.issue_d).dt.days/365.25; r=lgbm(tr,es,ev,RICH,w=0.5**(age/1.0).values); return r[0],r[1],r[2].best_iteration_
def catb(tr,es,ev):
    def X(x):
        x=x[RICH].copy()
        for c in cats(RICH): x[c]=x[c].cat.codes.astype(int)
        return x
    m=CatBoostClassifier(iterations=2500,learning_rate=.06,depth=6,l2_leaf_reg=10,eval_metric='AUC',random_seed=1,early_stopping_rounds=100,thread_count=10,verbose=0,allow_writing_files=False,one_hot_max_size=60)
    m.fit(X(tr),tr.is_default,eval_set=(X(es),es.is_default),cat_features=cats(RICH)); return m.predict_proba(X(es))[:,1],m.predict_proba(X(ev))[:,1],m.get_best_iteration()
def lr(cols):
    def f(tr,es,ev):
        c=cats(cols); n=[x for x in cols if x not in c]
        P=ColumnTransformer([('n',make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler()),n),('c',OneHotEncoder(handle_unknown='ignore'),c)])
        def X(x):
            x=x[cols].copy()
            for v in n:
                if v not in('int_rate','fico','dti','revol_util','bc_util'): x[v]=np.sign(x[v])*np.log1p(x[v].abs())
            return x
        m=make_pipeline(P,LogisticRegression(C=.05,max_iter=400)).fit(X(tr),tr.is_default); return m.predict_proba(X(es))[:,1],m.predict_proba(X(ev))[:,1],''
    return f
run('subgrade_only',L(['sub_grade'])); run('lgb_base',L(BASE)); run('lgb_base_weighted',spw(BASE))
run('lgb_rich',L(RICH)); run('lgb_rich_seed2',L(RICH,seed=2)); run('lgb_rich_weighted',spw(RICH))
run('lgb_rich_eng2',L(RICH+ENG2)); run('lgb_rich_mono',L(RICH,monotone_constraints=[mono.get(c,0) for c in RICH]))
run('lgb_rich_recency',recency); run('lgb_rich_noprice',L(noprice))
run('lr_base',lr(BASE)); run('lr_rich',lr(RICH)); run('catboost_rich',catb)
json.dump(res,open('round1.json','w')); print('DONE')
