# Rolling folds with and without state: the deployed setup, and the 'outcomes known at the time' test from 6_verify.
# Run after 0a and 0b (needs compact.parquet). Prints mean AUCs; the README's 0.664 is old_n.
from harness import *
d=pd.read_parquet('compact.parquet'); full=d; d=d[d.issue_d>='2013-08-01']
NS=[c for c in RICH if c!='addr_state']
res={k:[] for k in ['dep_s','dep_n','old_s','old_n','rec_s','rec_n','grade']}
for k,f in enumerate(FOLDS):
    t,e,v=parts(d,f)
    r=lambda a,b,cols:roc_auc_score(v.is_default,lgbm(a,b,v,cols,min_child_samples=100)[1])
    res['dep_s'].append(roc_auc_score(v.is_default,lgbm(t,e,v,RICH)[1])); res['dep_n'].append(roc_auc_score(v.is_default,lgbm(t,e,v,NS)[1]))
    t,e,v=parts(full,f); cut=v.issue_d.min()-pd.DateOffset(months=36); h=full[(full.issue_d<cut)&(full.term_in_months==36)]; sp=cut-pd.DateOffset(months=4); o,oe=h[h.issue_d<sp],h[h.issue_d>=sp]
    t36=t[t.term_in_months==36]; sm=t36.sample(len(o),random_state=1); es=e.sample(min(len(oe),len(e)),random_state=1)
    res['old_s'].append(r(o,oe,RICH)); res['old_n'].append(r(o,oe,NS)); res['rec_s'].append(r(sm,es,RICH)); res['rec_n'].append(r(sm,es,NS))
    res['grade'].append(roc_auc_score(v.is_default,v.sub_grade.cat.codes))   # A1..G5: higher code = riskier
    print(k,{a:round(b[-1],4) for a,b in res.items()},flush=True)
print('MEAN',{a:round(float(np.mean(b)),4) for a,b in res.items()})
