src=open('1a_features_and_models.py').read()
src=src.replace("x[c]=x[c].astype(str)","x[c]=x[c].cat.codes.astype(int)")
exec(src.split("run('subgrade_only'")[0])
def longhist(tr,es,ev):
    t=d[(d.issue_d>='2012-08-01')&(d.issue_d<es.issue_d.min())]; r=lgbm(t,es,ev,RICH); return r[0],r[1],(len(t),r[2].best_iteration_)
def known(cols):
    # train only on loans whose 36-month outcome was already known on the scoring date
    def f(tr,es,ev):
        cut=ev.issue_d.min()-pd.DateOffset(months=36); h=d[(d.issue_d<cut)&(d.term_in_months==36)]; s=cut-pd.DateOffset(months=4)
        t,e=h[h.issue_d<s],h[h.issue_d>=s]; r=lgbm(t,e,ev,cols,min_child_samples=100); return r[0],r[1],(len(t),str(cut.date()),r[2].best_iteration_)
    return f
run('lgb_rich_from_2012',longhist); run('lgb_rich_known_outcomes',known(RICH)); run('subgrade_known_outcomes',known(['sub_grade']))
run('catboost_rich',catb)
json.dump(res,open('round1b.json','w')); print('DONE')
