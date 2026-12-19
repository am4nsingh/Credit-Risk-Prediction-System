import pandas as pd, numpy as np, json
BUREAU='''mths_since_last_delinq mths_since_last_record mths_since_last_major_derog collections_12_mths_ex_med acc_now_delinq tot_coll_amt tot_cur_bal total_rev_hi_lim acc_open_past_24mths avg_cur_bal bc_open_to_buy bc_util chargeoff_within_12_mths delinq_amnt mo_sin_old_il_acct mo_sin_old_rev_tl_op mo_sin_rcnt_rev_tl_op mo_sin_rcnt_tl mths_since_recent_bc mths_since_recent_bc_dlq mths_since_recent_inq mths_since_recent_revol_delinq num_accts_ever_120_pd num_actv_bc_tl num_actv_rev_tl num_bc_sats num_bc_tl num_il_tl num_op_rev_tl num_rev_accts num_rev_tl_bal_gt_0 num_sats num_tl_120dpd_2m num_tl_30dpd num_tl_90g_dpd_24m num_tl_op_past_12m pct_tl_nvr_dlq percent_bc_gt_75 tot_hi_cred_lim total_bal_ex_mort total_bc_limit total_il_high_credit_limit'''.split()
CATS=['term','sub_grade','emp_length','home_ownership','verification_status','purpose','initial_list_status','application_type']
NUM='loan_amnt int_rate installment annual_inc dti delinq_2yrs inq_last_6mths open_acc pub_rec revol_bal revol_util total_acc mort_acc pub_rec_bankruptcies tax_liens'.split()
need=NUM+CATS+BUREAU+['addr_state','fico_range_low','fico_range_high','earliest_cr_line','issue_d','is_default','term_m','matured']
d=pd.read_parquet('resolved.parquet',columns=need,filters=[('matured','==',True)])
print(len(d),flush=True)
for c in NUM+BUREAU+['fico_range_low','fico_range_high','term_m']: d[c]=pd.to_numeric(d[c],errors='coerce').astype('float32')
d['credit_history_days']=(d.issue_d-pd.to_datetime(d.earliest_cr_line,format='%b-%Y',errors='coerce')).dt.days.astype('float32')
d['income_to_loan_ratio']=d.annual_inc/(d.loan_amnt+1); d['credit_utilization_ratio']=d.revol_bal/(d.total_acc+1)
d['term_in_months']=d.term_m; d['total_payment']=d.term_m*d.installment
d['payment_to_income_ratio']=d.installment/(d.annual_inc+1); d['open_acc_to_total_acc']=d.open_acc/(d.total_acc+1)
d['util_x_dti']=d.revol_util.fillna(0)*d.dti.fillna(0); d['rate_x_dti']=d.int_rate*d.dti.fillna(0); d['installment_to_loan']=d.installment/(d.loan_amnt+1)
ENG='credit_history_days income_to_loan_ratio credit_utilization_ratio term_in_months total_payment payment_to_income_ratio open_acc_to_total_acc util_x_dti rate_x_dti installment_to_loan'.split()
d['fico']=(d.fico_range_low+d.fico_range_high)/2
# affordability / utilisation features built from the bureau block
d['total_debt_to_income']=d.total_bal_ex_mort/(d.annual_inc+1)
d['loan_to_total_debt']=d.loan_amnt/(d.total_bal_ex_mort+1)
d['rev_util_total']=d.revol_bal/(d.total_rev_hi_lim+1)
d['il_util']=(d.total_bal_ex_mort-d.revol_bal)/(d.total_il_high_credit_limit+1)
d['free_cash_flow']=d.annual_inc/12*(1-d.dti/100)-d.installment
d['recent_acct_share']=d.acc_open_past_24mths/(d.total_acc+1)
d['inc_per_open_acc']=d.annual_inc/(d.open_acc+1)
ENG2='total_debt_to_income loan_to_total_debt rev_util_total il_util free_cash_flow recent_acct_share inc_per_open_acc'.split()
d=d.drop(columns=['earliest_cr_line','fico_range_low','fico_range_high','matured','term_m'])
for c in CATS+['addr_state']: d[c]=d[c].astype(str).str.strip().astype('category')
f=d.select_dtypes('floating').columns; d[f]=d[f].replace([np.inf,-np.inf],np.nan).astype('float32')
d=d.sort_values('issue_d',kind='stable').reset_index(drop=True)
d.to_parquet('compact.parquet')
json.dump(dict(BASE=NUM+CATS+ENG,CATS=CATS,BUREAU=BUREAU,ENG=ENG,ENG2=ENG2),open('cols.json','w'))
print(d.shape,d.memory_usage(deep=True).sum()/1e6,'MB'); print(d.groupby(d.issue_d.dt.to_period('Q')).is_default.agg(['size','mean']).tail(14))
print('bureau non-null by year',d.groupby(d.issue_d.dt.year)[BUREAU].apply(lambda x:x.notna().mean().mean()).round(2).to_dict())
