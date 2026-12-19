import pandas as pd, numpy as np, gzip
P='../dataset/accepted_2007_to_2018Q4.csv.gz'
with gzip.open(P,'rt',encoding='utf-8',errors='ignore') as f: allc=f.readline().strip().split(',')
leak=set('''id member_id url policy_code funded_amnt funded_amnt_inv out_prncp out_prncp_inv total_pymnt total_pymnt_inv total_rec_prncp total_rec_int
total_rec_late_fee recoveries collection_recovery_fee last_pymnt_d last_pymnt_amnt next_pymnt_d last_credit_pull_d last_fico_range_high last_fico_range_low
hardship_flag hardship_type hardship_reason hardship_status deferral_term hardship_amount hardship_start_date hardship_end_date payment_plan_start_date hardship_length
hardship_dpd hardship_loan_status orig_projected_additional_accrued_interest hardship_payoff_balance_amount hardship_last_payment_amount disbursement_method
debt_settlement_flag debt_settlement_flag_date settlement_status settlement_date settlement_amount settlement_percentage settlement_term pymnt_plan'''.split())
use=[c for c in allc if c not in leak and not c.startswith('sec_app') and c not in ('desc','title','emp_title','revol_bal_joint')]
print(len(use))
df=pd.read_csv(P,usecols=use,low_memory=False)
df['issue_d']=pd.to_datetime(df['issue_d'],format='%b-%Y')
good=['Fully Paid','Does not meet the credit policy. Status:Fully Paid']; bad=['Charged Off','Default','Does not meet the credit policy. Status:Charged Off']
df=df[df.loan_status.isin(good+bad)].copy()
df['is_default']=df.loan_status.isin(bad).astype(int)
df['term_m']=df.term.str.extract(r'(\d+)')[0].astype(float)
df['cutoff_months']=((pd.Timestamp('2018-12-01')-df.issue_d).dt.days/30.44)
df['matured']=df.cutoff_months>=df.term_m
df.to_parquet('resolved.parquet')
print(df.shape, df.matured.mean())
print(df.groupby(df.issue_d.dt.year).agg(n=('is_default','size'),dr=('is_default','mean'),matured=('matured','mean')))
