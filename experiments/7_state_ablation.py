"""Does the model lean on `addr_state`, and what happens to decisions if it is removed?

The dataset has no race, sex or age, so a true disparate-impact test is impossible. What it
can measure is how much a possible proxy (the borrower's state) contributes: accuracy, profit,
approval rates and calibration with and without it.

The deployed model does not use state; this script is the evidence for that choice. Data
preparation is the notebook's own (cells 0, 3 and 5), with LC_USE_STATE=1 adding state back, so
the split, features and economics match the published results.

Run from anywhere:   LC_DEVICE=cpu python experiments/7_state_ablation.py
Needs ~3 GB of free memory. Takes ~10 minutes on a laptop CPU.
Writes docs/figures/state_ablation.png and prints the results.
"""
import json
import os
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)                      # the notebook uses paths relative to the repo root
sys.path.insert(0, ROOT)
os.environ.setdefault('LC_DEVICE', 'cpu')
os.environ['LC_USE_STATE'] = '1'    # add state back for this comparison only
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_savefig, _show = plt.savefig, plt.show
plt.savefig = lambda *a, **k: None   # do not overwrite the notebook's figures while replaying it
plt.show = lambda *a, **k: None

nb = json.load(open('lending_club_models.ipynb', encoding='utf-8'))
ns = {'__name__': 'notebook'}
for i in (0, 3, 5):
    exec(compile(''.join(nb['cells'][i]['source']), f'notebook cell {i}', 'exec'), ns)
plt.savefig, plt.show = _savefig, _show

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from credit_risk import BetaCalibrator, break_even_pd

X_train_gb, X_val_gb, X_test_gb = ns['X_train_gb'], ns['X_val_gb'], ns['X_test_gb']
X_train, X_test = ns['X_train'], ns['X_test']
y_train, y_val, y_test = ns['y_train'], ns['y_val'], ns['y_test']
pnl_train, pnl_test = ns['pnl_train'], ns['pnl_test']
cats_all = ns['categorical_features_for_boost']

# ---- Economics, measured on 36-month training loans exactly as notebook cell 15 does -------------
is_36 = (X_train['term_in_months'] == 36).values
bad, good = is_36 & (y_train == 1).values, is_36 & (y_train == 0).values
LGD = float(-pnl_train[bad].sum() / X_train.loc[bad, 'loan_amnt'].sum())
CAPTURE = float(pnl_train[good].sum() / (X_train.loc[good, 'total_payment'] - X_train.loc[good, 'loan_amnt']).sum())

# ---- Same hyperparameters as the deployed model; refit on CPU with and without state --------------
art = joblib.load('model_artifacts.joblib')
params = art['model'].get_params()
cols_all = list(X_train_gb.columns)
assert [c for c in cols_all if c != 'addr_state'] == list(art['feature_columns'])
if params.get('monotone_constraints') is not None:   # align with the extra column (0 = unconstrained)
    mono = dict(zip(art['feature_columns'], params['monotone_constraints']))
    params['monotone_constraints'] = [mono.get(c, 0) for c in cols_all]
params.update(device='cpu', n_jobs=-1, verbose=-1)


def fit(drop=()):
    cols = [c for c in cols_all if c not in drop]
    p = dict(params)
    if p.get('monotone_constraints') is not None:
        p['monotone_constraints'] = [m for c, m in zip(cols_all, p['monotone_constraints']) if c not in drop]
    cats = [c for c in cats_all if c not in drop]
    m = lgb.LGBMClassifier(**p)
    m.fit(X_train_gb[cols], y_train, eval_set=[(X_val_gb[cols], y_val)], eval_metric='auc',
          callbacks=[lgb.early_stopping(100, verbose=False)], categorical_feature=cats)
    cal = BetaCalibrator().fit(m.predict_proba(X_val_gb[cols])[:, 1], y_val)
    return m, cal.transform(m.predict_proba(X_test_gb[cols])[:, 1]), cols


print('Fitting with state ...')
m_with, p_with, cols_with = fit()
print('Fitting without state ...')
m_wo, p_wo, cols_wo = fit(drop=('addr_state',))

yt = y_test.values
loan = X_test['loan_amnt'].values.astype(float)

# ---- 1. Does state matter for accuracy? ------------------------------------------------------
auc_w, auc_wo = roc_auc_score(yt, p_with), roc_auc_score(yt, p_wo)
rng = np.random.RandomState(42)
diffs = []
for _ in range(500):
    idx = rng.randint(0, len(yt), len(yt))
    diffs.append(roc_auc_score(yt[idx], p_with[idx]) - roc_auc_score(yt[idx], p_wo[idx]))
lo, hi = np.percentile(diffs, [2.5, 97.5])
gain = pd.Series(m_with.booster_.feature_importance('gain'), index=cols_with)
gain_share = gain['addr_state'] / gain.sum()
gain_rank = int((gain > gain['addr_state']).sum() + 1)
print(f"\nTest AUC  with state {auc_w:.4f}   without {auc_wo:.4f}   "
      f"difference {auc_w - auc_wo:+.4f} (95% CI {lo:+.4f} to {hi:+.4f})")
print(f"State's share of total split gain: {gain_share:.2%}  (rank {gain_rank} of {len(cols_with)})")

# ---- 2. Does state matter for profit and decisions? ------------------------------------------
rows = []
for fc in (0.0, 0.02, 0.04, 0.06):
    be = break_even_pd(X_test['loan_amnt'], X_test['total_payment'], lgd=LGD, interest_capture=CAPTURE, funding_cost=fc)
    net = pnl_test.values - fc * 1.5 * loan
    a_w, a_wo = p_with < be, p_wo < be
    rows.append({'Funding cost': f'{fc:.0%}', 'Profit with state $M': round(net[a_w].sum() / 1e6, 2),
                 'Profit without $M': round(net[a_wo].sum() / 1e6, 2),
                 'Approved with': f'{a_w.mean():.1%}', 'Approved without': f'{a_wo.mean():.1%}',
                 'Decisions that differ': f'{(a_w != a_wo).mean():.1%}'})
print('\nProfit and decisions (break-even rule):')
print(pd.DataFrame(rows).to_string(index=False))

FC = 0.04
be = break_even_pd(X_test['loan_amnt'], X_test['total_payment'], lgd=LGD, interest_capture=CAPTURE, funding_cost=FC)
d = pd.DataFrame({'state': X_test['addr_state'].values, 'y': yt, 'p_with': p_with, 'p_wo': p_wo,
                  'ok_with': p_with < be, 'ok_wo': p_wo < be})

# ---- 3. Approval rate and calibration by state (states with >= 1,000 test loans) ----------------
g = d.groupby('state').agg(n=('y', 'size'), default_rate=('y', 'mean'), pred_with=('p_with', 'mean'),
                           pred_wo=('p_wo', 'mean'), appr_with=('ok_with', 'mean'), appr_wo=('ok_wo', 'mean'))
g = g[g.n >= 1000].copy()
g['gap_with'] = (g.pred_with - g.default_rate).abs()
g['gap_wo'] = (g.pred_wo - g.default_rate).abs()
print(f"\n{len(g)} states with >= 1,000 test loans, covering {g.n.sum() / len(d):.1%} of the test set")
print(f"Approval rate across states, with state:    min {g.appr_with.min():.1%}  max {g.appr_with.max():.1%}  "
      f"spread {100 * (g.appr_with.max() - g.appr_with.min()):.1f} pts  sd {100 * g.appr_with.std():.1f} pts")
print(f"Approval rate across states, without state: min {g.appr_wo.min():.1%}  max {g.appr_wo.max():.1%}  "
      f"spread {100 * (g.appr_wo.max() - g.appr_wo.min()):.1f} pts  sd {100 * g.appr_wo.std():.1f} pts")
print(f"Correlation of state approval rates, with vs without: {np.corrcoef(g.appr_with, g.appr_wo)[0, 1]:.3f}")
print(f"Mean absolute gap, predicted vs observed default rate by state: "
      f"with {100 * g.gap_with.mean():.2f} pts, without {100 * g.gap_wo.mean():.2f} pts")
print(f"Largest gap: with {100 * g.gap_with.max():.2f} pts ({g.gap_with.idxmax()}), "
      f"without {100 * g.gap_wo.max():.2f} pts ({g.gap_wo.idxmax()})")
chg = (g.appr_wo - g.appr_with) * 100
print(f"Removing state moves a state's approval rate by {chg.abs().mean():.2f} pts on average; "
      f"largest: {chg.abs().idxmax()} {chg[chg.abs().idxmax()]:+.2f} pts")
print('\nBiggest movers (approval-rate change, points):')
print(chg.reindex(chg.abs().sort_values(ascending=False).index).head(6).round(2).to_string())

# ---- Figure -------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 5.6), facecolor='white')
lim = (100 * min(g.appr_with.min(), g.appr_wo.min()) - 2, 100 * max(g.appr_with.max(), g.appr_wo.max()) + 2)
ax.plot(lim, lim, color='#c8c8c8', linewidth=1, zorder=1)
ax.scatter(100 * g.appr_wo, 100 * g.appr_with, s=26 + g.n / g.n.max() * 120, color='#257de0',
           edgecolor='white', linewidth=1.2, zorder=2)
for s in chg.abs().sort_values(ascending=False).index[:4]:
    ax.annotate(s, (100 * g.appr_wo[s], 100 * g.appr_with[s]), xytext=(6, 4), textcoords='offset points',
                fontsize=9, color='#191919')
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('Approval rate without state (%)', color='#666666')
ax.set_ylabel('Approval rate with state (%)', color='#666666')
spread = lambda col: 100 * (g[col].max() - g[col].min())
ax.set_title(f'Approval rate by state: {spread("appr_with"):.0f} points apart with state,\n'
             f'{spread("appr_wo"):.0f} points apart without it', loc='left', fontsize=12, color='#191919')
ax.text(0, -0.17, f'Each dot is a state with 1,000+ test loans (size = loans). Grey line: no change when state is removed.\n'
        f'Break-even rule, {FC:.0%} funding cost, test set of {len(d):,} loans.',
        transform=ax.transAxes, fontsize=8.5, color='#666666', va='top')
for sp in ('top', 'right'):
    ax.spines[sp].set_visible(False)
for sp in ('left', 'bottom'):
    ax.spines[sp].set_color('#c8c8c8')
ax.tick_params(colors='#666666')
ax.grid(color='#eeeeee', linewidth=0.8, zorder=0)
os.makedirs('docs/figures', exist_ok=True)
fig.savefig('docs/figures/state_ablation.png', dpi=160, bbox_inches='tight', facecolor='white')
print('\nSaved docs/figures/state_ablation.png')
