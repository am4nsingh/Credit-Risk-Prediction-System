# Credit Risk Prediction System

<!-- DEMO LINK: after deploying on Streamlit Community Cloud, replace this comment with:
**[Try the live app](https://YOUR-APP-NAME.streamlit.app)** -->

**When someone applies for a loan, how likely are they to stop paying it back, and is the loan still worth making?**

This project answers both questions using real loans from LendingClub, a US company that let investors fund personal loans. A machine learning model estimates each borrower's risk of default. A simple profit rule then turns that risk into an approve or reject recommendation, and a web app shows the reasons behind it.

![The app: an applicant's risk, the recommendation and the factors behind it](docs/figures/app_screenshot.png)

## Results

The model was tested on 88,669 loans issued after all the loans it learned from.

| | This model | LendingClub's own grade |
|---|---|---|
| Ranking risk (AUC) | **0.714** | 0.682 |
| Profit on the test loans | **$10.7M** | $5.4M at best |

- **AUC** measures ranking. Given one borrower who defaulted and one who repaid, the model rates the defaulter as riskier about 71% of the time. Guessing would score 50%.
- **Profit** assumes the lender pays 4% a year for its money. Approving everyone would have lost $2.3M. The grade's figure uses its best possible cutoff, picked with hindsight.

### What these results don't show

- **The model might not beat LendingClub's grade in real use.** It learned from loans whose outcomes were only known years later. Trained only on outcomes a lender would have had at the time, it scored 0.661, below the grade's 0.674.
- **Profit depends on the 4% assumption.** With cheaper money, nearly every loan is worth making and the model adds little. At 6%, its profit is close to zero.
- **It covers 36-month loans from 2013 to 2015 only**, and only applicants LendingClub had already approved.
- **The borrower's state is left out on purpose.** Including it raised AUC by only 0.002 and profit by $0.3M, but widened the gap in approval rates between states from 8 to 36 points ([chart](docs/figures/state_ablation.png)). Location can stand in for protected traits, so the small gain wasn't worth it.

## How it works

1. **Collect finished loans.** Keep loans whose full term has ended, so the outcome is known, and use the latest 500,000.
2. **Describe each loan.** 76 facts known on the day it was issued, such as income, credit score, debt, loan amount and recent credit activity.
3. **Learn from the past, test on the future.** Train on loans up to July 2015, adjust on August and September, and test on October to December.
4. **Compare models.** Five types were trained. LightGBM, which combines many small decision trees, did best.
5. **Make the probabilities honest.** Calibration adjusts the scores so that, of the loans given a 20% risk, about 20% really default.
6. **Decide.** Approve a loan if its risk is below its *break-even point*: the risk at which the expected interest no longer covers the expected loss.

![Profit on the test loans under different approval rules](docs/figures/cost_threshold_analysis.png)

*Rejecting too many or too few loans both cost money. The break-even rule (green) gets close to the best possible single cutoff without having to search for it.*

## Why it's built this way

| Decision | Reason |
|---|---|
| Use only loans whose full term has ended | A recent loan that is already closed was usually repaid early, since defaults take time to appear. Including recent loans makes lending look safer than it is |
| Split by date, not at random | A real model always predicts the future from the past |
| Exclude anything recorded after the loan was issued | Payments and recoveries reveal the answer. A model using them looks excellent in testing and is useless in practice |
| Keep blanks as blanks | "Months since last missed payment" is empty for people who never missed one. Filling it in would erase good news |
| Measure losses instead of assuming them | An earlier version assumed a default costs 5 times a missed good loan. Real payments show a default loses about 37% of the loan, because most borrowers pay for a while first |
| Use one model, not a blend | Combining three model types improved AUC by only 0.002, not enough to justify the extra complexity |

## All models compared

| Model | ROC-AUC | PR-AUC | Brier | KS |
|---|---|---|---|---|
| **LightGBM (used in the app)** | **0.7142** | 0.2954 | **0.1169** | **0.3132** |
| CatBoost | 0.7132 | **0.2964** | 0.1171 | 0.3115 |
| Logistic Regression | 0.7083 | 0.2887 | 0.1174 | 0.3039 |
| Random Forest | 0.7048 | 0.2885 | 0.1182 | 0.2967 |
| Decision Tree | 0.6871 | 0.2586 | 0.1197 | 0.2736 |
| LendingClub's grade alone | 0.6818 | 0.2550 | 0.1200 | 0.2645 |

PR-AUC measures how well the model picks out defaulters; guessing would score 0.148. Brier is the error in the probabilities, so lower is better. KS is how far apart the scores of defaulters and repayers are. The 95% confidence interval for LightGBM's AUC is 0.710 to 0.719.

## Run it

The trained model is included, so the app works without downloading any data.

```bash
git clone https://github.com/am4nsingh/Credit-Risk-Prediction-System.git
cd Credit-Risk-Prediction-System
pip install -r requirements.txt
streamlit run app.py
```

Enter an applicant's details and press **Calculate Default Risk**. Credit-report details the app doesn't ask for are filled with typical values, so treat it as a demonstration, not a lending tool.

### Retrain the model

1. Download the [LendingClub data from Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) and put `accepted_2007_to_2018Q4.csv.gz` in a folder named `dataset/`.
2. Open `lending_club_models.ipynb` and run every cell except the second and third, which download and unzip the same data.

Training uses an NVIDIA GPU by default. To use the CPU instead, set the environment variable `LC_DEVICE=cpu` first. A full CPU run took about 16 minutes on a laptop with 16 GB of memory.

## What's in the repository

| File | Purpose |
|---|---|
| `lending_club_models.ipynb` | The full training process, from raw data to saved model |
| `app.py` | The web app |
| `credit_risk.py` | Calibration and break-even formulas shared by the notebook and the app |
| `model_artifacts.joblib` | The trained model and everything the app needs to use it |
| `experiments/` | Scripts for the comparisons that led to the final design |
| `docs/figures/` | All charts |

Built with Python, pandas, scikit-learn, LightGBM, CatBoost, Optuna, SHAP and Streamlit.

## Author

**Aman Singh** · [github.com/am4nsingh](https://github.com/am4nsingh)
