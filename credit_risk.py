"""Logic shared by the training notebook and app.py, so training and serving cannot drift apart."""
import numpy as np
from sklearn.linear_model import LogisticRegression


class BetaCalibrator:
    """Beta calibration (Kull, Silva Filho & Flach, AISTATS 2017).

    Fits a logistic regression on [log p, -log(1-p)]. Unlike isotonic regression the result is
    smooth, so it does not create ties between applicants.
    """

    @staticmethod
    def _features(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.column_stack([np.log(p), -np.log(1 - p)])

    def fit(self, p, y):
        self.lr_ = LogisticRegression(C=1e6, max_iter=1000).fit(self._features(p), np.asarray(y))
        return self

    def transform(self, p):
        return self.lr_.predict_proba(self._features(p))[:, 1]


def monthly_installment(loan_amnt, annual_rate_pct, months=36):
    """Standard amortised payment."""
    r = annual_rate_pct / 1200
    return loan_amnt * r / (1 - (1 + r) ** -months)


def loan_stakes(loan_amnt, total_payment, lgd, interest_capture, funding_cost, funded_years=1.5):
    """Expected dollars (gained if the loan is repaid, lost if it defaults).

    funded_years is the approximate average time each dollar of a 36-month amortising loan is
    outstanding; funding_cost is the lender's annual cost of capital.
    """
    loan = np.asarray(loan_amnt, dtype=float)
    funding = funding_cost * funded_years * loan
    gain = interest_capture * np.clip(np.asarray(total_payment, dtype=float) - loan, 0, None) - funding
    return gain, lgd * loan + funding


def break_even_pd(loan_amnt, total_payment, **economics):
    """Default probability at which a loan's expected profit is zero. Approve below it."""
    gain, loss = loan_stakes(loan_amnt, total_payment, **economics)
    return np.clip(gain / (gain + loss), 0, 1)
