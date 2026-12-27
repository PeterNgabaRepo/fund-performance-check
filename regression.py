"""Alpha and beta by least squares, with standard errors."""
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class Fit:
    names: list
    coef: np.ndarray
    se: np.ndarray
    df: int
    r_squared: float

    def __getitem__(self, name):
        return self.coef[self.names.index(name)]

    def t(self, name):
        i = self.names.index(name)
        return self.coef[i] / self.se[i]

    def p(self, name):
        return 2 * stats.t.sf(abs(self.t(name)), self.df)

    def interval(self, name, level=0.95):
        i = self.names.index(name)
        half = stats.t.ppf(0.5 + level / 2, self.df) * self.se[i]
        return self.coef[i] - half, self.coef[i] + half


def fit(y, factors):
    """Regress y on a dict of factors. The intercept ("alpha") is always kept."""
    y = np.asarray(y, dtype=float)
    names = ["alpha", *factors]
    X = np.column_stack([np.ones(len(y)), *[np.asarray(v, dtype=float) for v in factors.values()]])
    df = len(y) - X.shape[1]
    if df <= 0:
        raise ValueError("Not enough months for this many factors")
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("Two factors carry the same information")
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    variance = resid @ resid / df
    se = np.sqrt(np.diag(variance * np.linalg.inv(X.T @ X)))
    r2 = 1 - resid @ resid / np.sum((y - y.mean()) ** 2)
    return Fit(names, coef, se, df, r2)


def beta_through_zero(y, x):
    """What Excel's LINEST(y, x, , TRUE) returns: beta with alpha forced to zero.

    Kept only to show the mistake. Do not use it to judge a manager.
    """
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    return x @ y / (x @ x)


def manager_change(y, market, new_manager):
    """Did alpha move when the manager changed? Beta may change too."""
    d = np.asarray(new_manager, dtype=float)
    m = np.asarray(market, dtype=float)
    return fit(y, {"beta": m, "alpha_change": d, "beta_change": d * m})
