"""How often can this many months of data spot a skilled manager?"""
import numpy as np
from scipy import stats


def detection_rate(alpha_year, months, tracking_vol_year, trials=20000, level=0.05, seed=1):
    """Share of simulated funds whose alpha is found: positive, p below `level`."""
    rng = np.random.default_rng(seed)
    hits = 0
    crit = stats.t.ppf(1 - level / 2, months - 2)
    for start in range(0, trials, 2000):
        n = min(2000, trials - start)
        market = rng.normal(0.08 / 12, 0.15 / np.sqrt(12), (n, months))
        noise = rng.normal(0, tracking_vol_year / np.sqrt(12), (n, months))
        y = alpha_year / 12 + 0.9 * market + noise
        mx, my = market.mean(1, keepdims=True), y.mean(1, keepdims=True)
        sxx = ((market - mx) ** 2).sum(1)
        beta = ((market - mx) * (y - my)).sum(1) / sxx
        alpha = my[:, 0] - beta * mx[:, 0]
        resid = y - alpha[:, None] - beta[:, None] * market
        s2 = (resid ** 2).sum(1) / (months - 2)
        se = np.sqrt(s2 * (1 / months + mx[:, 0] ** 2 / sxx))
        hits += np.sum(alpha / se > crit)
    return hits / trials


def years_needed(alpha_year, tracking_vol_year, target=0.8):
    """Rough years of monthly data needed to find alpha `target` of the time."""
    z = stats.norm.ppf(0.975) + stats.norm.ppf(target)
    # The market's own Sharpe ratio (0.08 / 0.15 here) widens the error on alpha.
    return (z * tracking_vol_year / alpha_year) ** 2 * (1 + (0.08 / 0.15) ** 2 / 12)
