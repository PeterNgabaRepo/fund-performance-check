"""Judge a fund manager from a CSV of monthly returns.

python report.py                 uses data/sample.csv
python report.py my_returns.csv  uses your own file with the same columns
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import metrics as m
from power import detection_rate, years_needed
from regression import beta_through_zero, fit, manager_change

HERE = Path(__file__).parent
COLUMNS = ["month", "fund", "benchmark", "cash", "small_minus_large", "growth_minus_value", "new_manager"]


def load(path):
    df = pd.read_csv(path)
    missing = [c for c in COLUMNS if c not in df]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    if df[COLUMNS].isna().any().any():
        raise ValueError("Some months have blank values")
    if df["fund"].abs().max() > 1:
        raise ValueError("Returns should be decimals (0.01 for 1%), not percents")
    if set(df["new_manager"]) - {0, 1}:
        raise ValueError("new_manager should be 0 or 1")
    return df


def summary(df):
    ex_f, ex_b = df.fund - df.cash, df.benchmark - df.cash
    f = fit(ex_f, {"beta": ex_b})
    lo, hi = f.interval("alpha")
    return {
        "months": len(df),
        "fund_return": m.annual_return(df.fund), "bench_return": m.annual_return(df.benchmark),
        "fund_vol": m.annual_volatility(df.fund), "bench_vol": m.annual_volatility(df.benchmark),
        "fund_sharpe": m.sharpe(df.fund, df.cash), "bench_sharpe": m.sharpe(df.benchmark, df.cash),
        "gap": m.risk_matched_gap(df.fund, df.benchmark, df.cash),
        "fund_treynor": m.treynor(df.fund, df.cash, f["beta"]),
        "bench_treynor": m.treynor(df.benchmark, df.cash, 1),
        "alpha": 12 * f["alpha"], "alpha_lo": 12 * lo, "alpha_hi": 12 * hi, "p": f.p("alpha"),
        "beta": f["beta"], "r2": f.r_squared,
    }


def main(path):
    df = load(path)
    periods = {"Whole record": df}
    if df.new_manager.nunique() == 2:
        periods["Old manager"] = df[df.new_manager == 0]
        periods["New manager"] = df[df.new_manager == 1]
    print(f"{'':14}{'Fund':>8}{'Bench':>8}{'Sharpe':>8}{'Bench':>7}{'Same-risk':>11}{'Alpha/yr':>10}{'95% range':>18}{'p':>7}{'Beta':>6}")
    for name, part in periods.items():
        s = summary(part)
        print(f"{name:14}{s['fund_return']:8.1%}{s['bench_return']:8.1%}{s['fund_sharpe']:8.2f}{s['bench_sharpe']:7.2f}"
              f"{s['gap']:+11.1%}{s['alpha']:+10.1%}{s['alpha_lo']:+9.1%} to {s['alpha_hi']:+.1%}{s['p']:7.2f}{s['beta']:6.2f}")

    whole = summary(df)
    print(f"\nTreynor ratio (return above cash per unit of beta): fund {whole['fund_treynor']:+.3f}, benchmark {whole['bench_treynor']:+.3f}")

    ex_f, ex_b = df.fund - df.cash, df.benchmark - df.cash
    three = fit(ex_f, {"market": ex_b, "small": df.small_minus_large, "growth": df.growth_minus_value})
    print(f"\nThree factors: alpha {12*three['alpha']:+.1%} a year (p = {three.p('alpha'):.2f}), R-squared {three.r_squared:.3f}")
    for k in ("market", "small", "growth"):
        print(f"  {k:8}{three[k]:+.2f}  (p = {three.p(k):.3f})")
    if len(periods) == 3:
        c = manager_change(ex_f, ex_b, df.new_manager)
        lo, hi = c.interval("alpha_change")
        print(f"\nChange in alpha with the new manager: {12*c['alpha_change']:+.1%} a year "
              f"(95% range {12*lo:+.1%} to {12*hi:+.1%}, p = {c.p('alpha_change'):.2f})")
    print(f"\nExcel trap: beta is {fit(ex_f, {'b': ex_b})['b']:.3f} with an intercept, "
          f"{beta_through_zero(ex_f, ex_b):.3f} with alpha forced to zero.")
    print("\nHow often would real skill show up? (3% tracking noise a year)")
    for a in (0.01, 0.02, 0.03):
        print(f"  {a:.0%} alpha: 5 years {detection_rate(a, 60, 0.03):.0%}, 10 years {detection_rate(a, 120, 0.03):.0%}; "
              f"about {years_needed(a, 0.03):.0f} years for an 80% chance")
    return df


def chart(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    years = np.arange(2, 31, 2)
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    for a, color in ((0.03, "#1b4965"), (0.02, "#3a86a8"), (0.01, "#9aa5b1")):
        y = [100 * detection_rate(a, int(t) * 12, 0.03, trials=6000) for t in years]
        ax.plot(years, y, color=color, lw=2)
        ax.text(30.4, y[-1], f"{a:.0%} a year", color=color, va="center", fontsize=9)
    ax.axvline(5, color="#c0392b", lw=1, ls="--")
    ax.text(5.3, 3, "5 years", color="#c0392b", fontsize=9)
    ax.set(xlim=(2, 34), ylim=(0, 103), xlabel="Years of monthly returns", ylabel="Chance the skill is found (%)")
    ax.set_title("After five years, even a 2%-a-year edge usually goes unseen", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks([5, 10, 15, 20, 25, 30])
    fig.tight_layout()
    fig.savefig(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / "data" / "sample.csv")
    if len(sys.argv) == 1:
        chart(HERE / "results" / "power.png")
