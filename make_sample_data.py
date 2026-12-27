"""Write data/sample.csv: made-up monthly returns with a known answer.

Old manager (months 1-60): alpha is -2% a year.
New manager (months 61-120): alpha is +1% a year.
Beta 0.90, small-stock tilt 0.10, growth tilt 0.15 throughout.
"""
import csv
from datetime import date
from pathlib import Path

import numpy as np

MONTHS = 120
CHANGE = 60


def build(seed=7):
    rng = np.random.default_rng(seed)
    cash = np.clip(0.003 + np.cumsum(rng.normal(0, 0.0001, MONTHS)), 0.0005, None)
    market = rng.normal(0.08 / 12, 0.15 / np.sqrt(12), MONTHS)
    size = rng.normal(0.01 / 12, 0.08 / np.sqrt(12), MONTHS)
    growth = rng.normal(0.0, 0.08 / np.sqrt(12), MONTHS)
    alpha = np.where(np.arange(MONTHS) < CHANGE, -0.02 / 12, 0.01 / 12)
    fund = cash + alpha + 0.9 * market + 0.1 * size + 0.15 * growth + rng.normal(0, 0.03 / np.sqrt(12), MONTHS)
    rows = []
    for i in range(MONTHS):
        rows.append({
            "month": date(2016 + i // 12, i % 12 + 1, 1).strftime("%Y-%m"),
            "fund": fund[i], "benchmark": cash[i] + market[i], "cash": cash[i],
            "small_minus_large": size[i], "growth_minus_value": growth[i],
            "new_manager": int(i >= CHANGE),
        })
    return rows


if __name__ == "__main__":
    out = Path(__file__).parent / "data" / "sample.csv"
    rows = build()
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()})
    print("Wrote", out)
