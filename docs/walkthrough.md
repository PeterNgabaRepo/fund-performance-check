# Walkthrough

## The files

- `metrics.py`: yearly return, volatility, Sharpe, Treynor, and the same-risk gap.
- `regression.py`: least squares with standard errors, and the manager-change test.
- `power.py`: simulates funds with known skill and counts how often the test finds it.
- `make_sample_data.py`: builds the made-up fund.
- `report.py`: reads a CSV, prints the results, draws the chart.

## Questions someone may ask

**What is alpha?**
The return left over after paying for market risk. If a fund has a beta of 0.9 and the market earns 10% above cash, the fund should earn 9% above cash. Anything more is alpha.

**Why subtract the cash rate?**
Anyone can earn cash with no skill. The question is what the manager earned for taking risk.

**Why not just compare returns?**
A fund can win by borrowing or by holding riskier stocks. That is risk, not skill.

**Sharpe or Treynor?**
Sharpe divides by total risk, so it suits someone who holds only this fund. Treynor divides by market risk only, so it suits one fund among many.

**What does a p-value of 0.60 mean here?**
If the manager had no skill, results at least this far from zero would show up about 60% of the time. It does not prove there is no skill.

**Why three factors?**
A manager who simply holds growth stocks looks brilliant when growth stocks do well. The extra factors take that credit away.

**How does the manager-change test work?**
It adds a 0/1 column for the new manager, and that column times the market. The first measures the jump in alpha. The second lets beta move too.

**Why does 1% of skill take about 72 years to find?**
The error on alpha shrinks with the square root of time. Halving the alpha means four times as many years.

**What would you improve?**
Standard errors that allow for calm and rough periods (Newey-West), and a correction for testing many funds at once.
