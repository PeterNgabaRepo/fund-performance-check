# Fund performance check

Did a fund manager beat the market, or just take more risk? This tool answers that from monthly returns. By Peter Ngaba.

## Result

**Five years of returns is usually too short to tell a skilled manager from an average one.**

| Real skill (alpha per year) | Found after 5 years | Found after 10 years | Years needed for an 80% chance |
|---|---|---|---|
| 1% | 11% | 18% | about 72 |
| 2% | 30% | 55% | about 18 |
| 3% | 58% | 87% | about 8 |

![Chance of finding a skilled manager, by years of data](results/power.png)

These come from 20,000 simulated funds per row. Each fund strays from its benchmark by 3% a year, which is an assumption. A fund that strays more needs a longer record.

## Example

The sample data is made up, so the right answer is known. The old manager loses 2% a year against the market and the new one gains 1%.

| Period | Fund | Benchmark | Return gap at the same risk | Alpha per year | 95% range | Beta |
|---|---|---|---|---|---|---|
| Whole record | -1.7% | 1.3% | -3.2% | -3.1% | -5.0% to -1.1% | 0.90 |
| Old manager | -7.5% | -2.8% | -5.7% | -5.6% | -8.3% to -2.9% | 0.88 |
| New manager | 4.5% | 5.5% | -0.9% | -0.7% | -3.4% to +2.0% | 0.91 |

- The tool correctly flags the old manager as bad, but overstates how bad.
- It cannot tell that the new manager has skill. The estimate is slightly negative, and the range includes the true +1%.
- It does find that things improved after the change: +4.9% a year (range +1.1% to +8.6%). The true improvement is 3%.

## What it measures

- **Alpha and beta:** a regression of the fund on its benchmark, both above the cash rate. Alpha is the return the market does not explain.
- **Three factors:** adds small stocks versus large, and growth versus value, so a style tilt is not mistaken for skill.
- **Sharpe and Treynor ratios:** return above cash per unit of total risk, and per unit of market risk.
- **Return gap at the same risk:** mixes the fund with cash until it is as volatile as the benchmark, then compares returns (after Graham and Harvey).
- **Manager change:** tests whether alpha moved when a new manager took over.

## An Excel mistake worth knowing

In my Excel version I typed `=LINEST(y, x, , TRUE)`. Leaving the third argument blank there made Excel force alpha to zero, so the sheet showed an alpha of 0 with an error beside it. The tool that judges managers was quietly assuming they had no skill. Writing `TRUE` for that argument fixes it. The code here always keeps alpha, and a test shows the difference.

## Run it

```
pip install -r requirements.txt
python report.py                  # sample data
python report.py my_returns.csv   # your own, same columns as data/sample.csv
python -m pytest
```

Returns are decimals: 0.01 means 1%.

## Limits

- The regressions assume steady, independent monthly noise. Real funds can have calm and rough stretches, which makes the ranges look tighter than they are.
- Checking many funds will turn up some "skilled" ones by luck.
- Fees and taxes count only if the returns you load already include them.
- The results depend on picking a fair benchmark.

## Where this came from

It started as an Excel case in my Asset Pricing class at Temple (fall 2026). The class template supplied the data, the returns and the Sharpe ratios. I added the regressions, alphas, factor models and Treynor ratios. The case and its data are not included here.

I rebuilt it in Python with AI help (Claude). The simulation, the manager-change test, the sample data and the tests are new in this version. The code gives the same numbers as my workbook for the measures they share, except the alpha affected by the mistake above, where it matches the workbook's separate regression table.
