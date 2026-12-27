import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import make_sample_data
import metrics as m
import report
from power import detection_rate, years_needed
from regression import beta_through_zero, fit, manager_change


@pytest.fixture
def df():
    return report.load(ROOT / "data" / "sample.csv")


def test_annual_return_by_hand():
    assert m.annual_return([0.01] * 12) == pytest.approx(1.01 ** 12 - 1)
    assert m.annual_return([0.10, -0.10] * 6) == pytest.approx(0.99 ** 6 - 1)


def test_volatility_by_hand():
    assert m.annual_volatility([0.01, 0.03]) == pytest.approx(0.02 / np.sqrt(2) * np.sqrt(12))


def test_sharpe_of_cash_like_growth():
    r, c = np.array([0.02, 0.00] * 12), np.full(24, 0.001)
    expect = ((1.02 ** 6) - 1.001 ** 12) / (np.std(r, ddof=1) * 12 ** 0.5)
    assert m.sharpe(r, c) == pytest.approx(expect)


def test_gap_is_zero_against_itself(df):
    assert m.risk_matched_gap(df.benchmark, df.benchmark, df.cash) == pytest.approx(0)


def test_gap_and_sharpe_agree_on_the_winner(df):
    for part in (df, df[df.new_manager == 0], df[df.new_manager == 1]):
        gap = m.risk_matched_gap(part.fund, part.benchmark, part.cash)
        diff = m.sharpe(part.fund, part.cash) - m.sharpe(part.benchmark, part.cash)
        assert np.sign(gap) == np.sign(diff)
        assert gap == pytest.approx(diff * m.annual_volatility(part.benchmark))


def test_treynor():
    r, c = [0.01] * 12, [0.0] * 12
    assert m.treynor(r, c, 2) == pytest.approx((1.01 ** 12 - 1) / 2)


def test_fit_matches_statsmodels(df):
    y = df.fund - df.cash
    X = pd.DataFrame({"a": df.benchmark - df.cash, "b": df.small_minus_large, "c": df.growth_minus_value})
    mine, ref = fit(y, dict(X.items())), sm.OLS(y, sm.add_constant(X)).fit()
    assert mine.coef == pytest.approx(ref.params.values)
    assert mine.se == pytest.approx(ref.bse.values)
    assert mine.p("alpha") == pytest.approx(ref.pvalues.iloc[0])
    assert mine.interval("alpha") == pytest.approx(tuple(ref.conf_int().iloc[0]))
    assert mine.r_squared == pytest.approx(ref.rsquared)


def test_exact_line_is_recovered():
    x = np.array([0.01, -0.02, 0.03, 0.00, 0.05])
    f = fit(0.002 + 1.5 * x, {"beta": x})
    assert f["alpha"] == pytest.approx(0.002) and f["beta"] == pytest.approx(1.5)


def test_forcing_zero_hides_alpha():
    x = np.array([0.01, 0.02, 0.03, 0.04])
    y = 0.01 + x
    assert fit(y, {"b": x})["b"] == pytest.approx(1)
    assert beta_through_zero(y, x) > 1.3


def test_manager_change_equals_two_separate_fits(df):
    y, x = df.fund - df.cash, df.benchmark - df.cash
    old, new = df.new_manager == 0, df.new_manager == 1
    c = manager_change(y, x, df.new_manager)
    a0, a1 = fit(y[old], {"b": x[old]})["alpha"], fit(y[new], {"b": x[new]})["alpha"]
    assert c["alpha_change"] == pytest.approx(a1 - a0)


def test_duplicate_factor_is_refused(df):
    x = df.benchmark - df.cash
    with pytest.raises(ValueError):
        fit(df.fund, {"a": x, "b": 2 * x})


def test_too_few_months_is_refused():
    with pytest.raises(ValueError):
        fit([0.01, 0.02], {"b": [0.01, 0.03]})


def test_no_skill_is_found_about_two_and_a_half_percent_of_the_time():
    assert detection_rate(0.0, 60, 0.03) == pytest.approx(0.025, abs=0.005)


def test_longer_records_find_more_skill():
    assert detection_rate(0.02, 60, 0.03) < detection_rate(0.02, 120, 0.03) < detection_rate(0.02, 240, 0.03)


def test_years_needed_matches_the_simulation():
    y = years_needed(0.02, 0.03)
    assert detection_rate(0.02, round(y * 12), 0.03) == pytest.approx(0.8, abs=0.03)


def test_sample_file_is_the_generated_one(df):
    made = pd.DataFrame(make_sample_data.build())
    assert df.fund.values == pytest.approx(made.fund.values, abs=1e-6)
    assert df.month.is_unique and len(df) == 120


@pytest.mark.parametrize("change, message", [
    (lambda d: d.drop(columns="cash"), "Missing"),
    (lambda d: d.assign(fund=d.fund * 100), "decimals"),
    (lambda d: d.assign(fund=np.nan), "blank"),
    (lambda d: d.assign(new_manager=2), "0 or 1"),
])
def test_bad_files_are_refused(df, tmp_path, change, message):
    change(df).to_csv(tmp_path / "x.csv", index=False)
    with pytest.raises(ValueError, match=message):
        report.load(tmp_path / "x.csv")


def test_report_runs_with_one_manager(df, tmp_path, capsys):
    df.assign(new_manager=0).to_csv(tmp_path / "one.csv", index=False)
    report.main(tmp_path / "one.csv")
    assert "Whole record" in capsys.readouterr().out
