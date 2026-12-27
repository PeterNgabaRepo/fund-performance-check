"""Return and risk measures for monthly fund returns.

Returns are decimals: 0.01 means 1% in a month.
"""
import numpy as np

MONTHS = 12


def annual_return(returns):
    """Compound yearly return."""
    r = np.asarray(returns, dtype=float)
    return np.prod(1 + r) ** (MONTHS / len(r)) - 1


def annual_volatility(returns):
    return np.std(returns, ddof=1) * np.sqrt(MONTHS)


def sharpe(returns, risk_free):
    """Compound yearly return above cash, per unit of volatility."""
    return (annual_return(returns) - annual_return(risk_free)) / annual_volatility(returns)


def risk_matched_gap(fund, benchmark, risk_free):
    """Graham-Harvey style gap (their second measure, in a simple form).

    Mix the fund with cash (or borrow) until it is as volatile as the
    benchmark, then compare yearly returns. Above zero: the fund paid
    more for the same risk.
    """
    weight = annual_volatility(benchmark) / annual_volatility(fund)
    cash = annual_return(risk_free)
    matched = weight * annual_return(fund) + (1 - weight) * cash
    return matched - annual_return(benchmark)


def treynor(returns, risk_free, beta):
    """Yearly return above cash, per unit of market risk."""
    return (annual_return(returns) - annual_return(risk_free)) / beta
