import numpy as np


def _clean_returns(returns: np.ndarray) -> np.ndarray:
    arr = np.asarray(returns, dtype=float)
    return arr[np.isfinite(arr)]


def cumulative_return(equity_curve: np.ndarray) -> float:
    return (equity_curve[-1] / equity_curve[0]) - 1


def annual_return(equity_curve: np.ndarray, periods_per_year: int = 252) -> float:
    total_return = equity_curve[-1] / equity_curve[0]
    n_periods = max(len(equity_curve) - 1, 1)
    return total_return ** (periods_per_year / n_periods) - 1


def volatility(returns: np.ndarray, periods_per_year: int = 252) -> float:
    returns = _clean_returns(returns)
    if returns.size == 0:
        return np.nan
    return np.std(returns) * np.sqrt(periods_per_year)
def sharpe_ratio(
        returns: np.ndarray,
        risk_free_rate: float = 0.0,
        periods_per_year: int = 252
) -> float:
    returns = _clean_returns(returns)
    if returns.size == 0:
        return np.nan
    excess_returns = returns - risk_free_rate / periods_per_year
    std = np.std(excess_returns)
    if std == 0:
        return np.nan
    return np.mean(excess_returns) / std * np.sqrt(periods_per_year)
def maximum_drawdown(equity_curve: np.ndarray) -> float:
    peak = np.maximum.accumulate(equity_curve)
    drawdown = (equity_curve - peak) / peak
    return drawdown.min()


def sortino_ratio(
        returns: np.ndarray,
        risk_free_rate: float = 0.0,
        periods_per_year: int = 252
) -> float:
    returns = _clean_returns(returns)
    if returns.size == 0:
        return np.nan
    downside_returns = returns[returns < 0]
    if downside_returns.size == 0:
        return np.nan
    downside_std = np.std(downside_returns)
    excess_return = np.mean(returns) - risk_free_rate / periods_per_year
    if downside_std == 0:
        return np.nan
    return excess_return / downside_std * np.sqrt(periods_per_year)


def calmar_ratio(
        equity_curve: np.ndarray,
        periods_per_year: int = 252
) -> float:
    ar = annual_return(equity_curve, periods_per_year)
    mdd = abs(maximum_drawdown(equity_curve))
    return ar / mdd if mdd != 0 else np.nan


def win_rate(returns: np.ndarray) -> float:
    returns = _clean_returns(returns)
    if returns.size == 0:
        return np.nan
    wins = returns[returns > 0]
    return len(wins) / returns.size


def evaluate_strategy(
        returns: np.ndarray,
        equity_curve: np.ndarray
) -> dict:
    return {
        "cumulative_return": cumulative_return(equity_curve),
        "annual_return": annual_return(equity_curve),
        "volatility": volatility(returns),
        "sharpe_ratio": sharpe_ratio(returns),
        "sortino_ratio": sortino_ratio(returns),
        "max_drawdown": maximum_drawdown(equity_curve),
        "calmar_ratio": calmar_ratio(equity_curve),
        "win_rate": win_rate(returns)
    }
