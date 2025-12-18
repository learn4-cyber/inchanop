"""
Portfolio Optimizer Module
Mean-variance portfolio optimization using scipy.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Dict, Tuple, Optional


def calculate_portfolio_stats(
    weights: np.ndarray,
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    trading_days: int = 252
) -> Tuple[float, float]:
    """
    Calculate annualized portfolio return and volatility.

    Args:
        weights: Portfolio weights
        mean_returns: Mean daily returns
        cov_matrix: Covariance matrix of returns
        trading_days: Number of trading days per year

    Returns:
        Tuple of (annualized return, annualized volatility)
    """
    portfolio_return = np.sum(mean_returns * weights) * trading_days
    portfolio_volatility = np.sqrt(
        np.dot(weights.T, np.dot(cov_matrix, weights))
    ) * np.sqrt(trading_days)

    return portfolio_return, portfolio_volatility


def negative_sharpe_ratio(
    weights: np.ndarray,
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    risk_free_rate: float = 0.02,
    trading_days: int = 252
) -> float:
    """
    Calculate negative Sharpe ratio (for minimization).

    Args:
        weights: Portfolio weights
        mean_returns: Mean daily returns
        cov_matrix: Covariance matrix of returns
        risk_free_rate: Annual risk-free rate
        trading_days: Number of trading days per year

    Returns:
        Negative Sharpe ratio
    """
    p_return, p_volatility = calculate_portfolio_stats(
        weights, mean_returns, cov_matrix, trading_days
    )

    sharpe = (p_return - risk_free_rate) / p_volatility
    return -sharpe


def portfolio_volatility(
    weights: np.ndarray,
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    trading_days: int = 252
) -> float:
    """
    Calculate portfolio volatility (for minimum variance optimization).
    """
    return np.sqrt(
        np.dot(weights.T, np.dot(cov_matrix, weights))
    ) * np.sqrt(trading_days)


def optimize_portfolio(
    returns: pd.DataFrame,
    objective: str = 'sharpe',
    risk_free_rate: float = 0.02,
    target_return: Optional[float] = None,
    allow_short: bool = False
) -> Dict:
    """
    Optimize portfolio weights using mean-variance optimization.

    Args:
        returns: DataFrame of asset returns
        objective: 'sharpe' for max Sharpe ratio, 'min_variance' for minimum variance,
                   'target_return' for minimum variance at target return
        risk_free_rate: Annual risk-free rate
        target_return: Target annual return (for 'target_return' objective)
        allow_short: Whether to allow short selling

    Returns:
        Dictionary with optimal weights and portfolio statistics
    """
    n_assets = len(returns.columns)

    if n_assets == 0:
        raise ValueError("No assets available for optimization. Check data loading.")

    mean_returns = returns.mean().values
    cov_matrix = returns.cov().values

    # Initial guess: equal weights
    init_weights = np.array([1.0 / n_assets] * n_assets)

    # Constraints
    constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x) - 1}]  # weights sum to 1

    if objective == 'target_return' and target_return is not None:
        constraints.append({
            'type': 'eq',
            'fun': lambda x: np.sum(mean_returns * x) * 252 - target_return
        })

    # Bounds
    if allow_short:
        bounds = tuple((-1, 1) for _ in range(n_assets))
    else:
        bounds = tuple((0, 1) for _ in range(n_assets))

    # Select objective function
    if objective == 'sharpe':
        obj_func = lambda w: negative_sharpe_ratio(
            w, mean_returns, cov_matrix, risk_free_rate
        )
    else:  # min_variance or target_return
        obj_func = lambda w: portfolio_volatility(w, mean_returns, cov_matrix)

    # Optimize
    result = minimize(
        obj_func,
        init_weights,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000, 'ftol': 1e-10}
    )

    if not result.success:
        print(f"Warning: Optimization may not have converged: {result.message}")

    optimal_weights = result.x

    # Clean up very small weights
    optimal_weights[optimal_weights < 1e-6] = 0
    optimal_weights = optimal_weights / optimal_weights.sum()  # Re-normalize

    # Calculate portfolio statistics
    ann_return, ann_volatility = calculate_portfolio_stats(
        optimal_weights, mean_returns, cov_matrix
    )
    sharpe = (ann_return - risk_free_rate) / ann_volatility

    return {
        'weights': dict(zip(returns.columns, optimal_weights)),
        'expected_annual_return': ann_return,
        'expected_annual_volatility': ann_volatility,
        'sharpe_ratio': sharpe,
        'optimization_success': result.success
    }


def calculate_efficient_frontier(
    returns: pd.DataFrame,
    n_points: int = 50,
    risk_free_rate: float = 0.02,
    allow_short: bool = False
) -> pd.DataFrame:
    """
    Calculate the efficient frontier.

    Args:
        returns: DataFrame of asset returns
        n_points: Number of points on the frontier
        risk_free_rate: Annual risk-free rate
        allow_short: Whether to allow short selling

    Returns:
        DataFrame with frontier portfolios
    """
    mean_returns = returns.mean().values
    cov_matrix = returns.cov().values

    # Find min and max return portfolios
    min_var_result = optimize_portfolio(returns, 'min_variance', allow_short=allow_short)
    max_return_idx = np.argmax(mean_returns)

    min_ret = min_var_result['expected_annual_return']
    max_ret = mean_returns[max_return_idx] * 252 * 0.95  # Slightly below max

    target_returns = np.linspace(min_ret, max_ret, n_points)

    frontier = []
    for target in target_returns:
        try:
            result = optimize_portfolio(
                returns,
                objective='target_return',
                target_return=target,
                risk_free_rate=risk_free_rate,
                allow_short=allow_short
            )
            frontier.append({
                'return': result['expected_annual_return'],
                'volatility': result['expected_annual_volatility'],
                'sharpe': result['sharpe_ratio'],
                'weights': result['weights']
            })
        except Exception:
            continue

    return pd.DataFrame(frontier)


def backtest_portfolio(
    prices: pd.DataFrame,
    weights: Dict[str, float],
    initial_value: float = 100.0
) -> pd.DataFrame:
    """
    Backtest a portfolio with fixed weights (buy-and-hold).

    Args:
        prices: Price DataFrame
        weights: Dictionary of asset weights
        initial_value: Initial portfolio value

    Returns:
        DataFrame with portfolio values and returns
    """
    # Align weights with available assets
    available_assets = [a for a in weights.keys() if a in prices.columns]
    weight_array = np.array([weights[a] for a in available_assets])
    weight_array = weight_array / weight_array.sum()  # Re-normalize

    prices_subset = prices[available_assets]

    # Calculate returns
    returns = prices_subset.pct_change().dropna()

    # Portfolio returns
    portfolio_returns = (returns * weight_array).sum(axis=1)

    # Portfolio value
    portfolio_value = initial_value * (1 + portfolio_returns).cumprod()
    portfolio_value = pd.concat([
        pd.Series([initial_value], index=[prices_subset.index[0]]),
        portfolio_value
    ])

    # Calculate statistics
    result = pd.DataFrame({
        'portfolio_value': portfolio_value,
        'daily_return': pd.concat([pd.Series([0.0], index=[prices_subset.index[0]]),
                                   portfolio_returns])
    })

    return result


def calculate_backtest_metrics(backtest_result: pd.DataFrame) -> Dict:
    """
    Calculate performance metrics from backtest results.

    Args:
        backtest_result: DataFrame from backtest_portfolio

    Returns:
        Dictionary of performance metrics
    """
    values = backtest_result['portfolio_value']
    returns = backtest_result['daily_return'].dropna()

    total_return = (values.iloc[-1] / values.iloc[0]) - 1
    n_years = len(returns) / 252
    annualized_return = (1 + total_return) ** (1 / n_years) - 1

    annualized_volatility = returns.std() * np.sqrt(252)

    # Maximum drawdown
    rolling_max = values.cummax()
    drawdown = (values - rolling_max) / rolling_max
    max_drawdown = drawdown.min()

    # Sharpe ratio (assuming 2% risk-free rate)
    sharpe = (annualized_return - 0.02) / annualized_volatility if annualized_volatility > 0 else 0

    return {
        'total_return': total_return,
        'annualized_return': annualized_return,
        'annualized_volatility': annualized_volatility,
        'sharpe_ratio': sharpe,
        'max_drawdown': max_drawdown,
        'start_date': str(values.index[0].date()),
        'end_date': str(values.index[-1].date()),
        'n_days': len(values)
    }


if __name__ == "__main__":
    # Test with sample data
    from data_loader import load_and_clean_data

    tickers = [
        'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
        'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
        'WDC', 'THD', 'LEMB', 'VWOB', 'EMLC', 'THB=X'
    ]

    prices, returns = load_and_clean_data(tickers, years_history=5)

    print("\nOptimizing portfolio (Max Sharpe)...")
    result = optimize_portfolio(returns, objective='sharpe', allow_short=False)

    print("\nOptimal Weights:")
    for asset, weight in result['weights'].items():
        if weight > 0.01:
            print(f"  {asset}: {weight:.2%}")

    print(f"\nExpected Annual Return: {result['expected_annual_return']:.2%}")
    print(f"Expected Annual Volatility: {result['expected_annual_volatility']:.2%}")
    print(f"Sharpe Ratio: {result['sharpe_ratio']:.3f}")

    # Backtest
    print("\nBacktesting portfolio...")
    backtest = backtest_portfolio(prices, result['weights'])
    metrics = calculate_backtest_metrics(backtest)
    print(f"Backtest Return: {metrics['total_return']:.2%}")
    print(f"Max Drawdown: {metrics['max_drawdown']:.2%}")
