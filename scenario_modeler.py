"""
Scenario Modeler Module
Stress scenario simulation using Geometric Brownian Motion (GBM).
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class StressScenario:
    """Configuration for a stress scenario."""
    name: str
    affected_assets: List[str]
    price_drop_mean: float  # Expected immediate price drop (e.g., -0.10 for 10% drop)
    price_drop_std: float   # Standard deviation of price drop (e.g., 0.02)
    volatility_increase: float  # Multiplicative increase in volatility (e.g., 0.10 for 10% increase)
    start_date: str  # Format: 'YYYY-MM-DD'
    duration_days: int  # Number of trading days the stress period lasts


def simulate_gbm(
    initial_price: float,
    mu: float,
    sigma: float,
    dt: float,
    n_steps: int,
    n_simulations: int = 1000
) -> np.ndarray:
    """
    Simulate asset price paths using Geometric Brownian Motion.

    Args:
        initial_price: Starting price
        mu: Drift (expected return)
        sigma: Volatility
        dt: Time step (e.g., 1/252 for daily)
        n_steps: Number of time steps
        n_simulations: Number of simulation paths

    Returns:
        Array of shape (n_simulations, n_steps + 1) with price paths
    """
    # Generate random shocks
    Z = np.random.standard_normal((n_simulations, n_steps))

    # GBM formula: S(t+dt) = S(t) * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)
    drift = (mu - 0.5 * sigma ** 2) * dt
    diffusion = sigma * np.sqrt(dt) * Z

    log_returns = drift + diffusion

    # Cumulative sum of log returns
    log_prices = np.cumsum(log_returns, axis=1)

    # Convert to prices
    prices = np.zeros((n_simulations, n_steps + 1))
    prices[:, 0] = initial_price
    prices[:, 1:] = initial_price * np.exp(log_prices)

    return prices


def apply_stress_shock(
    initial_prices: pd.Series,
    scenario: StressScenario,
    n_simulations: int = 1000
) -> Dict[str, float]:
    """
    Apply immediate stress shock to affected assets.

    Args:
        initial_prices: Series of initial prices for each asset
        scenario: StressScenario configuration
        n_simulations: Number of simulations

    Returns:
        Dictionary mapping asset to average shocked price
    """
    shocked_prices = {}

    for asset in initial_prices.index:
        if asset in scenario.affected_assets:
            # Apply random shock within the specified range
            shocks = np.random.normal(
                scenario.price_drop_mean,
                scenario.price_drop_std,
                n_simulations
            )
            # Average shock
            avg_shock = 1 + np.mean(shocks)
            shocked_prices[asset] = initial_prices[asset] * avg_shock
        else:
            shocked_prices[asset] = initial_prices[asset]

    return shocked_prices


def simulate_stress_scenario(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    scenario: StressScenario,
    forward_days: int = 252,
    n_simulations: int = 1000
) -> Dict:
    """
    Simulate portfolio evolution under stress scenario.

    Args:
        prices: Historical price DataFrame
        returns: Historical returns DataFrame
        scenario: StressScenario configuration
        forward_days: Number of days to simulate forward
        n_simulations: Number of Monte Carlo simulations

    Returns:
        Dictionary with simulation results
    """
    dt = 1 / 252  # Daily time step

    # Get historical statistics
    hist_mean = returns.mean() * 252  # Annualized
    hist_std = returns.std() * np.sqrt(252)  # Annualized

    # Starting prices (last historical prices)
    start_prices = prices.iloc[-1]

    # Apply initial shock to affected assets
    shocked_prices = apply_stress_shock(start_prices, scenario, n_simulations)

    # Adjust volatility for stressed period
    stressed_std = hist_std.copy()
    for asset in scenario.affected_assets:
        if asset in stressed_std.index:
            stressed_std[asset] *= (1 + scenario.volatility_increase)

    # Simulate each asset
    simulations = {}
    stress_end_day = scenario.duration_days

    for asset in prices.columns:
        initial_price = shocked_prices[asset]
        mu = hist_mean[asset]

        # Two-phase simulation: stressed period + normal period
        if asset in scenario.affected_assets:
            sigma_stressed = stressed_std[asset]
            sigma_normal = hist_std[asset]

            # Phase 1: Stressed period
            if stress_end_day > 0:
                paths_stress = simulate_gbm(
                    initial_price, mu, sigma_stressed, dt,
                    min(stress_end_day, forward_days), n_simulations
                )

                # Phase 2: Normal period (if any remaining days)
                remaining_days = forward_days - stress_end_day
                if remaining_days > 0:
                    paths_normal = simulate_gbm(
                        paths_stress[:, -1].mean(), mu, sigma_normal, dt,
                        remaining_days, n_simulations
                    )
                    # Combine phases
                    full_paths = np.hstack([paths_stress, paths_normal[:, 1:]])
                else:
                    full_paths = paths_stress
            else:
                full_paths = simulate_gbm(
                    initial_price, mu, sigma_normal, dt,
                    forward_days, n_simulations
                )
        else:
            # Non-affected assets: normal simulation
            sigma = hist_std[asset]
            full_paths = simulate_gbm(
                initial_price, mu, sigma, dt,
                forward_days, n_simulations
            )

        simulations[asset] = full_paths

    return {
        'simulations': simulations,
        'scenario': scenario,
        'start_prices': start_prices.to_dict(),
        'shocked_prices': shocked_prices,
        'forward_days': forward_days,
        'n_simulations': n_simulations
    }


def calculate_portfolio_simulation(
    simulation_result: Dict,
    weights: Dict[str, float],
    initial_value: float = 100.0
) -> Dict:
    """
    Calculate portfolio performance from asset simulations.

    Args:
        simulation_result: Result from simulate_stress_scenario
        weights: Portfolio weights
        initial_value: Initial portfolio value

    Returns:
        Dictionary with portfolio simulation results
    """
    simulations = simulation_result['simulations']
    n_simulations = simulation_result['n_simulations']
    forward_days = simulation_result['forward_days']

    # Filter to available assets
    available_assets = [a for a in weights.keys() if a in simulations]
    weight_array = np.array([weights[a] for a in available_assets])
    weight_array = weight_array / weight_array.sum()

    # Calculate initial holdings
    start_prices = simulation_result['start_prices']
    shocked_prices = simulation_result['shocked_prices']

    # Portfolio value at each time step for each simulation
    portfolio_values = np.zeros((n_simulations, forward_days + 1))

    for sim_idx in range(n_simulations):
        for t in range(forward_days + 1):
            portfolio_val = 0
            for i, asset in enumerate(available_assets):
                # Calculate number of shares based on weight and initial value
                shares = (weight_array[i] * initial_value) / shocked_prices[asset]
                # Portfolio value = shares * current price
                portfolio_val += shares * simulations[asset][sim_idx, t]
            portfolio_values[sim_idx, t] = portfolio_val

    # Calculate statistics
    mean_path = portfolio_values.mean(axis=0)
    percentile_5 = np.percentile(portfolio_values, 5, axis=0)
    percentile_25 = np.percentile(portfolio_values, 25, axis=0)
    percentile_75 = np.percentile(portfolio_values, 75, axis=0)
    percentile_95 = np.percentile(portfolio_values, 95, axis=0)

    final_values = portfolio_values[:, -1]
    final_returns = (final_values - initial_value) / initial_value

    return {
        'mean_path': mean_path.tolist(),
        'percentile_5': percentile_5.tolist(),
        'percentile_25': percentile_25.tolist(),
        'percentile_75': percentile_75.tolist(),
        'percentile_95': percentile_95.tolist(),
        'final_return_mean': float(np.mean(final_returns)),
        'final_return_std': float(np.std(final_returns)),
        'final_return_5th_pct': float(np.percentile(final_returns, 5)),
        'final_return_median': float(np.median(final_returns)),
        'final_return_95th_pct': float(np.percentile(final_returns, 95)),
        'probability_of_loss': float((final_returns < 0).mean()),
        'var_95': float(-np.percentile(final_returns, 5)),
        'cvar_95': float(-np.mean(final_returns[final_returns <= np.percentile(final_returns, 5)])),
    }


def create_trump_tariff_scenario(
    thai_assets: Optional[List[str]] = None,
    start_date: Optional[str] = None,
    duration_days: int = 63,  # ~3 months
    price_drop_mean: float = -0.10,
    price_drop_std: float = 0.02,
    volatility_increase: float = 0.10
) -> StressScenario:
    """
    Create a Trump tariff stress scenario for Thai assets.

    Args:
        thai_assets: List of Thai-related asset tickers
        start_date: Scenario start date (defaults to today)
        duration_days: Duration of elevated volatility period
        price_drop_mean: Expected immediate price drop
        price_drop_std: Standard deviation of price drop
        volatility_increase: Volatility increase multiplier

    Returns:
        StressScenario instance
    """
    if thai_assets is None:
        thai_assets = [
            'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
            'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
            'THD', 'THB=X'
        ]

    if start_date is None:
        start_date = datetime.now().strftime('%Y-%m-%d')

    return StressScenario(
        name='Trump Tariff Impact on Thai Assets',
        affected_assets=thai_assets,
        price_drop_mean=price_drop_mean,
        price_drop_std=price_drop_std,
        volatility_increase=volatility_increase,
        start_date=start_date,
        duration_days=duration_days
    )


def run_baseline_simulation(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    forward_days: int = 252,
    n_simulations: int = 1000
) -> Dict:
    """
    Run baseline (no stress) simulation for comparison.

    Args:
        prices: Historical price DataFrame
        returns: Historical returns DataFrame
        forward_days: Number of days to simulate forward
        n_simulations: Number of Monte Carlo simulations

    Returns:
        Dictionary with simulation results
    """
    dt = 1 / 252

    # Get historical statistics
    hist_mean = returns.mean() * 252
    hist_std = returns.std() * np.sqrt(252)

    # Starting prices
    start_prices = prices.iloc[-1]

    simulations = {}

    for asset in prices.columns:
        paths = simulate_gbm(
            start_prices[asset],
            hist_mean[asset],
            hist_std[asset],
            dt,
            forward_days,
            n_simulations
        )
        simulations[asset] = paths

    return {
        'simulations': simulations,
        'scenario': None,
        'start_prices': start_prices.to_dict(),
        'shocked_prices': start_prices.to_dict(),
        'forward_days': forward_days,
        'n_simulations': n_simulations
    }


if __name__ == "__main__":
    # Test the module
    from data_loader import load_and_clean_data
    from portfolio_optimizer import optimize_portfolio

    tickers = [
        'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
        'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
        'WDC', 'THD', 'LEMB', 'VWOB', 'EMLC', 'THB=X'
    ]

    print("Loading data...")
    prices, returns = load_and_clean_data(tickers, years_history=5)

    print("\nOptimizing portfolio...")
    opt_result = optimize_portfolio(returns, objective='sharpe', allow_short=False)
    weights = opt_result['weights']

    print("\nCreating stress scenario...")
    scenario = create_trump_tariff_scenario()
    print(f"Scenario: {scenario.name}")
    print(f"Affected assets: {scenario.affected_assets}")

    print("\nRunning stress simulation...")
    stress_result = simulate_stress_scenario(prices, returns, scenario)

    print("\nCalculating portfolio simulation...")
    portfolio_sim = calculate_portfolio_simulation(stress_result, weights)

    print(f"\nStress Scenario Results (1-year forward):")
    print(f"Expected Return: {portfolio_sim['final_return_mean']:.2%}")
    print(f"Return Std Dev: {portfolio_sim['final_return_std']:.2%}")
    print(f"5th Percentile Return: {portfolio_sim['final_return_5th_pct']:.2%}")
    print(f"Probability of Loss: {portfolio_sim['probability_of_loss']:.2%}")
    print(f"VaR (95%): {portfolio_sim['var_95']:.2%}")
    print(f"CVaR (95%): {portfolio_sim['cvar_95']:.2%}")
