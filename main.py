"""
Main Runner Module
Orchestrates data loading, portfolio optimization, and stress scenario simulation.
Outputs results in JSON format.
"""

import json
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional

from data_loader import load_and_clean_data
from portfolio_optimizer import (
    optimize_portfolio,
    backtest_portfolio,
    calculate_backtest_metrics
)
from scenario_modeler import (
    StressScenario,
    create_trump_tariff_scenario,
    simulate_stress_scenario,
    calculate_portfolio_simulation,
    run_baseline_simulation
)


# Default tickers
DEFAULT_TICKERS = [
    # Thai Export
    'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
    # Thai Domestic
    'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
    # Global
    'WDC', 'THD',
    # Fixed Income
    'LEMB', 'VWOB', 'EMLC',
    # FX
    'THB=X'
]

# Default Thai-related assets for stress scenario
DEFAULT_THAI_ASSETS = [
    'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
    'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
    'THD', 'THB=X'
]


def run_portfolio_analysis(
    tickers: Optional[List[str]] = None,
    years_history: int = 10,
    forward_years: float = 1.0,
    risk_free_rate: float = 0.02,
    n_simulations: int = 1000,
    stress_scenario: Optional[StressScenario] = None,
    output_file: Optional[str] = None
) -> Dict:
    """
    Run complete portfolio analysis with stress testing.

    Args:
        tickers: List of ticker symbols
        years_history: Years of historical data
        forward_years: Years to simulate forward
        risk_free_rate: Annual risk-free rate
        n_simulations: Number of Monte Carlo simulations
        stress_scenario: Custom stress scenario (defaults to Trump tariff scenario)
        output_file: Optional JSON output file path

    Returns:
        Dictionary with complete analysis results
    """
    if tickers is None:
        tickers = DEFAULT_TICKERS

    forward_days = int(forward_years * 252)

    print("=" * 60)
    print("PORTFOLIO OPTIMIZATION WITH STRESS TESTING")
    print("=" * 60)

    # Step 1: Load and clean data
    print("\n[1/5] Loading and cleaning historical data...")
    prices, returns = load_and_clean_data(tickers, years_history=years_history)
    available_assets = list(returns.columns)

    # Step 2: Optimize portfolio
    print("\n[2/5] Optimizing portfolio (Maximum Sharpe Ratio)...")
    opt_result = optimize_portfolio(
        returns,
        objective='sharpe',
        risk_free_rate=risk_free_rate,
        allow_short=False
    )

    print("\nOptimal Portfolio Weights:")
    for asset, weight in sorted(opt_result['weights'].items(), key=lambda x: -x[1]):
        if weight > 0.001:
            print(f"  {asset}: {weight:.2%}")

    print(f"\nExpected Annual Return: {opt_result['expected_annual_return']:.2%}")
    print(f"Expected Annual Volatility: {opt_result['expected_annual_volatility']:.2%}")
    print(f"Sharpe Ratio: {opt_result['sharpe_ratio']:.3f}")

    # Step 3: Backtest on historical data
    print("\n[3/5] Running historical backtest...")
    backtest_result = backtest_portfolio(prices, opt_result['weights'])
    backtest_metrics = calculate_backtest_metrics(backtest_result)

    print(f"\nHistorical Backtest Results:")
    print(f"  Period: {backtest_metrics['start_date']} to {backtest_metrics['end_date']}")
    print(f"  Total Return: {backtest_metrics['total_return']:.2%}")
    print(f"  Annualized Return: {backtest_metrics['annualized_return']:.2%}")
    print(f"  Annualized Volatility: {backtest_metrics['annualized_volatility']:.2%}")
    print(f"  Max Drawdown: {backtest_metrics['max_drawdown']:.2%}")
    print(f"  Sharpe Ratio: {backtest_metrics['sharpe_ratio']:.3f}")

    # Step 4: Run stress scenario simulation
    print("\n[4/5] Running stress scenario simulation...")

    if stress_scenario is None:
        # Filter Thai assets to only those available in the data
        thai_assets_available = [a for a in DEFAULT_THAI_ASSETS if a in available_assets]
        stress_scenario = create_trump_tariff_scenario(
            thai_assets=thai_assets_available
        )

    print(f"\nStress Scenario: {stress_scenario.name}")
    print(f"  Affected Assets: {len(stress_scenario.affected_assets)} assets")
    print(f"  Price Drop: {stress_scenario.price_drop_mean:.1%} +/- {stress_scenario.price_drop_std:.1%}")
    print(f"  Volatility Increase: {stress_scenario.volatility_increase:.1%}")
    print(f"  Duration: {stress_scenario.duration_days} trading days")

    stress_sim_result = simulate_stress_scenario(
        prices, returns, stress_scenario,
        forward_days=forward_days,
        n_simulations=n_simulations
    )

    stress_portfolio_result = calculate_portfolio_simulation(
        stress_sim_result,
        opt_result['weights']
    )

    print(f"\nStress Scenario Results ({forward_years}-year forward):")
    print(f"  Expected Return: {stress_portfolio_result['final_return_mean']:.2%}")
    print(f"  Return Std Dev: {stress_portfolio_result['final_return_std']:.2%}")
    print(f"  5th Percentile Return: {stress_portfolio_result['final_return_5th_pct']:.2%}")
    print(f"  Median Return: {stress_portfolio_result['final_return_median']:.2%}")
    print(f"  95th Percentile Return: {stress_portfolio_result['final_return_95th_pct']:.2%}")
    print(f"  Probability of Loss: {stress_portfolio_result['probability_of_loss']:.2%}")
    print(f"  VaR (95%): {stress_portfolio_result['var_95']:.2%}")
    print(f"  CVaR (95%): {stress_portfolio_result['cvar_95']:.2%}")

    # Step 5: Run baseline simulation for comparison
    print("\n[5/5] Running baseline simulation (no stress)...")
    baseline_sim_result = run_baseline_simulation(
        prices, returns,
        forward_days=forward_days,
        n_simulations=n_simulations
    )

    baseline_portfolio_result = calculate_portfolio_simulation(
        baseline_sim_result,
        opt_result['weights']
    )

    print(f"\nBaseline Scenario Results ({forward_years}-year forward):")
    print(f"  Expected Return: {baseline_portfolio_result['final_return_mean']:.2%}")
    print(f"  Probability of Loss: {baseline_portfolio_result['probability_of_loss']:.2%}")
    print(f"  VaR (95%): {baseline_portfolio_result['var_95']:.2%}")

    # Compile results
    results = {
        'metadata': {
            'run_date': datetime.now().isoformat(),
            'tickers_requested': tickers,
            'tickers_available': available_assets,
            'years_history': years_history,
            'forward_years': forward_years,
            'n_simulations': n_simulations,
            'risk_free_rate': risk_free_rate
        },
        'optimal_weights': opt_result['weights'],
        'optimization_stats': {
            'expected_annual_return': opt_result['expected_annual_return'],
            'expected_annual_volatility': opt_result['expected_annual_volatility'],
            'sharpe_ratio': opt_result['sharpe_ratio']
        },
        'historical_backtest': {
            'metrics': backtest_metrics,
            'daily_returns': backtest_result['daily_return'].tolist(),
            'portfolio_values': backtest_result['portfolio_value'].tolist(),
            'dates': [str(d.date()) for d in backtest_result.index]
        },
        'stress_scenario': {
            'name': stress_scenario.name,
            'affected_assets': stress_scenario.affected_assets,
            'price_drop_mean': stress_scenario.price_drop_mean,
            'price_drop_std': stress_scenario.price_drop_std,
            'volatility_increase': stress_scenario.volatility_increase,
            'duration_days': stress_scenario.duration_days,
            'start_date': stress_scenario.start_date,
            'results': stress_portfolio_result
        },
        'baseline_scenario': {
            'name': 'Baseline (No Stress)',
            'results': baseline_portfolio_result
        }
    }

    # Save to file if specified
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n[Output] Results saved to: {output_file}")

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)

    return results


def run_custom_scenario(
    tickers: Optional[List[str]] = None,
    years_history: int = 10,
    forward_years: float = 1.0,
    scenario_name: str = "Custom Stress Scenario",
    affected_assets: Optional[List[str]] = None,
    price_drop_mean: float = -0.10,
    price_drop_std: float = 0.02,
    volatility_increase: float = 0.10,
    start_date: Optional[str] = None,
    duration_days: int = 63,
    n_simulations: int = 1000,
    output_file: Optional[str] = None
) -> Dict:
    """
    Run portfolio analysis with a custom stress scenario.

    Args:
        tickers: List of ticker symbols
        years_history: Years of historical data
        forward_years: Years to simulate forward
        scenario_name: Name for the stress scenario
        affected_assets: List of assets affected by the stress
        price_drop_mean: Expected immediate price drop
        price_drop_std: Standard deviation of price drop
        volatility_increase: Volatility increase multiplier
        start_date: Scenario start date
        duration_days: Duration of stress period
        n_simulations: Number of Monte Carlo simulations
        output_file: Optional JSON output file path

    Returns:
        Dictionary with analysis results
    """
    if start_date is None:
        start_date = datetime.now().strftime('%Y-%m-%d')

    if affected_assets is None:
        affected_assets = DEFAULT_THAI_ASSETS

    scenario = StressScenario(
        name=scenario_name,
        affected_assets=affected_assets,
        price_drop_mean=price_drop_mean,
        price_drop_std=price_drop_std,
        volatility_increase=volatility_increase,
        start_date=start_date,
        duration_days=duration_days
    )

    return run_portfolio_analysis(
        tickers=tickers,
        years_history=years_history,
        forward_years=forward_years,
        n_simulations=n_simulations,
        stress_scenario=scenario,
        output_file=output_file
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description='Portfolio Optimization with Stress Testing'
    )
    parser.add_argument(
        '--years-history', type=int, default=10,
        help='Years of historical data (default: 10)'
    )
    parser.add_argument(
        '--forward-years', type=float, default=1.0,
        help='Years to simulate forward (default: 1.0)'
    )
    parser.add_argument(
        '--n-simulations', type=int, default=1000,
        help='Number of Monte Carlo simulations (default: 1000)'
    )
    parser.add_argument(
        '--output', type=str, default='portfolio_results.json',
        help='Output JSON file (default: portfolio_results.json)'
    )
    parser.add_argument(
        '--price-drop', type=float, default=-0.10,
        help='Stress scenario price drop (default: -0.10)'
    )
    parser.add_argument(
        '--price-drop-std', type=float, default=0.02,
        help='Stress scenario price drop std (default: 0.02)'
    )
    parser.add_argument(
        '--vol-increase', type=float, default=0.10,
        help='Stress scenario volatility increase (default: 0.10)'
    )
    parser.add_argument(
        '--stress-duration', type=int, default=63,
        help='Stress period duration in days (default: 63)'
    )

    args = parser.parse_args()

    # Create custom scenario with command line parameters
    results = run_custom_scenario(
        years_history=args.years_history,
        forward_years=args.forward_years,
        price_drop_mean=args.price_drop,
        price_drop_std=args.price_drop_std,
        volatility_increase=args.vol_increase,
        duration_days=args.stress_duration,
        n_simulations=args.n_simulations,
        output_file=args.output
    )
