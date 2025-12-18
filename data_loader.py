"""
Data Loader Module
Downloads historical data from Yahoo Finance and performs data cleaning.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Tuple, Optional


def download_data(
    tickers: List[str],
    start_date: str,
    end_date: str
) -> pd.DataFrame:
    """
    Download adjusted close prices from Yahoo Finance.

    Args:
        tickers: List of ticker symbols
        start_date: Start date in 'YYYY-MM-DD' format
        end_date: End date in 'YYYY-MM-DD' format

    Returns:
        DataFrame with adjusted close prices
    """
    data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True)

    # Handle multi-level columns from yfinance
    if isinstance(data.columns, pd.MultiIndex):
        prices = data['Close']
    else:
        prices = data

    return prices


def remove_missing_values(
    df: pd.DataFrame,
    max_na_pct: float = 0.1
) -> pd.DataFrame:
    """
    Remove columns with too many NAs and forward-fill remaining NAs.

    Args:
        df: Price DataFrame
        max_na_pct: Maximum percentage of NAs allowed per column

    Returns:
        Cleaned DataFrame
    """
    # Calculate NA percentage per column
    na_pct = df.isna().sum() / len(df)

    # Keep columns with acceptable NA percentage
    valid_cols = na_pct[na_pct <= max_na_pct].index.tolist()
    df_clean = df[valid_cols].copy()

    # Report dropped columns
    dropped = set(df.columns) - set(valid_cols)
    if dropped:
        print(f"Dropped columns due to excessive NAs: {dropped}")

    # Forward fill then backward fill remaining NAs
    df_clean = df_clean.ffill().bfill()

    # Drop any rows that still have NAs (at the beginning)
    df_clean = df_clean.dropna()

    return df_clean


def remove_outliers(
    returns: pd.DataFrame,
    n_std: float = 5.0
) -> pd.DataFrame:
    """
    Cap outliers at n standard deviations from the mean.

    Args:
        returns: Returns DataFrame
        n_std: Number of standard deviations for outlier threshold

    Returns:
        DataFrame with capped outliers
    """
    mean = returns.mean()
    std = returns.std()

    lower_bound = mean - n_std * std
    upper_bound = mean + n_std * std

    returns_clean = returns.clip(lower=lower_bound, upper=upper_bound, axis=1)

    # Count outliers
    outliers_lower = (returns < lower_bound).sum().sum()
    outliers_upper = (returns > upper_bound).sum().sum()
    if outliers_lower + outliers_upper > 0:
        print(f"Capped {outliers_lower + outliers_upper} outlier values")

    return returns_clean


def calculate_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate daily log returns from prices.

    Args:
        prices: Price DataFrame

    Returns:
        Log returns DataFrame
    """
    returns = np.log(prices / prices.shift(1))
    returns = returns.dropna()
    return returns


def load_and_clean_data(
    tickers: List[str],
    years_history: int = 10,
    end_date: Optional[str] = None,
    max_na_pct: float = 0.1,
    outlier_std: float = 5.0
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Main function to load and clean data.

    Args:
        tickers: List of ticker symbols
        years_history: Number of years of historical data
        end_date: End date for data (defaults to today)
        max_na_pct: Maximum NA percentage allowed per asset
        outlier_std: Number of std devs for outlier capping

    Returns:
        Tuple of (prices DataFrame, returns DataFrame)
    """
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')

    start_date = (datetime.strptime(end_date, '%Y-%m-%d') -
                  timedelta(days=years_history * 365)).strftime('%Y-%m-%d')

    print(f"Downloading data from {start_date} to {end_date}...")
    prices = download_data(tickers, start_date, end_date)

    print("Cleaning missing values...")
    prices_clean = remove_missing_values(prices, max_na_pct)

    print("Calculating returns...")
    returns = calculate_returns(prices_clean)

    print("Removing outliers...")
    returns_clean = remove_outliers(returns, outlier_std)

    # Reconstruct clean prices from returns
    prices_final = prices_clean.loc[returns_clean.index]

    print(f"Final dataset: {len(prices_final)} days, {len(prices_final.columns)} assets")
    print(f"Assets: {list(prices_final.columns)}")

    if len(prices_final.columns) == 0:
        raise ValueError(
            "No valid assets remaining after data cleaning. "
            "This may be due to network issues or all tickers being delisted."
        )

    return prices_final, returns_clean


if __name__ == "__main__":
    # Test the module
    tickers = [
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

    prices, returns = load_and_clean_data(tickers)
    print("\nPrices shape:", prices.shape)
    print("Returns shape:", returns.shape)
