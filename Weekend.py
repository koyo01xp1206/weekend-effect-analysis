#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Weekend Effect Analysis - Fixed Version
======================================
This version handles yfinance column naming issues and connection problems.
"""

import sys
import os
import time
import warnings
from datetime import datetime, timedelta
from typing import Tuple, Dict, Optional, List
import traceback

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import scipy.stats as stats
import yfinance as yf

# If running headless, switch backend to Agg
matplotlib.use("Agg")

# -------- Config --------
US_TICKERS = ["SPY", "VOO", "IVV"]
JP_TICKERS = ["^N225", "1321.T", "EWJ"]
YEARS_BACK = 15
MIN_SAMPLES = 50
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)

def normalize_columns(df):
    """Fix column naming issues from yfinance."""
    if df.empty:
        return None
        
    # Handle MultiIndex columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
    
    # Create column mapping (case insensitive)
    column_map = {}
    for col in df.columns:
        col_str = str(col).lower().strip()
        if 'open' in col_str:
            column_map['Open'] = col
        elif 'close' in col_str:
            column_map['Close'] = col
        elif 'high' in col_str:
            column_map['High'] = col
        elif 'low' in col_str:
            column_map['Low'] = col
        elif 'volume' in col_str:
            column_map['Volume'] = col
    
    # Must have Open and Close
    if 'Open' not in column_map or 'Close' not in column_map:
        return None
    
    # Create clean DataFrame
    result = pd.DataFrame(index=df.index)
    result['Open'] = pd.to_numeric(df[column_map['Open']], errors='coerce')
    result['Close'] = pd.to_numeric(df[column_map['Close']], errors='coerce')
    
    if 'High' in column_map:
        result['High'] = pd.to_numeric(df[column_map['High']], errors='coerce')
    if 'Low' in column_map:
        result['Low'] = pd.to_numeric(df[column_map['Low']], errors='coerce')
    if 'Volume' in column_map:
        result['Volume'] = pd.to_numeric(df[column_map['Volume']], errors='coerce')
    
    # Clean data
    result = result.dropna(subset=['Open', 'Close'])
    return result if len(result) > 0 else None

def download_ticker_data(ticker, start_date):
    """Download and clean data for a single ticker."""
    print(f"  Downloading {ticker}...")
    
    strategies = [
        # Strategy 1: Date range with auto_adjust=True
        lambda: yf.download(ticker, start=start_date.strftime("%Y-%m-%d"), 
                           auto_adjust=True, progress=False, timeout=20),
        # Strategy 2: Date range with auto_adjust=False  
        lambda: yf.download(ticker, start=start_date.strftime("%Y-%m-%d"), 
                           auto_adjust=False, progress=False, timeout=20),
        # Strategy 3: Period with auto_adjust=True
        lambda: yf.download(ticker, period="max", auto_adjust=True, 
                           progress=False, timeout=20),
        # Strategy 4: Period with auto_adjust=False
        lambda: yf.download(ticker, period="max", auto_adjust=False, 
                           progress=False, timeout=20),
    ]
    
    for i, strategy in enumerate(strategies, 1):
        try:
            print(f"    Strategy {i}...", end=" ")
            raw_data = strategy()
            
            if raw_data.empty:
                print("No data")
                continue
                
            print(f"Got {len(raw_data)} rows, columns: {list(raw_data.columns)}")
            
            # Normalize columns
            clean_data = normalize_columns(raw_data)
            if clean_data is None:
                print(f"    Column normalization failed")
                continue
                
            # Filter date range if we used period="max"
            if i >= 3:  # period strategies
                clean_data = clean_data[clean_data.index >= pd.Timestamp(start_date)]
            
            if len(clean_data) >= 100:
                print(f"    ✓ Success: {len(clean_data)} usable rows")
                return clean_data
            else:
                print(f"    Insufficient data: {len(clean_data)} rows")
                
        except Exception as e:
            print(f"Failed: {str(e)[:100]}")
            continue
    
    print(f"  ✗ All strategies failed for {ticker}")
    return None

def pick_best_ticker(tickers, start_date):
    """Download data for multiple tickers and pick the best one."""
    print(f"\nTrying tickers: {tickers}")
    
    best_ticker, best_data, best_count = None, None, 0
    
    for ticker in tickers:
        data = download_ticker_data(ticker, start_date)
        if data is not None and len(data) > best_count:
            best_ticker, best_data, best_count = ticker, data, len(data)
    
    if best_ticker is None:
        raise RuntimeError(f"Could not download data for any of: {tickers}")
    
    print(f"✓ Selected {best_ticker} with {best_count} trading days")
    return best_ticker, best_data

def compute_pair_returns(df, from_weekday, to_weekday, label):
    """Compute returns from one weekday close to next weekday open."""
    df = df.copy()
    df['Weekday'] = df.index.weekday
    
    records = []
    target_days = df[df['Weekday'] == to_weekday].index
    
    for date in target_days:
        loc = df.index.get_loc(date)
        if loc == 0:
            continue
            
        prev_date = df.index[loc - 1]
        prev_weekday = df.loc[prev_date, 'Weekday']
        
        if prev_weekday != from_weekday:
            continue
            
        prev_close = df.loc[prev_date, 'Close']
        curr_open = df.loc[date, 'Open']
        ret = (curr_open - prev_close) / prev_close
        
        records.append({
            'date_from': prev_date,
            'date_to': date, 
            'ret': ret
        })
    
    if not records:
        return pd.DataFrame(columns=['date_from', 'ret', 'label'])
    
    result = pd.DataFrame(records)
    result.index = result['date_to']
    result['label'] = label
    return result[['date_from', 'ret', 'label']]

def compute_stats(returns):
    """Calculate statistics for a return series."""
    returns = returns.dropna()
    n = len(returns)
    
    if n == 0:
        return {
            'n': 0, 'mean': np.nan, 'std': np.nan, 'median': np.nan,
            'win_rate': np.nan, 't_stat': np.nan, 'p_value': np.nan, 'sharpe_like': np.nan
        }
    
    mean_ret = returns.mean()
    std_ret = returns.std(ddof=1)
    median_ret = returns.median()
    win_rate = (returns > 0).mean()
    
    # t-test against zero
    t_stat, p_val = np.nan, np.nan
    if n >= 2 and std_ret > 0:
        t_stat, p_val = stats.ttest_1samp(returns, 0.0)
    
    # Sharpe-like ratio (annualized)
    sharpe = np.nan
    if std_ret > 1e-12:
        sharpe = (mean_ret / std_ret) * np.sqrt(52)
    
    return {
        'n': n, 'mean': mean_ret, 'std': std_ret, 'median': median_ret,
        'win_rate': win_rate, 't_stat': t_stat, 'p_value': p_val, 'sharpe_like': sharpe
    }

def cumulative_returns(returns):
    """Calculate cumulative return curve."""
    if returns.empty:
        return pd.Series(dtype=float)
    return (1.0 + returns.fillna(0)).cumprod()

def analyze_market(name, data):
    """Analyze weekend effect for a market."""
    print(f"\nAnalyzing {name}...")
    print(f"  Data: {data.index[0].date()} to {data.index[-1].date()} ({len(data)} days)")
    
    # Weekend effect: Friday close to Monday open
    weekend = compute_pair_returns(data, from_weekday=4, to_weekday=0, 
                                 label=f"{name} Weekend")
    
    # Baseline: Tuesday close to Wednesday open  
    baseline = compute_pair_returns(data, from_weekday=1, to_weekday=2,
                                  label=f"{name} Baseline")
    
    print(f"  Weekend observations: {len(weekend)}")
    print(f"  Baseline observations: {len(baseline)}")
    
    weekend_stats = compute_stats(weekend['ret'] if not weekend.empty else pd.Series())
    baseline_stats = compute_stats(baseline['ret'] if not baseline.empty else pd.Series())
    
    # Compare weekend vs baseline
    w_rets = weekend['ret'].dropna() if not weekend.empty else pd.Series()
    b_rets = baseline['ret'].dropna() if not baseline.empty else pd.Series()
    
    comparison = {'t_stat': np.nan, 'p_value': np.nan}
    if len(w_rets) >= 2 and len(b_rets) >= 2:
        t_stat, p_val = stats.ttest_ind(w_rets, b_rets, equal_var=False)
        comparison = {'t_stat': t_stat, 'p_value': p_val}
    
    return {
        'weekend': weekend,
        'baseline': baseline,
        'weekend_stats': weekend_stats,
        'baseline_stats': baseline_stats,
        'weekend_curve': cumulative_returns(w_rets),
        'baseline_curve': cumulative_returns(b_rets),
        'comparison': comparison
    }

def create_plots(us_results, jp_results, us_ticker, jp_ticker, output_dir):
    """Create all visualization plots."""
    print("\nCreating plots...")
    
    # Histograms
    for results, ticker, market in [(us_results, us_ticker, 'US'), (jp_results, jp_ticker, 'JP')]:
        if not results['weekend'].empty:
            plt.figure(figsize=(8, 5))
            plt.hist(results['weekend']['ret'], bins=30, alpha=0.7, edgecolor='black')
            plt.title(f'{market} {ticker} Weekend Effect (Fri→Mon Returns)')
            plt.xlabel('Return')
            plt.ylabel('Frequency')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f"{output_dir}/{market.lower()}_weekend_hist.png", dpi=150)
            plt.close()
    
    # Equity curves
    for results, ticker, market in [(us_results, us_ticker, 'US'), (jp_results, jp_ticker, 'JP')]:
        plt.figure(figsize=(10, 6))
        if not results['weekend_curve'].empty:
            plt.plot(results['weekend_curve'].index, results['weekend_curve'].values, 
                    label='Weekend (Fri→Mon)', linewidth=2)
        if not results['baseline_curve'].empty:
            plt.plot(results['baseline_curve'].index, results['baseline_curve'].values,
                    label='Baseline (Tue→Wed)', linewidth=2)
        plt.title(f'{market} {ticker} Cumulative Returns Comparison')
        plt.xlabel('Date')
        plt.ylabel('Cumulative Return')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{output_dir}/{market.lower()}_equity_curves.png", dpi=150)
        plt.close()
    
    # Summary comparison
    labels = []
    means = []
    
    for results, ticker, market in [(us_results, us_ticker, 'US'), (jp_results, jp_ticker, 'JP')]:
        weekend_mean = results['weekend_stats']['mean']
        baseline_mean = results['baseline_stats']['mean']
        
        if not np.isnan(weekend_mean):
            labels.append(f'{market} Weekend')
            means.append(weekend_mean)
        if not np.isnan(baseline_mean):
            labels.append(f'{market} Baseline')  
            means.append(baseline_mean)
    
    if labels:
        plt.figure(figsize=(8, 6))
        colors = ['lightblue', 'lightcoral', 'lightgreen', 'orange']
        bars = plt.bar(labels, means, color=colors[:len(labels)])
        plt.title('Mean Overnight Returns Comparison')
        plt.ylabel('Mean Return')
        plt.xticks(rotation=15)
        plt.grid(True, alpha=0.3)
        
        # Add value labels
        for bar, mean in zip(bars, means):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.00005,
                    f'{mean:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/summary_comparison.png", dpi=150)
        plt.close()

def format_stats(name, stats):
    """Format statistics for display."""
    return f"""
{name}:
  Observations: {stats['n']}
  Mean Return: {stats['mean']:.6f} ({stats['mean']*100:.4f}%)
  Std Dev: {stats['std']:.6f}
  Win Rate: {stats['win_rate']*100:.2f}%
  t-statistic: {stats['t_stat']:.3f}
  p-value: {stats['p_value']:.4f}
  Sharpe-like: {stats['sharpe_like']:.3f}
"""

def main():
    print("=" * 60)
    print("WEEKEND EFFECT ANALYSIS")
    print("=" * 60)
    print("Analyzing Friday close → Monday open returns")
    print("vs Tuesday close → Wednesday open baseline\n")
    
    # Test connection
    print("Testing yfinance connection...")
    try:
        test_data = yf.download("AAPL", period="5d", progress=False, timeout=10)
        if test_data.empty:
            raise Exception("No data returned")
        print("✓ Connection successful\n")
    except Exception as e:
        print(f"✗ Connection failed: {e}")
        return
    
    # Set date range
    start_date = datetime.now() - timedelta(days=YEARS_BACK * 365)
    print(f"Analysis period: {start_date.date()} to {datetime.now().date()}")
    
    try:
        # Download data
        print("\n" + "="*40)
        print("DOWNLOADING US MARKET DATA")
        print("="*40)
        us_ticker, us_data = pick_best_ticker(US_TICKERS, start_date)
        
        print("\n" + "="*40) 
        print("DOWNLOADING JAPANESE MARKET DATA")
        print("="*40)
        jp_ticker, jp_data = pick_best_ticker(JP_TICKERS, start_date)
        
        # Analyze
        print("\n" + "="*40)
        print("RUNNING ANALYSIS") 
        print("="*40)
        us_results = analyze_market(f"US {us_ticker}", us_data)
        jp_results = analyze_market(f"JP {jp_ticker}", jp_data)
        
        # Create output directory
        output_dir = "weekend_analysis_results"
        os.makedirs(output_dir, exist_ok=True)
        
        # Save data
        for results, market in [(us_results, 'us'), (jp_results, 'jp')]:
            if not results['weekend'].empty:
                results['weekend'].to_csv(f"{output_dir}/{market}_weekend_returns.csv")
            if not results['baseline'].empty:
                results['baseline'].to_csv(f"{output_dir}/{market}_baseline_returns.csv")
        
        # Create plots
        create_plots(us_results, jp_results, us_ticker, jp_ticker, output_dir)
        
        # Print results
        print("\n" + "="*60)
        print("RESULTS SUMMARY")
        print("="*60)
        
        print(format_stats(f"US {us_ticker} Weekend Effect", us_results['weekend_stats']))
        print(format_stats(f"US {us_ticker} Baseline", us_results['baseline_stats']))
        print(format_stats(f"JP {jp_ticker} Weekend Effect", jp_results['weekend_stats']))
        print(format_stats(f"JP {jp_ticker} Baseline", jp_results['baseline_stats']))
        
        print("\nSTATISTICAL COMPARISONS:")
        print(f"US Weekend vs Baseline: t={us_results['comparison']['t_stat']:.3f}, p={us_results['comparison']['p_value']:.4f}")
        print(f"JP Weekend vs Baseline: t={jp_results['comparison']['t_stat']:.3f}, p={jp_results['comparison']['p_value']:.4f}")
        
        # Create report
        report_lines = [
            "Weekend Effect Analysis Report",
            "=" * 35,
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Period: {start_date.date()} to {datetime.now().date()}",
            "",
            f"US Market: {us_ticker} ({len(us_data)} trading days)",
            f"JP Market: {jp_ticker} ({len(jp_data)} trading days)",
            "",
            "FINDINGS:",
            format_stats(f"US {us_ticker} Weekend Effect", us_results['weekend_stats']),
            format_stats(f"US {us_ticker} Baseline", us_results['baseline_stats']),  
            format_stats(f"JP {jp_ticker} Weekend Effect", jp_results['weekend_stats']),
            format_stats(f"JP {jp_ticker} Baseline", jp_results['baseline_stats']),
            "",
            "STATISTICAL TESTS:",
            f"US Weekend vs Baseline: t={us_results['comparison']['t_stat']:.3f}, p={us_results['comparison']['p_value']:.4f}",
            f"JP Weekend vs Baseline: t={jp_results['comparison']['t_stat']:.3f}, p={jp_results['comparison']['p_value']:.4f}",
            "",
            "NOTES:",
            "- Weekend effect measures Friday close to Monday open returns",
            "- Baseline measures Tuesday close to Wednesday open returns", 
            "- Only includes weeks where Friday was followed by Monday (no holidays)",
            "- This is for educational research only, not investment advice"
        ]
        
        with open(f"{output_dir}/analysis_report.txt", "w") as f:
            f.write("\n".join(report_lines))
        
        print(f"\n✓ Analysis complete! Results saved to '{output_dir}' folder")
        print(f"Files created:")
        for file in sorted(os.listdir(output_dir)):
            print(f"  - {file}")
            
    except Exception as e:
        print(f"\n✗ Error: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    main()