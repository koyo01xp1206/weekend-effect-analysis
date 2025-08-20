#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extended Weekend Effect Analysis Suite
=====================================
Additional hypothesis tests for the weekend effect across multiple dimensions.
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
from scipy.stats import jarque_bera, shapiro, kstest
import seaborn as sns

matplotlib.use("Agg")

# -------- Extended Config --------
US_TICKERS = ["SPY", "QQQ", "IWM", "DIA", "VOO", "VTI"]  # Multiple US indices
INTERNATIONAL_TICKERS = ["EWJ", "EWZ", "EWG", "EWU", "FXI", "INDA"]  # Multiple countries
SECTOR_TICKERS = ["XLF", "XLK", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"]  # Sectors
CRYPTO_TICKERS = ["BTC-USD", "ETH-USD"]  # Crypto (24/7 markets)

YEARS_BACK = 15
MIN_SAMPLES = 30

def normalize_columns(df):
    """Fix column naming issues from yfinance."""
    if df.empty:
        return None
        
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
    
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
    
    if 'Open' not in column_map or 'Close' not in column_map:
        return None
    
    result = pd.DataFrame(index=df.index)
    result['Open'] = pd.to_numeric(df[column_map['Open']], errors='coerce')
    result['Close'] = pd.to_numeric(df[column_map['Close']], errors='coerce')
    
    if 'High' in column_map:
        result['High'] = pd.to_numeric(df[column_map['High']], errors='coerce')
    if 'Low' in column_map:
        result['Low'] = pd.to_numeric(df[column_map['Low']], errors='coerce')
    if 'Volume' in column_map:
        result['Volume'] = pd.to_numeric(df[column_map['Volume']], errors='coerce')
    
    return result.dropna(subset=['Open', 'Close'])

def download_ticker_robust(ticker, start_date, max_attempts=2):
    """Download ticker data with fallback strategies."""
    print(f"  Downloading {ticker}...", end=" ")
    
    strategies = [
        lambda: yf.download(ticker, start=start_date.strftime("%Y-%m-%d"), 
                           auto_adjust=True, progress=False, timeout=15),
        lambda: yf.download(ticker, period="max", auto_adjust=True, 
                           progress=False, timeout=15),
    ]
    
    for i, strategy in enumerate(strategies):
        try:
            raw_data = strategy()
            if raw_data.empty:
                continue
                
            clean_data = normalize_columns(raw_data)
            if clean_data is None:
                continue
                
            if i == 1:  # period="max" strategy
                clean_data = clean_data[clean_data.index >= pd.Timestamp(start_date)]
            
            if len(clean_data) >= MIN_SAMPLES:
                print(f"✓ {len(clean_data)} days")
                return clean_data
                
        except Exception as e:
            continue
    
    print("✗ Failed")
    return None

def compute_all_day_pairs(df):
    """Compute returns for all weekday pairs (not just weekend)."""
    df = df.copy()
    df['Weekday'] = df.index.weekday
    
    weekday_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri']
    results = {}
    
    for from_wd in range(5):  # Mon=0 to Fri=4
        for to_wd in range(5):
            if from_wd == to_wd:
                continue
                
            from_name = weekday_names[from_wd]
            to_name = weekday_names[to_wd]
            label = f"{from_name}→{to_name}"
            
            records = []
            target_days = df[df['Weekday'] == to_wd].index
            
            for date in target_days:
                loc = df.index.get_loc(date)
                if loc == 0:
                    continue
                    
                prev_date = df.index[loc - 1]
                prev_weekday = df.loc[prev_date, 'Weekday']
                
                if prev_weekday != from_wd:
                    continue
                    
                prev_close = df.loc[prev_date, 'Close']
                curr_open = df.loc[date, 'Open']
                ret = (curr_open - prev_close) / prev_close
                
                records.append({
                    'date_from': prev_date,
                    'date_to': date,
                    'ret': ret,
                    'from_wd': from_wd,
                    'to_wd': to_wd
                })
            
            if records:
                results[label] = pd.DataFrame(records)
    
    return results

def compute_seasonal_effects(df):
    """Test for seasonal patterns in weekend effect."""
    df = df.copy()
    df['Weekday'] = df.index.weekday
    df['Month'] = df.index.month
    df['Quarter'] = df.index.quarter
    df['Year'] = df.index.year
    
    # Weekend returns by month
    weekend_records = []
    target_days = df[df['Weekday'] == 0].index  # Mondays
    
    for date in target_days:
        loc = df.index.get_loc(date)
        if loc == 0:
            continue
            
        prev_date = df.index[loc - 1]
        if df.loc[prev_date, 'Weekday'] != 4:  # Must be Friday
            continue
            
        prev_close = df.loc[prev_date, 'Close']
        curr_open = df.loc[date, 'Open']
        ret = (curr_open - prev_close) / prev_close
        
        weekend_records.append({
            'date': date,
            'ret': ret,
            'month': date.month,
            'quarter': date.quarter,
            'year': date.year
        })
    
    weekend_df = pd.DataFrame(weekend_records)
    
    if len(weekend_df) == 0:
        return None
    
    # Group by different periods
    monthly_stats = weekend_df.groupby('month')['ret'].agg(['mean', 'std', 'count'])
    quarterly_stats = weekend_df.groupby('quarter')['ret'].agg(['mean', 'std', 'count'])
    
    return {
        'weekend_data': weekend_df,
        'monthly_stats': monthly_stats,
        'quarterly_stats': quarterly_stats
    }

def test_market_cap_effect(tickers_dict):
    """Test if weekend effect varies by market cap."""
    results = {}
    start_date = datetime.now() - timedelta(days=YEARS_BACK * 365)
    
    for category, tickers in tickers_dict.items():
        print(f"\nTesting {category} category:")
        category_results = []
        
        for ticker in tickers:
            data = download_ticker_robust(ticker, start_date)
            if data is None:
                continue
                
            weekend_returns = []
            target_days = data[data.index.weekday == 0].index
            
            for date in target_days:
                loc = data.index.get_loc(date)
                if loc == 0:
                    continue
                    
                prev_date = data.index[loc - 1]
                if data.loc[prev_date].name.weekday() != 4:
                    continue
                    
                prev_close = data.loc[prev_date, 'Close']
                curr_open = data.loc[date, 'Open']
                ret = (curr_open - prev_close) / prev_close
                weekend_returns.append(ret)
            
            if len(weekend_returns) >= MIN_SAMPLES:
                mean_ret = np.mean(weekend_returns)
                category_results.append({
                    'ticker': ticker,
                    'mean_weekend_return': mean_ret,
                    'count': len(weekend_returns)
                })
        
        if category_results:
            results[category] = pd.DataFrame(category_results)
    
    return results

def rolling_weekend_effect(df, window_years=3):
    """Test if weekend effect strength changes over time."""
    df = df.copy()
    df['Weekday'] = df.index.weekday
    
    # Get all weekend observations
    weekend_data = []
    target_days = df[df['Weekday'] == 0].index
    
    for date in target_days:
        loc = df.index.get_loc(date)
        if loc == 0:
            continue
            
        prev_date = df.index[loc - 1]
        if df.loc[prev_date, 'Weekday'] != 4:
            continue
            
        prev_close = df.loc[prev_date, 'Close']
        curr_open = df.loc[date, 'Open']
        ret = (curr_open - prev_close) / prev_close
        
        weekend_data.append({
            'date': date,
            'ret': ret
        })
    
    weekend_df = pd.DataFrame(weekend_data)
    if len(weekend_df) < 100:
        return None
    
    weekend_df.set_index('date', inplace=True)
    weekend_df.sort_index(inplace=True)
    
    # Rolling statistics
    window_days = window_years * 365
    rolling_mean = weekend_df['ret'].rolling(window=f'{window_days}D').mean()
    rolling_std = weekend_df['ret'].rolling(window=f'{window_days}D').std()
    
    return {
        'weekend_returns': weekend_df,
        'rolling_mean': rolling_mean,
        'rolling_std': rolling_std
    }

def statistical_tests(returns1, returns2, name1, name2):
    """Comprehensive statistical tests between two return series."""
    returns1 = pd.Series(returns1).dropna()
    returns2 = pd.Series(returns2).dropna()
    
    if len(returns1) < 2 or len(returns2) < 2:
        return None
    
    results = {
        'name1': name1,
        'name2': name2,
        'n1': len(returns1),
        'n2': len(returns2),
        'mean1': returns1.mean(),
        'mean2': returns2.mean(),
        'std1': returns1.std(),
        'std2': returns2.std()
    }
    
    # T-test (equal and unequal variances)
    try:
        t_stat_equal, p_val_equal = stats.ttest_ind(returns1, returns2, equal_var=True)
        t_stat_unequal, p_val_unequal = stats.ttest_ind(returns1, returns2, equal_var=False)
        results.update({
            't_stat_equal_var': t_stat_equal,
            'p_val_equal_var': p_val_equal,
            't_stat_unequal_var': t_stat_unequal,
            'p_val_unequal_var': p_val_unequal
        })
    except:
        pass
    
    # Mann-Whitney U test (non-parametric)
    try:
        u_stat, u_p_val = stats.mannwhitneyu(returns1, returns2, alternative='two-sided')
        results.update({
            'mann_whitney_u': u_stat,
            'mann_whitney_p': u_p_val
        })
    except:
        pass
    
    # Kolmogorov-Smirnov test
    try:
        ks_stat, ks_p_val = stats.ks_2samp(returns1, returns2)
        results.update({
            'ks_stat': ks_stat,
            'ks_p_val': ks_p_val
        })
    except:
        pass
    
    # Levene test for equal variances
    try:
        levene_stat, levene_p = stats.levene(returns1, returns2)
        results.update({
            'levene_stat': levene_stat,
            'levene_p_val': levene_p
        })
    except:
        pass
    
    return results

def create_comprehensive_plots(all_results, output_dir):
    """Create comprehensive visualization suite."""
    
    # 1. Heatmap of all day-pair returns
    print("Creating day-pair heatmap...")
    if 'day_pairs' in all_results:
        weekdays = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri']
        heatmap_data = np.full((5, 5), np.nan)
        
        for pair, data in all_results['day_pairs'].items():
            if len(data) > 0:
                from_day, to_day = pair.split('→')
                from_idx = weekdays.index(from_day)
                to_idx = weekdays.index(to_day)
                heatmap_data[from_idx, to_idx] = data['ret'].mean()
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(heatmap_data, 
                    xticklabels=weekdays, 
                    yticklabels=weekdays,
                    annot=True, 
                    fmt='.4f', 
                    cmap='RdYlBu_r',
                    center=0)
        plt.title('Mean Overnight Returns by Day Pair')
        plt.xlabel('To Day')
        plt.ylabel('From Day')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/day_pair_heatmap.png", dpi=150)
        plt.close()
    
    # 2. Rolling weekend effect over time
    if 'rolling_effect' in all_results:
        rolling = all_results['rolling_effect']
        if rolling is not None:
            plt.figure(figsize=(12, 6))
            plt.plot(rolling['rolling_mean'].index, 
                    rolling['rolling_mean'].values * 100,
                    linewidth=2)
            plt.title('Rolling 3-Year Weekend Effect (Friday→Monday Returns)')
            plt.xlabel('Date')
            plt.ylabel('Mean Weekend Return (%)')
            plt.grid(True, alpha=0.3)
            plt.axhline(y=0, color='red', linestyle='--', alpha=0.5)
            plt.tight_layout()
            plt.savefig(f"{output_dir}/rolling_weekend_effect.png", dpi=150)
            plt.close()
    
    # 3. Seasonal patterns
    if 'seasonal' in all_results:
        seasonal = all_results['seasonal']
        if seasonal is not None:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            
            # Monthly pattern
            monthly = seasonal['monthly_stats']
            months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                     'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            ax1.bar(months, monthly['mean'] * 100)
            ax1.set_title('Weekend Effect by Month')
            ax1.set_ylabel('Mean Weekend Return (%)')
            ax1.tick_params(axis='x', rotation=45)
            ax1.grid(True, alpha=0.3)
            ax1.axhline(y=0, color='red', linestyle='--', alpha=0.5)
            
            # Quarterly pattern
            quarters = ['Q1', 'Q2', 'Q3', 'Q4']
            quarterly = seasonal['quarterly_stats']
            ax2.bar(quarters, quarterly['mean'] * 100)
            ax2.set_title('Weekend Effect by Quarter')
            ax2.set_ylabel('Mean Weekend Return (%)')
            ax2.grid(True, alpha=0.3)
            ax2.axhline(y=0, color='red', linestyle='--', alpha=0.5)
            
            plt.tight_layout()
            plt.savefig(f"{output_dir}/seasonal_patterns.png", dpi=150)
            plt.close()

def main():
    print("=" * 70)
    print("EXTENDED WEEKEND EFFECT HYPOTHESIS TESTING")
    print("=" * 70)
    print("Testing multiple markets, timeframes, and statistical approaches\n")
    
    start_date = datetime.now() - timedelta(days=YEARS_BACK * 365)
    output_dir = "extended_weekend_analysis"
    os.makedirs(output_dir, exist_ok=True)
    
    all_results = {}
    
    # Test 1: Get primary data (SPY for main analysis)
    print("1. Downloading primary data (SPY)...")
    spy_data = download_ticker_robust("SPY", start_date)
    if spy_data is None:
        print("Failed to download SPY data")
        return
    
    # Test 2: All weekday pairs analysis
    print("\n2. Testing all weekday pair combinations...")
    day_pairs = compute_all_day_pairs(spy_data)
    all_results['day_pairs'] = day_pairs
    
    # Print summary table
    print("\nWeekday Pair Returns Summary:")
    print("Pair\t\tCount\tMean\t\tStd")
    print("-" * 45)
    for pair, data in day_pairs.items():
        if len(data) > 0:
            mean_ret = data['ret'].mean()
            std_ret = data['ret'].std()
            print(f"{pair}\t\t{len(data)}\t{mean_ret:.6f}\t{std_ret:.6f}")
    
    # Test 3: Seasonal analysis
    print("\n3. Testing seasonal patterns...")
    seasonal_results = compute_seasonal_effects(spy_data)
    all_results['seasonal'] = seasonal_results
    
    # Test 4: Rolling analysis
    print("\n4. Testing time-varying effects...")
    rolling_results = rolling_weekend_effect(spy_data)
    all_results['rolling_effect'] = rolling_results
    
    # Test 5: Market cap categories
    print("\n5. Testing across market cap categories...")
    market_cap_categories = {
        'Large_Cap': ['SPY', 'QQQ', 'DIA'],
        'Small_Cap': ['IWM', 'VB'],
        'International': ['EWJ', 'EWZ', 'EWG']
    }
    
    market_cap_results = test_market_cap_effect(market_cap_categories)
    all_results['market_cap'] = market_cap_results
    
    # Test 6: Statistical significance tests
    print("\n6. Running comprehensive statistical tests...")
    if 'Fri→Mon' in day_pairs and 'Tue→Wed' in day_pairs:
        weekend_rets = day_pairs['Fri→Mon']['ret']
        baseline_rets = day_pairs['Tue→Wed']['ret']
        
        stat_tests = statistical_tests(weekend_rets, baseline_rets, 
                                     "Weekend (Fri→Mon)", "Baseline (Tue→Wed)")
        all_results['statistical_tests'] = stat_tests
        
        print("\nStatistical Test Results:")
        if stat_tests:
            print(f"Sample sizes: {stat_tests['n1']} weekend, {stat_tests['n2']} baseline")
            print(f"Mean returns: {stat_tests['mean1']:.6f} vs {stat_tests['mean2']:.6f}")
            print(f"T-test (unequal var): t={stat_tests.get('t_stat_unequal_var', 'N/A'):.3f}, p={stat_tests.get('p_val_unequal_var', 'N/A'):.4f}")
            print(f"Mann-Whitney U: p={stat_tests.get('mann_whitney_p', 'N/A'):.4f}")
            print(f"Kolmogorov-Smirnov: p={stat_tests.get('ks_p_val', 'N/A'):.4f}")
    
    # Create visualizations
    print("\n7. Creating comprehensive visualizations...")
    create_comprehensive_plots(all_results, output_dir)
    
    # Generate comprehensive report
    print("\n8. Generating detailed report...")
    report_lines = [
        "EXTENDED WEEKEND EFFECT ANALYSIS REPORT",
        "=" * 50,
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Analysis Period: {start_date.date()} to {datetime.now().date()}",
        "",
        "HYPOTHESIS TESTS CONDUCTED:",
        "",
        "1. ALL WEEKDAY PAIRS ANALYSIS",
        "   - Tested returns for all 20 possible weekday combinations",
        "   - Identifies if Friday→Monday is uniquely poor",
        "",
        "2. SEASONAL VARIATION TEST", 
        "   - Monthly and quarterly patterns in weekend effect",
        "   - Tests if effect is stronger in certain periods",
        "",
        "3. TIME-VARYING ANALYSIS",
        "   - Rolling 3-year windows to test stability",
        "   - Identifies if effect is strengthening/weakening",
        "",
        "4. MARKET SEGMENT ANALYSIS",
        "   - Tests across different market cap categories",
        "   - International market comparison",
        "",
        "5. COMPREHENSIVE STATISTICAL TESTS",
        "   - Parametric and non-parametric tests",
        "   - Tests for equal means and distributions",
        "",
        "KEY FINDINGS:",
        ""
    ]
    
    # Add key findings
    if 'day_pairs' in all_results:
        weekend_mean = day_pairs.get('Fri→Mon', pd.DataFrame()).get('ret', pd.Series()).mean() if 'Fri→Mon' in day_pairs else np.nan
        baseline_mean = day_pairs.get('Tue→Wed', pd.DataFrame()).get('ret', pd.Series()).mean() if 'Tue→Wed' in day_pairs else np.nan
        
        if not pd.isna(weekend_mean) and not pd.isna(baseline_mean):
            report_lines.extend([
                f"- Weekend Effect: {weekend_mean:.6f} ({weekend_mean*100:.4f}%)",
                f"- Baseline Effect: {baseline_mean:.6f} ({baseline_mean*100:.4f}%)",
                f"- Difference: {weekend_mean - baseline_mean:.6f} ({(weekend_mean - baseline_mean)*100:.4f}%)",
                ""
            ])
    
    # Add statistical significance
    if 'statistical_tests' in all_results and all_results['statistical_tests']:
        st = all_results['statistical_tests']
        report_lines.extend([
            "STATISTICAL SIGNIFICANCE:",
            f"- T-test p-value: {st.get('p_val_unequal_var', 'N/A'):.6f}",
            f"- Mann-Whitney p-value: {st.get('mann_whitney_p', 'N/A'):.6f}",
            f"- Kolmogorov-Smirnov p-value: {st.get('ks_p_val', 'N/A'):.6f}",
            ""
        ])
    
    report_lines.extend([
        "VISUALIZATIONS CREATED:",
        "- day_pair_heatmap.png: All weekday combinations",
        "- rolling_weekend_effect.png: Time-varying analysis", 
        "- seasonal_patterns.png: Monthly/quarterly patterns",
        "",
        "INTERPRETATION:",
        "- p < 0.05: Statistically significant difference",
        "- p < 0.01: Highly significant difference", 
        "- p < 0.001: Very highly significant difference",
        "",
        "This analysis provides multiple independent tests of the weekend effect hypothesis."
    ])
    
    with open(f"{output_dir}/comprehensive_report.txt", "w") as f:
        f.write("\n".join(report_lines))
    
    print(f"\n✓ Extended analysis complete!")
    print(f"Results saved to: {output_dir}/")
    print("Files created:")
    for file in sorted(os.listdir(output_dir)):
        print(f"  - {file}")

if __name__ == "__main__":
    main()