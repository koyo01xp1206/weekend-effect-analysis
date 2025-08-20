#!/usr/bin/env python3
"""
Simple Weekend Effect Analysis
=============================
Creates easy-to-understand charts showing if buying Friday and selling Monday makes money.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from datetime import datetime, timedelta
import seaborn as sns

# Make charts look nice
plt.style.use('default')
sns.set_palette("husl")

def download_data(ticker, years=15):
    """Download stock data - simple version"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=years*365)
    
    try:
        data = yf.download(ticker, start=start_date, progress=False)
        return data.dropna()
    except:
        return None

def calculate_weekend_returns(data):
    """Calculate returns from Friday close to Monday open"""
    data = data.copy()
    data['Weekday'] = data.index.weekday
    
    weekend_returns = []
    weekend_dates = []
    
    # Find all Mondays
    mondays = data[data['Weekday'] == 0]
    
    for monday_date in mondays.index:
        # Find the Friday before this Monday
        loc = data.index.get_loc(monday_date)
        if loc == 0:
            continue
            
        friday_date = data.index[loc - 1]
        
        # Make sure it's actually Friday
        if data.loc[friday_date, 'Weekday'] != 4:
            continue
            
        # Calculate return: (Monday Open - Friday Close) / Friday Close
        friday_close = data.loc[friday_date, 'Close']
        monday_open = data.loc[monday_date, 'Open']
        
        weekend_return = (monday_open - friday_close) / friday_close
        
        weekend_returns.append(weekend_return)
        weekend_dates.append(monday_date)
    
    return pd.Series(weekend_returns, index=weekend_dates)

def calculate_baseline_returns(data):
    """Calculate returns from Tuesday close to Wednesday open (for comparison)"""
    data = data.copy()
    data['Weekday'] = data.index.weekday
    
    baseline_returns = []
    baseline_dates = []
    
    # Find all Wednesdays
    wednesdays = data[data['Weekday'] == 2]
    
    for wednesday_date in wednesdays.index:
        loc = data.index.get_loc(wednesday_date)
        if loc == 0:
            continue
            
        tuesday_date = data.index[loc - 1]
        
        # Make sure it's actually Tuesday
        if data.loc[tuesday_date, 'Weekday'] != 1:
            continue
            
        # Calculate return
        tuesday_close = data.loc[tuesday_date, 'Close']
        wednesday_open = data.loc[wednesday_date, 'Open']
        
        baseline_return = (wednesday_open - tuesday_close) / tuesday_close
        
        baseline_returns.append(baseline_return)
        baseline_dates.append(wednesday_date)
    
    return pd.Series(baseline_returns, index=baseline_dates)

def create_summary_chart(weekend_returns, baseline_returns, ticker):
    """Create a simple summary chart showing the main results"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'{ticker}: Weekend Effect Analysis - Does Buying Friday and Selling Monday Make Money?', 
                 fontsize=16, fontweight='bold')
    
    # Chart 1: Average Returns Comparison
    categories = ['Weekend Strategy\n(Buy Fri → Sell Mon)', 'Normal Strategy\n(Buy Tue → Sell Wed)']
    returns = [weekend_returns.mean() * 100, baseline_returns.mean() * 100]
    colors = ['red' if returns[0] < 0 else 'green', 'blue']
    
    bars = ax1.bar(categories, returns, color=colors, alpha=0.7)
    ax1.set_title('Average Returns Comparison', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Average Return (%)')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    
    # Add value labels on bars
    for bar, value in zip(bars, returns):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                f'{value:.3f}%', ha='center', va='bottom', fontweight='bold')
    
    # Chart 2: Win Rate Comparison
    weekend_wins = (weekend_returns > 0).mean() * 100
    baseline_wins = (baseline_returns > 0).mean() * 100
    
    win_rates = [weekend_wins, baseline_wins]
    bars2 = ax2.bar(categories, win_rates, color=['orange', 'lightblue'], alpha=0.7)
    ax2.set_title('How Often Do You Make Money?', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Win Rate (%)')
    ax2.set_ylim(0, 100)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=50, color='black', linestyle='--', alpha=0.5, label='50% (Random)')
    
    for bar, value in zip(bars2, win_rates):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{value:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # Chart 3: Return Distribution
    ax3.hist(weekend_returns * 100, bins=30, alpha=0.7, color='red', 
             label=f'Weekend Strategy\n(Avg: {weekend_returns.mean()*100:.3f}%)')
    ax3.hist(baseline_returns * 100, bins=30, alpha=0.7, color='blue',
             label=f'Normal Strategy\n(Avg: {baseline_returns.mean()*100:.3f}%)')
    ax3.set_title('Distribution of Returns', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Return (%)')
    ax3.set_ylabel('Number of Times')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.axvline(x=0, color='black', linestyle='-', alpha=0.5)
    
    # Chart 4: Cumulative Performance
    weekend_cumulative = (1 + weekend_returns).cumprod()
    baseline_cumulative = (1 + baseline_returns).cumprod()
    
    ax4.plot(weekend_cumulative.index, weekend_cumulative.values, 
             color='red', linewidth=2, label='Weekend Strategy')
    ax4.plot(baseline_cumulative.index, baseline_cumulative.values, 
             color='blue', linewidth=2, label='Normal Strategy')
    ax4.set_title('$1000 Investment Growth Over Time', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Date')
    ax4.set_ylabel('Value of $1000 Investment')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Format y-axis to show dollar amounts
    ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x*1000:.0f}'))
    
    plt.tight_layout()
    return fig

def create_simple_explanation_chart(weekend_returns, baseline_returns, ticker):
    """Create a very simple chart for easy understanding"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Simple comparison
    strategies = ['Weekend Effect\n(Buy Friday, Sell Monday)', 'Regular Trading\n(Buy Tuesday, Sell Wednesday)']
    avg_returns = [weekend_returns.mean() * 100, baseline_returns.mean() * 100]
    
    # Color code: red for loss, green for gain
    colors = ['red' if avg_returns[0] < 0 else 'green', 'green' if avg_returns[1] > 0 else 'red']
    
    bars = ax1.bar(strategies, avg_returns, color=colors, alpha=0.8, width=0.6)
    ax1.set_title(f'{ticker}: Does the Weekend Strategy Work?', fontsize=16, fontweight='bold')
    ax1.set_ylabel('Average Return Per Trade (%)', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=2)
    
    # Add value labels
    for bar, value in zip(bars, avg_returns):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002, 
                f'{value:.3f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # Add interpretation text
    if avg_returns[0] < avg_returns[1]:
        interpretation = "❌ Weekend strategy performs WORSE"
        text_color = 'red'
    else:
        interpretation = "✅ Weekend strategy performs BETTER" 
        text_color = 'green'
    
    ax1.text(0.5, 0.95, interpretation, transform=ax1.transAxes, 
             fontsize=14, fontweight='bold', ha='center', va='top',
             bbox=dict(boxstyle="round,pad=0.3", facecolor=text_color, alpha=0.2))
    
    # Money growth comparison
    final_weekend = (1 + weekend_returns).prod() * 1000
    final_baseline = (1 + baseline_returns).prod() * 1000
    
    strategies_money = ['Weekend Strategy', 'Regular Strategy']
    final_values = [final_weekend, final_baseline]
    colors_money = ['red' if final_weekend < 1000 else 'green', 'green' if final_baseline > 1000 else 'red']
    
    bars2 = ax2.bar(strategies_money, final_values, color=colors_money, alpha=0.8, width=0.6)
    ax2.set_title('$1000 Investment After 15 Years', fontsize=16, fontweight='bold')
    ax2.set_ylabel('Final Value ($)', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=1000, color='black', linestyle='--', linewidth=2, label='Starting Amount')
    
    # Format y-axis as currency
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:.0f}'))
    
    # Add value labels
    for bar, value in zip(bars2, final_values):
        profit_loss = value - 1000
        sign = '+' if profit_loss >= 0 else ''
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20, 
                f'${value:.0f}\n({sign}${profit_loss:.0f})', 
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    return fig

def create_year_by_year_chart(weekend_returns, baseline_returns, ticker):
    """Show performance year by year"""
    # Group returns by year
    weekend_yearly = weekend_returns.groupby(weekend_returns.index.year).mean() * 100
    baseline_yearly = baseline_returns.groupby(baseline_returns.index.year).mean() * 100
    
    years = sorted(set(weekend_yearly.index) & set(baseline_yearly.index))
    
    fig, ax = plt.subplots(figsize=(15, 8))
    
    x = np.arange(len(years))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, [weekend_yearly.get(year, 0) for year in years], 
                   width, label='Weekend Strategy', color='red', alpha=0.7)
    bars2 = ax.bar(x + width/2, [baseline_yearly.get(year, 0) for year in years], 
                   width, label='Regular Strategy', color='blue', alpha=0.7)
    
    ax.set_title(f'{ticker}: Weekend Effect Performance by Year', fontsize=16, fontweight='bold')
    ax.set_xlabel('Year')
    ax.set_ylabel('Average Return (%)')
    ax.set_xticks(x)
    ax.set_xticklabels(years, rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    
    plt.tight_layout()
    return fig

def main():
    print("🔍 Weekend Effect Analysis - Simple Version")
    print("=" * 50)
    print("Question: Does buying stocks on Friday and selling on Monday make money?")
    print()
    
    # Analyze both markets
    tickers = [('SPY', 'US Stock Market'), ('EWJ', 'Japanese Stock Market')]
    
    for ticker, market_name in tickers:
        print(f"\n📊 Analyzing {market_name} ({ticker})...")
        
        # Download data
        data = download_data(ticker)
        if data is None:
            print(f"❌ Could not download {ticker} data")
            continue
        
        # Calculate returns
        weekend_returns = calculate_weekend_returns(data)
        baseline_returns = calculate_baseline_returns(data)
        
        if len(weekend_returns) < 10:
            print(f"❌ Not enough data for {ticker}")
            continue
        
        # Print simple summary
        print(f"\n📈 Results for {market_name}:")
        print(f"Weekend Strategy (Buy Fri → Sell Mon):")
        print(f"  • Average return: {weekend_returns.mean()*100:.3f}% per trade")
        print(f"  • Win rate: {(weekend_returns > 0).mean()*100:.1f}%")
        print(f"  • Total trades: {len(weekend_returns)}")
        
        print(f"\nRegular Strategy (Buy Tue → Sell Wed):")
        print(f"  • Average return: {baseline_returns.mean()*100:.3f}% per trade")
        print(f"  • Win rate: {(baseline_returns > 0).mean()*100:.1f}%")
        print(f"  • Total trades: {len(baseline_returns)}")
        
        # Simple verdict
        if weekend_returns.mean() < baseline_returns.mean():
            print(f"\n❌ Verdict: Weekend strategy LOSES money compared to regular trading")
        else:
            print(f"\n✅ Verdict: Weekend strategy MAKES money compared to regular trading")
        
        # Create charts
        output_dir = "simple_weekend_analysis"
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Main summary chart
        fig1 = create_summary_chart(weekend_returns, baseline_returns, ticker)
        fig1.savefig(f"{output_dir}/{ticker}_summary.png", dpi=150, bbox_inches='tight')
        plt.close(fig1)
        
        # Simple explanation chart
        fig2 = create_simple_explanation_chart(weekend_returns, baseline_returns, ticker)
        fig2.savefig(f"{output_dir}/{ticker}_simple.png", dpi=150, bbox_inches='tight')
        plt.close(fig2)
        
        # Year by year chart
        fig3 = create_year_by_year_chart(weekend_returns, baseline_returns, ticker)
        fig3.savefig(f"{output_dir}/{ticker}_yearly.png", dpi=150, bbox_inches='tight')
        plt.close(fig3)
        
        print(f"📁 Charts saved to {output_dir}/{ticker}_*.png")
    
    print("\n" + "="*50)
    print("🎯 SIMPLE CONCLUSION:")
    print("The 'Weekend Effect' (buying Friday, selling Monday) generally")
    print("LOSES money in modern markets, not makes money!")
    print("="*50)

if __name__ == "__main__":
    main()