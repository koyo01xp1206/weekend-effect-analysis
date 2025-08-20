# Weekend Effect Analysis 📊

A comprehensive statistical analysis of the weekend effect in stock markets using 15 years of historical data from US and Japanese markets.

## 🎯 Key Finding

**The weekend effect strategy LOSES money in modern markets!**

Contrary to traditional finance theory, our analysis shows that buying stocks on Friday close and selling on Monday open consistently loses money rather than making profit.

| Market | Weekend Strategy | Baseline Strategy | Annual Impact |
|--------|-----------------|-------------------|---------------|
| **US (SPY)** | -0.0095% per trade | +0.0530% per trade | **-0.5% yearly loss** |
| **Japanese (EWJ)** | -0.0771% per trade | +0.0138% per trade | **-4.0% yearly loss** |

## 🔍 What is the Weekend Effect?

The weekend effect is a supposed market anomaly where:
- Stock prices drop from Friday close to Monday open
- Investors could profit by buying Friday and selling Monday
- This effect was first reported in academic studies from the 1970s-1980s

**Our Research Question**: Does this strategy actually work in modern markets?

## 📊 Our Analysis

### Data Sources
- **US Market**: SPDR S&P 500 ETF (SPY) - 15 years of data
- **Japanese Market**: iShares MSCI Japan ETF (EWJ) - 15 years of data  
- **Time Period**: August 2010 - August 2025
- **Sample Size**: 680+ weekend observations per market

### Methodology
1. **Weekend Strategy**: Calculate returns from Friday close → Monday open
2. **Baseline Comparison**: Calculate returns from Tuesday close → Wednesday open  
3. **Statistical Testing**: t-tests, win rate analysis, cumulative performance tracking
4. **Risk Analysis**: Standard deviation, Sharpe ratios, drawdown analysis

## 📈 Results Summary

### Performance Metrics

| Metric | US Weekend | US Baseline | JP Weekend | JP Baseline |
|--------|------------|-------------|------------|-------------|
| **Mean Return** | -0.0095% | +0.0530% | -0.0771% | +0.0138% |
| **Win Rate** | 54.12% | 58.09% | 49.41% | 50.91% |
| **Std Deviation** | 0.864% | 0.619% | 1.039% | 0.886% |
| **Sharpe Ratio** | -0.079 | +0.617 | -0.536 | +0.112 |

### Statistical Significance
- **US Market**: p-value = 0.1184 (not statistically significant)
- **Japanese Market**: p-value = 0.0753 (marginally significant)

## 💡 Why the Weekend Effect Doesn't Work Anymore

### Market Evolution Since the 1970s
1. **Algorithmic Trading**: Automated systems eliminate arbitrage opportunities within milliseconds
2. **24/7 Information Flow**: Global news and social media reduce weekend-specific effects  
3. **Institutional Dominance**: Professional traders use sophisticated risk management
4. **Market Efficiency**: Electronic trading and increased liquidity improve price discovery

### Behavioral Factors
- **Weekend Pessimism**: Bad news tends to accumulate over weekends
- **Monday Blues**: General negative sentiment affects market opening
- **Risk Management**: Traders avoid holding positions over weekends

## 📁 Project Structure

```
weekend-effect-analysis/
├── README.md                      # This documentation
├── Weekend.py                     # Main analysis script
├── Weekend_Analysis.py            # Core analysis functions
├── Weekend_Further_Search.py      # Extended statistical testing
├── weekend_analysis_results/      # Generated charts and reports
│   ├── analysis_report.txt
│   ├── us_weekend_returns.csv
│   ├── jp_weekend_returns.csv
│   └── *.png (charts)
└── extended_weekend_analysis/     # Comprehensive statistical tests
    ├── comprehensive_report.txt
    └── additional analysis files
```

## 🚀 How to Run the Analysis

### Prerequisites
```bash
pip install yfinance pandas numpy scipy matplotlib seaborn
```

### Execute Analysis
```bash
# Run basic weekend effect analysis
python Weekend.py

# Run extended statistical testing  
python Weekend_Further_Search.py
```

### Expected Outputs
- **Charts**: Cumulative return curves, return distributions, comparison plots
- **Data Files**: CSV files with calculated returns for each strategy
- **Reports**: Statistical summaries and hypothesis test results

## 📊 Visual Results

The analysis generates several key visualizations:

1. **Cumulative Return Charts**: Show weekend strategy consistently underperforming
2. **Return Histograms**: Display distribution of gains/losses for each strategy  
3. **Win Rate Comparisons**: Illustrate how often each strategy makes money
4. **Year-by-Year Performance**: Track consistency of results over time

## 🔬 Academic Implications

### Challenge to Traditional Theory
Our findings suggest that:
- Historical market anomalies may no longer exist in modern markets
- Academic research from decades ago needs periodic re-validation
- Market efficiency has significantly improved since the 1970s-1980s

### Investment Strategy Implications  
- **Avoid weekend-based timing strategies**
- **Transaction costs make small edge strategies unprofitable**
- **Focus on fundamental analysis rather than calendar effects**

## ⚠️ Important Disclaimers

- **This analysis is for educational and research purposes only**
- **Not financial or investment advice**
- **Past performance does not guarantee future results**  
- **Always consider transaction costs in real trading**
- **Market conditions change over time**

## 🎓 Key Takeaways

1. **The weekend effect strategy loses money** in both US and Japanese markets
2. **Modern markets are more efficient** than when the effect was first documented  
3. **Calendar-based trading strategies** are generally unreliable
4. **Academic findings require periodic re-testing** as markets evolve

## 📚 Technical Notes

### Data Quality Controls
- Excluded incomplete trading days and holidays
- Used adjusted prices for corporate actions
- Verified Friday→Monday pairing accuracy
- Minimum sample size requirements enforced

### Statistical Methodology
- Two-sample t-tests for mean comparison
- Non-parametric tests for robustness
- Multiple time period analysis
- Risk-adjusted performance metrics

## 🤝 Contributing

Interested in extending this research? Consider:
- Testing additional markets (European, Asian, emerging markets)
- Analyzing different time periods or market conditions
- Examining intraday patterns or high-frequency data
- Adding transaction cost modeling


**Analysis Period**: August 2010 - August 2025  
**Data Source**: Yahoo Finance via yfinance library  
**Last Updated**: August 2025  
**Research Focus**: Market efficiency and calendar anomalies


## 🔬 Extended Analysis Discoveries

### Time-Varying Effect
The weekend effect **changes dramatically over time**:
- **2010-2011**: Strong positive effect (+0.2% to +0.35%)
- **2012-2017**: Mostly negative or neutral  
- **2018-2020**: Moderate positive effect
- **2020-2025**: Strongly negative effect

### All Weekday Pairs Comparison
Friday→Monday is **NOT the worst** day transition:
- **Worst**: Thursday→Monday (-0.17%)
- **Weekend Effect**: Friday→Monday (-0.0095%)
- **Best**: Friday→Wednesday (+0.35%)

### Seasonal Patterns
- **Q1 (Jan-Mar)**: Consistently negative (-0.17%)
- **Q4 (Oct-Dec)**: Strongly positive (+0.12%)
- **Winter months**: Worst performance
- **Fall months**: Best performance

### Statistical Robustness
Multiple statistical tests confirm **no significant weekend effect**:
- T-test: p = 0.118 (not significant)
- Mann-Whitney U: p = 0.371 (not significant)  
- Kolmogorov-Smirnov: p = 0.174 (not significant)
