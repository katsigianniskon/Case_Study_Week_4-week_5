# -*- coding: utf-8 -*-
"""
Created on Sun Oct 19 17:13:20 2025

@author: JP
"""

# ============================================================================
# WEEK 4: TIME-SERIES FORECASTING
# Cell 1: Library Imports and Configuration
# ============================================================================

# Core data manipulation and numerical computing
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Visualization libraries
import matplotlib.pyplot as plt
import seaborn as sns
plt.style.use('seaborn-v0_8-darkgrid')
#%matplotlib inline

# Statistical and time-series libraries
from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

# GARCH models for volatility forecasting (DeFi specific)
from arch import arch_model

# Modern forecasting (if using Prophet)
# from prophet import Prophet  # Uncomment if needed

# Model evaluation metrics
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

# Set display options for better readability
pd.options.display.float_format = '{:.6f}'.format
np.set_printoptions(precision=6, suppress=True)

# Set random seed for reproducibility (important in DeFi research)
np.random.seed(66)

print("✅ All libraries imported successfully!")
print(f"🎯 Focus: Crypto asset price prediction & volatility forecasting")

# ============================================================================
# Cell 2: Load and Prepare Time-Series Data
# ============================================================================
# Load the datasets
final_prices_df = pd.read_csv('final_dataset.csv')
returns_df = pd.read_csv('returns_simple.csv')
log_returns_df = pd.read_csv('returns_log.csv')

print("📁 Dataset Shapes:")
print(f"    Prices: {final_prices_df.shape}")
print(f"    Returns: {returns_df.shape}")
print(f"    Log Returns: {log_returns_df.shape}")
print("\n" + "="*70 + "\n")

start_date = pd.to_datetime('2020-01-01')
date_col = final_prices_df.columns[0] # The name of the column

for df in [final_prices_df, returns_df, log_returns_df]:
    T_df = df.shape[0]
    new_dates = pd.date_range(start=start_date, periods=T_df, freq='D')
    df[date_col] = new_dates
    df.set_index(date_col, inplace=True)
    df.index.name = 'Date'

print("✅ DataFrames successfully re-indexed with correct, corresponding lengths.")
print(returns_df.head(5))

# Display summary
print("📊 TIME-SERIES DATA SUMMARY:")
print(f"    Date Range: {final_prices_df.index.min().date()} to {final_prices_df.index.max().date()}")
print(f"    Total Days: {len(final_prices_df)} days (~{len(final_prices_df)/365:.1f} years)")
print(f"    Number of Assets: {final_prices_df.shape[1]}")
print(f"\n    Available Assets: {list(final_prices_df.columns)}")

print("\n" + "="*70 + "\n")

# Select focus assets for clean visualization

focus_assets = ['BTC-USD', 'ETH-USD', 'BNB-USD', 'XRP-USD', 'ADA-USD']

print(f"🎯 Focus assets for visualization: {focus_assets}")

# Check log returns data quality
print(f"\n🔍 Log Returns Data Check:")
for asset in focus_assets:
    non_zero = (log_returns_df[asset] != 0).sum()
    print(f"    {asset}: {non_zero} non-zero returns out of {len(log_returns_df)}")

print("\n" + "="*70 + "\n")

# Statistical summary
print("📈 LOG RETURNS STATISTICS:")
stats_summary = log_returns_df[focus_assets].describe().T
# Calculates Annualized Volatility (assuming 365.25 trading days/year)
stats_summary['Ann. Vol.'] = log_returns_df[focus_assets].std() * np.sqrt(365.25)
print(stats_summary[['mean', 'std', 'min', 'max', 'Ann. Vol.']].round(6))

print("\n" + "="*70 + "\n")

fig, axes = plt.subplots(2, len(focus_assets), figsize=(18, 9))

import matplotlib.dates as mdates 

for idx, asset in enumerate(focus_assets):
    
    # TOP ROW: Price evolution
    axes[0, idx].plot(final_prices_df.index, final_prices_df[asset], 
                     linewidth=1.2, color='#2E86AB', alpha=0.9)
    axes[0, idx].set_title(f'{asset} Price', fontsize=13, fontweight='bold', pad=10)
    axes[0, idx].set_ylabel('Price (USD)', fontsize=11)
    axes[0, idx].grid(True, alpha=0.3, linestyle='--')
    
    # Format x-axis dates for price plot
    axes[0, idx].xaxis.set_major_locator(mdates.YearLocator())
    axes[0, idx].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    axes[0, idx].xaxis.set_minor_locator(mdates.MonthLocator((1, 7)))
    
    # BOTTOM ROW: Log returns 
    axes[1, idx].plot(log_returns_df.index, log_returns_df[asset], 
                     linewidth=0.5, color='#A23B72', alpha=0.6)
    axes[1, idx].axhline(y=0, color='darkred', linestyle='--', linewidth=1.2, alpha=0.7)
    axes[1, idx].set_title(f'{asset} Log Returns', fontsize=13, fontweight='bold', pad=10)
    axes[1, idx].set_ylabel('Log Return', fontsize=11)
    axes[1, idx].set_xlabel('Date', fontsize=11)
    axes[1, idx].grid(True, alpha=0.3, linestyle='--')
    
    # Format x-axis dates for returns plot
    axes[1, idx].xaxis.set_major_locator(mdates.YearLocator())
    axes[1, idx].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    axes[1, idx].xaxis.set_minor_locator(mdates.MonthLocator((1, 7)))
    
    # Rotate labels for readability
    for ax in [axes[0, idx], axes[1, idx]]:
        ax.tick_params(axis='x', rotation=0)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

plt.suptitle('🔹 Cryptocurrency Time-Series: Prices & Log Returns', 
             fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.show()

print("\n🎯 Data successfully prepared for time-series forecasting!")

# ============================================================================
# Cell 3: Stationarity Testing - Foundation of Time-Series Forecasting
# ============================================================================

"""
WHY STATIONARITY MATTERS:
- ARIMA models require stationary data (constant mean, variance, autocorrelation)
- Prices typically have unit root (non-stationary) → Random Walk
- Returns are usually stationary → Suitable for modeling
- We test BOTH to confirm our assumptions before forecasting
"""

# Function to perform comprehensive stationarity tests
def test_stationarity(series, series_name, alpha=0.05):
    """
    Performs ADF and KPSS tests to check stationarity
    
    Parameters:
    -----------
    series : pd.Series
        Time series data to test
    series_name : str
        Name of the series for display
    alpha : float
        Significance level (default 5%)
    
    Returns:
    --------
    dict : Test results and interpretation
    """
    
    print(f"\n{'='*70}")
    print(f"📊 STATIONARITY TESTS: {series_name}")
    print(f"{'='*70}\n")
    
    # Remove any NaN values
    series_clean = series.dropna()
    
    # -------------------------
    # 1. AUGMENTED DICKEY-FULLER (ADF) TEST
    # -------------------------
    # H0: Series has a unit root (non-stationary)
    # H1: Series is stationary
    # If p-value < alpha → Reject H0 → Series is STATIONARY
    
    adf_result = adfuller(series_clean, autolag='AIC')
    
    print("🔹 AUGMENTED DICKEY-FULLER (ADF) TEST")
    print("-" * 70)
    print(f"   ADF Statistic:        {adf_result[0]:.6f}")
    print(f"   P-value:              {adf_result[1]:.6f}")
    print(f"   Lags Used:            {adf_result[2]}")
    print(f"   Number of Obs:        {adf_result[3]}")
    print(f"\n   Critical Values:")
    for key, value in adf_result[4].items():
        print(f"      {key}: {value:.4f}")
    
    # Interpretation
    adf_stationary = adf_result[1] < alpha
    print(f"\n   ✓ Result: ", end="")
    if adf_stationary:
        print(f"STATIONARY (p-value {adf_result[1]:.4f} < {alpha})")
    else:
        print(f"NON-STATIONARY (p-value {adf_result[1]:.4f} >= {alpha})")
    
    print("\n")
    
    # -------------------------
    # 2. KPSS TEST (Complementary test)
    # -------------------------
    # H0: Series is stationary
    # H1: Series has a unit root (non-stationary)
    # If p-value < alpha → Reject H0 → Series is NON-STATIONARY
    # OPPOSITE hypothesis to ADF!
    
    kpss_result = kpss(series_clean, regression='c', nlags='auto')
    
    print("🔹 KPSS TEST (Complementary)")
    print("-" * 70)
    print(f"   KPSS Statistic:       {kpss_result[0]:.6f}")
    print(f"   P-value:              {kpss_result[1]:.6f}")
    print(f"   Lags Used:            {kpss_result[2]}")
    print(f"\n   Critical Values:")
    for key, value in kpss_result[3].items():
        print(f"      {key}: {value:.4f}")
    
    # Interpretation (opposite to ADF!)
    kpss_stationary = kpss_result[1] > alpha
    print(f"\n   ✓ Result: ", end="")
    if kpss_stationary:
        print(f"STATIONARY (p-value {kpss_result[1]:.4f} >= {alpha})")
    else:
        print(f"NON-STATIONARY (p-value {kpss_result[1]:.4f} < {alpha})")
    
    print("\n")
    
    # -------------------------
    # 3. COMBINED INTERPRETATION
    # -------------------------
    print("🎯 COMBINED CONCLUSION:")
    print("-" * 70)
    
    if adf_stationary and kpss_stationary:
        conclusion = "✅ STATIONARY (Both tests agree)"
        recommendation = "Safe to use for ARIMA modeling"
    elif not adf_stationary and not kpss_stationary:
        conclusion = "❌ NON-STATIONARY (Both tests agree)"
        recommendation = "Apply differencing or use returns instead"
    else:
        conclusion = "⚠️ INCONCLUSIVE (Tests disagree)"
        recommendation = "Consider additional transformations or longer sample"
    
    print(f"   {conclusion}")
    print(f"   📌 Recommendation: {recommendation}")
    print(f"\n{'='*70}\n")
    
    return {
        'adf_statistic': adf_result[0],
        'adf_pvalue': adf_result[1],
        'adf_stationary': adf_stationary,
        'kpss_statistic': kpss_result[0],
        'kpss_pvalue': kpss_result[1],
        'kpss_stationary': kpss_stationary,
        'conclusion': conclusion,
        'recommendation': recommendation
    }


# ============================================================================
# RUN STATIONARITY TESTS
# ============================================================================

# Store results for comparison
stationarity_results = {}

# Test on PRICES (expect non-stationary)
print("\n" + "🔴" * 35)
print("TESTING PRICES (Typically Non-Stationary)")
print("🔴" * 35)

for asset in focus_assets:
    results = test_stationarity(final_prices_df[asset], f"{asset} Price")
    stationarity_results[f'{asset}_price'] = results

# Test on LOG RETURNS (expect stationary)
print("\n" + "🟢" * 35)
print("TESTING LOG RETURNS (Typically Stationary)")
print("🟢" * 35)

for asset in focus_assets:
    results = test_stationarity(log_returns_df[asset], f"{asset} Log Returns")
    stationarity_results[f'{asset}_returns'] = results

print("\n✅ Stationarity testing complete!")
print("💡 Next: Visual confirmation with rolling statistics")

# ============================================================================
# Cell 4: Visual Confirmation of Stationarity - Rolling Statistics
# ============================================================================

"""
Visual inspection using rolling mean and standard deviation:
- STATIONARY series: Rolling stats should be relatively stable
- NON-STATIONARY series: Rolling stats will trend/drift significantly
"""

def plot_rolling_statistics(series, series_name, window=30):
    """
    Plots original series with rolling mean and rolling std
    
    Parameters:
    -----------
    series : pd.Series
        Time series to analyze
    series_name : str
        Name for plot title
    window : int
        Rolling window size (default 30 days)
    """
    
    # Calculate rolling statistics
    rolling_mean = series.rolling(window=window).mean()
    rolling_std = series.rolling(window=window).std()
    
    # Create plot
    fig, ax = plt.subplots(figsize=(15, 5))
    
    # Plot original series
    ax.plot(series.index, series, color='steelblue', linewidth=1, 
            alpha=0.6, label='Original')
    
    # Plot rolling mean
    ax.plot(rolling_mean.index, rolling_mean, color='red', linewidth=2, 
            label=f'Rolling Mean ({window}d)')
    
    # Plot rolling std as filled area
    ax.fill_between(series.index, 
                     rolling_mean - rolling_std, 
                     rolling_mean + rolling_std,
                     color='orange', alpha=0.2, 
                     label=f'±1 Rolling Std ({window}d)')
    
    ax.set_title(f'Rolling Statistics: {series_name}', 
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Date', fontsize=11)
    ax.set_ylabel('Value', fontsize=11)
    ax.legend(loc='best', fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.show()


# ============================================================================
# VISUALIZE STATIONARITY FOR PRICES vs RETURNS
# ============================================================================

print("🔍 VISUAL STATIONARITY ANALYSIS\n")
print("="*70)
print("📌 Key Insight:")
print("   - Non-stationary: Rolling mean/std will DRIFT significantly")
print("   - Stationary: Rolling mean/std will be STABLE around zero")
print("="*70 + "\n")

# Select one asset for detailed analysis (e.g., BTC)
test_asset = focus_assets[0]

print(f"🎯 Analyzing: {test_asset}\n")

# 1. PRICE (Non-Stationary Example)
print(f"📊 {test_asset} PRICE (Expected: Non-Stationary)")
print("-" * 70)
plot_rolling_statistics(final_prices_df[test_asset], 
                        f'{test_asset} Price', 
                        window=30)

# 2. LOG RETURNS (Stationary Example)
print(f"\n📊 {test_asset} LOG RETURNS (Expected: Stationary)")
print("-" * 70)
plot_rolling_statistics(log_returns_df[test_asset], 
                        f'{test_asset} Log Returns', 
                        window=30)

# ============================================================================
# SUMMARY TABLE: Stationarity Test Results
# ============================================================================

print("\n" + "="*70)
print("📋 STATIONARITY TEST SUMMARY")
print("="*70 + "\n")

# Create summary dataframe
summary_data = []
for key, result in stationarity_results.items():
    asset_name, data_type = key.rsplit('_', 1)
    summary_data.append({
        'Asset': asset_name.upper(),
        'Data Type': data_type.capitalize(),
        'ADF p-value': f"{result['adf_pvalue']:.4f}",
        'ADF Result': '✅ Stationary' if result['adf_stationary'] else '❌ Non-Stat',
        'KPSS p-value': f"{result['kpss_pvalue']:.4f}",
        'KPSS Result': '✅ Stationary' if result['kpss_stationary'] else '❌ Non-Stat',
        'Conclusion': result['conclusion'].split('(')[0].strip()
    })

summary_df = pd.DataFrame(summary_data)
print(summary_df.to_string(index=False))

print("\n" + "="*70)
print("🎓 KEY TAKEAWAYS:")
print("="*70)
print("✅ Prices are NON-STATIONARY → Use differencing or model returns")
print("✅ Log Returns are STATIONARY → Ready for ARIMA/GARCH forecasting")
print("✅ This pattern is TYPICAL in financial markets (efficient market hypothesis)")
print("\n💡 Next: ACF/PACF analysis to determine ARIMA order (p, d, q)")

# ============================================================================
# Cell 5: ACF & PACF Analysis - Identifying ARIMA Model Orders
# ============================================================================

"""
AUTOCORRELATION ANALYSIS - Why it matters:

ACF (Autocorrelation Function):
- Measures correlation between series and its lagged values
- Helps identify MA (Moving Average) order 'q'
- Pattern: Cuts off after q lags → MA(q) model

PACF (Partial Autocorrelation Function):
- Measures correlation after removing effect of intermediate lags
- Helps identify AR (Autoregressive) order 'p'
- Pattern: Cuts off after p lags → AR(p) model

INTERPRETATION GUIDE:
┌─────────────────┬──────────────────┬──────────────────┐
│   ACF Pattern   │   PACF Pattern   │   Model Suggested│
├─────────────────┼──────────────────┼──────────────────┤
│ Cuts off @ lag q│ Decays gradually │   MA(q)          │
│ Decays gradually│ Cuts off @ lag p │   AR(p)          │
│ Decays gradually│ Decays gradually │   ARMA(p,q)      │
│ No significant  │ No significant   │   White Noise    │
└─────────────────┴──────────────────┴──────────────────┘
"""

def plot_acf_pacf_analysis(series, series_name, lags=40, alpha=0.05):
    """
    Comprehensive ACF/PACF analysis with interpretation
    
    Parameters:
    -----------
    series : pd.Series
        Stationary time series (use log returns!)
    series_name : str
        Name for display
    lags : int
        Number of lags to analyze (default 40)
    alpha : float
        Significance level for confidence intervals
    """
    
    # Remove NaN values
    series_clean = series.dropna()
    
    print(f"\n{'='*70}")
    print(f"📊 ACF/PACF ANALYSIS: {series_name}")
    print(f"{'='*70}\n")
    
    # Calculate ACF and PACF values
    acf_values = acf(series_clean, nlags=lags, alpha=alpha)
    pacf_values = pacf(series_clean, nlags=lags, alpha=alpha)
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    # -------------------------
    # Top Left: Time Series
    # -------------------------
    axes[0, 0].plot(series.index, series, linewidth=0.8, color='steelblue', alpha=0.7)
    axes[0, 0].axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
    axes[0, 0].set_title(f'Original Series: {series_name}', 
                         fontsize=12, fontweight='bold', pad=10)
    axes[0, 0].set_ylabel('Value', fontsize=10)
    axes[0, 0].grid(True, alpha=0.3, linestyle='--')
    
    # -------------------------
    # Top Right: Distribution
    # -------------------------
    axes[0, 1].hist(series_clean, bins=50, color='coral', alpha=0.7, edgecolor='black')
    axes[0, 1].axvline(x=series_clean.mean(), color='red', linestyle='--', 
                       linewidth=2, label=f'Mean: {series_clean.mean():.6f}')
    axes[0, 1].axvline(x=0, color='green', linestyle='--', 
                       linewidth=2, label='Zero')
    axes[0, 1].set_title(f'Distribution of {series_name}', 
                         fontsize=12, fontweight='bold', pad=10)
    axes[0, 1].set_xlabel('Value', fontsize=10)
    axes[0, 1].set_ylabel('Frequency', fontsize=10)
    axes[0, 1].legend(fontsize=9)
    axes[0, 1].grid(True, alpha=0.3, linestyle='--')
    
    # -------------------------
    # Bottom Left: ACF Plot
    # -------------------------
    plot_acf(series_clean, lags=lags, ax=axes[1, 0], alpha=alpha)
    axes[1, 0].set_title('ACF (Autocorrelation Function) - Identifies MA order', 
                         fontsize=12, fontweight='bold', pad=10)
    axes[1, 0].set_xlabel('Lag', fontsize=10)
    axes[1, 0].set_ylabel('Correlation', fontsize=10)
    axes[1, 0].grid(True, alpha=0.3, linestyle='--')
    
    # -------------------------
    # Bottom Right: PACF Plot
    # -------------------------
    plot_pacf(series_clean, lags=lags, ax=axes[1, 1], alpha=alpha, method='ywm')
    axes[1, 1].set_title('PACF (Partial Autocorrelation Function) - Identifies AR order', 
                         fontsize=12, fontweight='bold', pad=10)
    axes[1, 1].set_xlabel('Lag', fontsize=10)
    axes[1, 1].set_ylabel('Partial Correlation', fontsize=10)
    axes[1, 1].grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.show()
    
    # -------------------------
    # Automated Interpretation
    # -------------------------
    print("\n🔍 AUTOMATED INTERPRETATION:")
    print("-" * 70)
    
    # Find significant lags (outside confidence interval)
    # ACF significant lags (for MA order suggestion)
    acf_ci_lower = acf_values[1][:, 0] - acf_values[0]
    acf_ci_upper = acf_values[1][:, 1] - acf_values[0]
    acf_significant = np.where(np.abs(acf_values[0][1:]) > np.abs(acf_ci_upper[1:]))[0] + 1
    
    # PACF significant lags (for AR order suggestion)
    pacf_ci_lower = pacf_values[1][:, 0] - pacf_values[0]
    pacf_ci_upper = pacf_values[1][:, 1] - pacf_values[0]
    pacf_significant = np.where(np.abs(pacf_values[0][1:]) > np.abs(pacf_ci_upper[1:]))[0] + 1
    
    print(f"📌 Significant ACF lags (first 10): {acf_significant[:10].tolist() if len(acf_significant) > 0 else 'None'}")
    print(f"📌 Significant PACF lags (first 10): {pacf_significant[:10].tolist() if len(pacf_significant) > 0 else 'None'}")
    
    # Suggest ARIMA order
    print("\n🎯 SUGGESTED ARIMA ORDERS:")
    print("-" * 70)
    
    if len(acf_significant) == 0 and len(pacf_significant) == 0:
        print("   ✅ Series resembles WHITE NOISE (no significant autocorrelation)")
        print("   📌 Suggested: ARIMA(0,0,0) or simple mean model")
        suggested_p, suggested_q = 0, 0
    elif len(pacf_significant) > 0 and len(acf_significant) == 0:
        suggested_p = min(pacf_significant[0], 5)  # Cap at 5 for parsimony
        suggested_q = 0
        print(f"   ✅ PACF cuts off, ACF decays → AR process")
        print(f"   📌 Suggested: ARIMA({suggested_p},0,0)")
    elif len(acf_significant) > 0 and len(pacf_significant) == 0:
        suggested_p = 0
        suggested_q = min(acf_significant[0], 5)
        print(f"   ✅ ACF cuts off, PACF decays → MA process")
        print(f"   📌 Suggested: ARIMA(0,0,{suggested_q})")
    else:
        suggested_p = min(pacf_significant[0] if len(pacf_significant) > 0 else 1, 3)
        suggested_q = min(acf_significant[0] if len(acf_significant) > 0 else 1, 3)
        print(f"   ✅ Both ACF and PACF decay → ARMA process")
        print(f"   📌 Suggested: ARIMA({suggested_p},0,{suggested_q})")
    
    print("\n💡 Note: These are starting points. Use AIC/BIC for final selection!")
    print("="*70 + "\n")
    
    return {
        'acf_significant_lags': acf_significant.tolist(),
        'pacf_significant_lags': pacf_significant.tolist(),
        'suggested_p': suggested_p,
        'suggested_q': suggested_q
    }


# ============================================================================
# RUN ACF/PACF ANALYSIS ON LOG RETURNS (Stationary Data)
# ============================================================================

print("\n" + "🟢" * 35)
print("ACF/PACF ANALYSIS FOR LOG RETURNS (Stationary Series)")
print("🟢" * 35)

# Store suggestions for each asset
arima_suggestions = {}

for asset in focus_assets:
    result = plot_acf_pacf_analysis(
        log_returns_df[asset], 
        f'{asset} Log Returns',
        lags=40
    )
    arima_suggestions[asset] = result

# ============================================================================
# SUMMARY OF ARIMA ORDER SUGGESTIONS
# ============================================================================

print("\n" + "="*70)
print("📋 ARIMA ORDER SUGGESTIONS SUMMARY")
print("="*70 + "\n")

summary_data = []
for asset, suggestion in arima_suggestions.items():
    summary_data.append({
        'Asset': asset,
        'Suggested p (AR)': suggestion['suggested_p'],
        'Suggested d (Diff)': 0,  # Returns already stationary
        'Suggested q (MA)': suggestion['suggested_q'],
        'ARIMA Order': f"({suggestion['suggested_p']}, 0, {suggestion['suggested_q']})"
    })

suggestion_df = pd.DataFrame(summary_data)
print(suggestion_df.to_string(index=False))

print("\n" + "="*70)
print("🎓 NEXT STEPS:")
print("="*70)
print("1. ✅ We have stationary data (log returns)")
print("2. ✅ We have suggested ARIMA orders from ACF/PACF")
print("3. 🎯 Next: Fit ARIMA models and evaluate with AIC/BIC")
print("4. 🎯 Then: GARCH models for volatility forecasting")
print("\n💡 Ready for Cell 6: ARIMA Model Fitting & Selection!")

# ============================================================================
# Cell 6: ARIMA Model Fitting & Selection - Finding Optimal Parameters
# ============================================================================

"""
MODEL SELECTION STRATEGY:
1. Start with ACF/PACF suggestions as baseline
2. Test nearby parameter combinations (grid search)
3. Select best model using AIC (Akaike) and BIC (Bayesian) criteria
4. Lower AIC/BIC = Better model (penalizes complexity)

AIC vs BIC:
- AIC: Better for prediction (less penalty for complexity)
- BIC: Better for interpretation (stronger penalty, prefers simpler models)
"""

from itertools import product
import warnings
warnings.filterwarnings('ignore')

def arima_model_selection(series, series_name, p_range, q_range, d=0):
    """
    Fits multiple ARIMA models and selects best using AIC/BIC
    
    Parameters:
    -----------
    series : pd.Series
        Stationary time series data
    series_name : str
        Asset name for display
    p_range : list
        Range of AR orders to test
    q_range : list
        Range of MA orders to test
    d : int
        Differencing order (0 for stationary returns)
    
    Returns:
    --------
    dict : Best model info and all results
    """
    
    print(f"\n{'='*70}")
    print(f"🔍 ARIMA MODEL SELECTION: {series_name}")
    print(f"{'='*70}\n")
    
    # Clean data
    series_clean = series.dropna()
    
    # Store results
    results = []
    
    print(f"Testing {len(p_range) * len(q_range)} ARIMA models...")
    print(f"Parameter space: p ∈ {p_range}, d = {d}, q ∈ {q_range}\n")
    
    # Grid search over p and q
    for p, q in product(p_range, q_range):
        try:
            # Fit ARIMA model
            model = ARIMA(series_clean, order=(p, d, q))
            fitted_model = model.fit()
            
            # Store metrics
            results.append({
                'p': p,
                'd': d,
                'q': q,
                'AIC': fitted_model.aic,
                'BIC': fitted_model.bic,
                'Log-Likelihood': fitted_model.llf,
                'model': fitted_model
            })
            
            print(f"✓ ARIMA({p},{d},{q}): AIC={fitted_model.aic:.2f}, BIC={fitted_model.bic:.2f}")
            
        except Exception as e:
            print(f"✗ ARIMA({p},{d},{q}): Failed to converge")
            continue
    
    print(f"\n{'='*70}\n")
    
    if not results:
        print("❌ No models converged successfully!")
        return None
    
    # Convert to DataFrame for easy comparison
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('AIC').reset_index(drop=True)
    
    # Display top 5 models
    print("🏆 TOP 5 MODELS (by AIC):")
    print("-" * 70)
    display_df = results_df[['p', 'd', 'q', 'AIC', 'BIC', 'Log-Likelihood']].head()
    print(display_df.to_string(index=False))
    
    # Best model by AIC
    best_aic = results_df.iloc[0]
    best_aic_order = (int(best_aic['p']), int(best_aic['d']), int(best_aic['q']))
    
    # Best model by BIC
    best_bic_idx = results_df['BIC'].idxmin()
    best_bic = results_df.iloc[best_bic_idx]
    best_bic_order = (int(best_bic['p']), int(best_bic['d']), int(best_bic['q']))
    
    print(f"\n{'='*70}")
    print("🎯 BEST MODELS:")
    print("-" * 70)
    print(f"📊 Best by AIC: ARIMA{best_aic_order} (AIC={best_aic['AIC']:.2f})")
    print(f"📊 Best by BIC: ARIMA{best_bic_order} (BIC={best_bic['BIC']:.2f})")
    
    # Get the best model
    best_model = best_aic['model']
    
    print(f"\n{'='*70}")
    print(f"📋 SELECTED MODEL SUMMARY: ARIMA{best_aic_order}")
    print(f"{'='*70}")
    print(best_model.summary())
    print(f"{'='*70}\n")
    
    return {
        'best_order': best_aic_order,
        'best_model': best_model,
        'results_df': results_df,
        'series_name': series_name
    }


# ============================================================================
# FIT ARIMA MODELS FOR EACH ASSET
# ============================================================================

print("\n" + "🚀" * 35)
print("FITTING ARIMA MODELS FOR CRYPTO ASSETS")
print("🚀" * 35)

# Store fitted models
fitted_models = {}

for asset in focus_assets:
    # Get suggested orders from Cell 5
    suggested_p = arima_suggestions[asset]['suggested_p']
    suggested_q = arima_suggestions[asset]['suggested_q']
    
    # Define search space around suggestions
    # Test p and q from 0 to suggestion+1 (with max cap)
    p_range = list(range(0, min(suggested_p + 2, 4)))
    q_range = list(range(0, min(suggested_q + 2, 4)))
    
    print(f"\n📊 Processing: {asset}")
    print(f"   Suggested from ACF/PACF: ARIMA({suggested_p},0,{suggested_q})")
    print(f"   Search space: p={p_range}, q={q_range}")
    
    # Fit and select best model
    model_info = arima_model_selection(
        series=log_returns_df[asset],
        series_name=f"{asset} Log Returns",
        p_range=p_range,
        q_range=q_range,
        d=0  # Already stationary
    )
    
    if model_info:
        fitted_models[asset] = model_info

print("\n" + "="*70)
print("✅ ARIMA MODEL FITTING COMPLETE!")
print("="*70)

# ============================================================================
# COMPARISON TABLE ACROSS ASSETS
# ============================================================================

print("\n" + "="*70)
print("📊 FINAL MODEL SELECTION SUMMARY")
print("="*70 + "\n")

comparison_data = []
for asset, info in fitted_models.items():
    order = info['best_order']
    model = info['best_model']
    comparison_data.append({
        'Asset': asset,
        'ARIMA Order': f"{order}",
        'AIC': f"{model.aic:.2f}",
        'BIC': f"{model.bic:.2f}",
        'Log-Likelihood': f"{model.llf:.2f}"
    })

comparison_df = pd.DataFrame(comparison_data)
print(comparison_df.to_string(index=False))

print("\n" + "="*70)
print("🎓 KEY INSIGHTS:")
print("="*70)
print("✅ Lower AIC/BIC = Better fit")
print("✅ Models are fitted on LOG RETURNS (stationary)")
print("✅ These models capture short-term autocorrelation patterns")
print("\n💡 Next: Model diagnostics (residual analysis) & forecasting!")

# ============================================================================
# Cell 7: ARIMA Model Diagnostics - Residual Analysis
# ============================================================================

"""
RESIDUAL DIAGNOSTICS - Why it matters:

Good model → Residuals should be WHITE NOISE:
1. ✅ Mean ≈ 0
2. ✅ Constant variance (homoskedastic)
3. ✅ No autocorrelation (ACF/PACF insignificant)
4. ✅ Normally distributed (ideally)

If residuals show patterns:
- Autocorrelation → Model underspecified (need higher order)
- Heteroskedasticity → Volatility clustering (need GARCH!)
- Non-normality → Fat tails (typical in crypto, GARCH helps)
"""

def comprehensive_diagnostics(fitted_model, series_name):
    """
    Complete residual diagnostics for ARIMA model
    
    Parameters:
    -----------
    fitted_model : ARIMAResults
        Fitted ARIMA model
    series_name : str
        Asset name for display
    """
    
    print(f"\n{'='*70}")
    print(f"🔬 RESIDUAL DIAGNOSTICS: {series_name}")
    print(f"{'='*70}\n")
    
    # Extract residuals
    residuals = fitted_model.resid
    
    # Create comprehensive diagnostic plot
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    
    # -------------------------
    # 1. Residuals over time
    # -------------------------
    axes[0, 0].plot(residuals.index, residuals, linewidth=0.5, color='steelblue', alpha=0.7)
    axes[0, 0].axhline(y=0, color='red', linestyle='--', linewidth=1.5)
    axes[0, 0].set_title(f'Residuals Over Time', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('Residual', fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    # -------------------------
    # 2. Residuals histogram & normality
    # -------------------------
    axes[0, 1].hist(residuals, bins=50, color='coral', alpha=0.7, edgecolor='black', density=True)
    
    # Overlay normal distribution
    mu, sigma = residuals.mean(), residuals.std()
    x = np.linspace(residuals.min(), residuals.max(), 100)
    axes[0, 1].plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2, label='Normal Distribution')
    axes[0, 1].set_title(f'Residual Distribution', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Residual', fontsize=10)
    axes[0, 1].set_ylabel('Density', fontsize=10)
    axes[0, 1].legend(fontsize=9)
    axes[0, 1].grid(True, alpha=0.3)
    
    # -------------------------
    # 3. Q-Q Plot (Normality check)
    # -------------------------
    stats.probplot(residuals, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title('Q-Q Plot (Normal Distribution)', fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # -------------------------
    # 4. ACF of Residuals
    # -------------------------
    plot_acf(residuals, lags=40, ax=axes[1, 1], alpha=0.05)
    axes[1, 1].set_title('ACF of Residuals (Should be White Noise)', 
                         fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    # -------------------------
    # 5. Squared Residuals (Check for ARCH effects)
    # -------------------------
    residuals_squared = residuals ** 2
    axes[2, 0].plot(residuals_squared.index, residuals_squared, 
                    linewidth=0.5, color='purple', alpha=0.6)
    axes[2, 0].set_title('Squared Residuals (Volatility Clustering)', 
                         fontsize=12, fontweight='bold')
    axes[2, 0].set_ylabel('Squared Residual', fontsize=10)
    axes[2, 0].set_xlabel('Date', fontsize=10)
    axes[2, 0].grid(True, alpha=0.3)
    
    # -------------------------
    # 6. ACF of Squared Residuals (ARCH test visual)
    # -------------------------
    plot_acf(residuals_squared, lags=40, ax=axes[2, 1], alpha=0.05)
    axes[2, 1].set_title('ACF of Squared Residuals (ARCH Effects)', 
                         fontsize=12, fontweight='bold')
    axes[2, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # -------------------------
    # Statistical Tests
    # -------------------------
    print("\n📊 STATISTICAL TESTS:")
    print("-" * 70)
    
    # 1. Ljung-Box Test (Residual autocorrelation)
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lb_test = acorr_ljungbox(residuals, lags=[10, 20, 30], return_df=True)
    
    print("\n1️⃣ LJUNG-BOX TEST (Residual Autocorrelation)")
    print("   H0: No autocorrelation in residuals (want p > 0.05)")
    print(f"\n{lb_test.to_string()}")
    
    if (lb_test['lb_pvalue'] > 0.05).all():
        print("\n   ✅ Residuals are WHITE NOISE (no autocorrelation)")
    else:
        print("\n   ⚠️ Some autocorrelation detected - consider higher order model")
    
    # 2. Jarque-Bera Test (Normality)
    from scipy.stats import jarque_bera
    jb_stat, jb_pvalue = jarque_bera(residuals)
    
    print("\n" + "-" * 70)
    print("2️⃣ JARQUE-BERA TEST (Normality)")
    print("   H0: Residuals are normally distributed (want p > 0.05)")
    print(f"   JB Statistic: {jb_stat:.4f}")
    print(f"   P-value: {jb_pvalue:.4f}")
    
    if jb_pvalue > 0.05:
        print("   ✅ Residuals are approximately NORMAL")
    else:
        print("   ⚠️ Residuals are NON-NORMAL (fat tails - common in crypto)")
    
    # 3. ARCH-LM Test (Heteroskedasticity)
    from statsmodels.stats.diagnostic import het_arch
    arch_test = het_arch(residuals, nlags=10)
    
    print("\n" + "-" * 70)
    print("3️⃣ ARCH-LM TEST (Volatility Clustering)")
    print("   H0: No ARCH effects (want p > 0.05 for no volatility clustering)")
    print(f"   LM Statistic: {arch_test[0]:.4f}")
    print(f"   P-value: {arch_test[1]:.4f}")
    print(f"   F-Statistic: {arch_test[2]:.4f}")
    print(f"   F P-value: {arch_test[3]:.4f}")
    
    if arch_test[1] > 0.05:
        print("   ✅ No significant ARCH effects")
    else:
        print("   🎯 ARCH EFFECTS DETECTED → GARCH modeling recommended!")
    
    # 4. Descriptive Statistics
    print("\n" + "-" * 70)
    print("4️⃣ RESIDUAL DESCRIPTIVE STATISTICS")
    print(f"   Mean: {residuals.mean():.6f} (should be ≈ 0)")
    print(f"   Std Dev: {residuals.std():.6f}")
    print(f"   Skewness: {stats.skew(residuals):.4f} (0 = symmetric)")
    print(f"   Kurtosis: {stats.kurtosis(residuals):.4f} (0 = normal, >0 = fat tails)")
    print(f"   Min: {residuals.min():.6f}")
    print(f"   Max: {residuals.max():.6f}")
    
    print(f"\n{'='*70}\n")
    
    return {
        'residuals': residuals,
        'ljungbox_pvalue': lb_test['lb_pvalue'].mean(),
        'jb_pvalue': jb_pvalue,
        'arch_pvalue': arch_test[1],
        'mean': residuals.mean(),
        'std': residuals.std(),
        'skew': stats.skew(residuals),
        'kurtosis': stats.kurtosis(residuals)
    }


# ============================================================================
# RUN DIAGNOSTICS FOR ALL FITTED MODELS
# ============================================================================

print("\n" + "🔬" * 35)
print("COMPREHENSIVE RESIDUAL DIAGNOSTICS")
print("🔬" * 35)

diagnostic_results = {}

for asset, model_info in fitted_models.items():
    print(f"\n{'█' * 70}")
    print(f"🎯 Asset: {asset}")
    print(f"📊 Model: ARIMA{model_info['best_order']}")
    print(f"{'█' * 70}")
    
    diagnostics = comprehensive_diagnostics(
        model_info['best_model'],
        f"{asset} - ARIMA{model_info['best_order']}"
    )
    
    diagnostic_results[asset] = diagnostics

# ============================================================================
# DIAGNOSTIC SUMMARY TABLE
# ============================================================================

print("\n" + "="*70)
print("📋 DIAGNOSTIC SUMMARY ACROSS ASSETS")
print("="*70 + "\n")

summary_data = []
for asset, diag in diagnostic_results.items():
    summary_data.append({
        'Asset': asset,
        'Model': f"ARIMA{fitted_models[asset]['best_order']}",
        'LB p-val': f"{diag['ljungbox_pvalue']:.3f}",
        'JB p-val': f"{diag['jb_pvalue']:.3f}",
        'ARCH p-val': f"{diag['arch_pvalue']:.3f}",
        'Kurtosis': f"{diag['kurtosis']:.2f}",
        'Need GARCH?': '🎯 YES' if diag['arch_pvalue'] < 0.05 else '✅ No'
    })

summary_df = pd.DataFrame(summary_data)
print(summary_df.to_string(index=False))

print("\n" + "="*70)
print("🎓 INTERPRETATION GUIDE:")
print("="*70)
print("📌 LB p-val > 0.05: Residuals are white noise ✅")
print("📌 JB p-val > 0.05: Residuals are normal ✅")
print("📌 ARCH p-val < 0.05: Volatility clustering → Need GARCH! 🎯")
print("📌 Kurtosis > 0: Fat tails (typical in crypto)")
print("\n💡 Next: GARCH modeling for volatility forecasting!")

# ============================================================================
# Cell 8: GARCH Models - Modeling Volatility Clustering in Crypto
# ============================================================================

"""
GARCH MODELS - Why they matter in DeFi/Crypto:

Traditional ARIMA: Assumes constant variance → FAILS in crypto!
GARCH: Models TIME-VARYING volatility → Essential for:
  - Risk management (VaR, CVaR)
  - Option pricing
  - Portfolio optimization
  - Trading strategies (volatility targeting)

GARCH(p,q) Structure:
  - p: Number of lagged squared residuals (ARCH terms)
  - q: Number of lagged conditional variances (GARCH terms)
  
Most common: GARCH(1,1) - Captures most volatility dynamics
"""

def fit_garch_model(series, series_name, p=1, q=1, dist='normal'):
    """
    Fits GARCH model for volatility forecasting
    
    Parameters:
    -----------
    series : pd.Series
        Returns series (NOT prices!)
    series_name : str
        Asset name
    p : int
        ARCH order (lag of squared residuals)
    q : int
        GARCH order (lag of conditional variance)
    dist : str
        Error distribution ('normal', 't', 'skewt')
    
    Returns:
    --------
    Fitted GARCH model
    """
    
    print(f"\n{'='*70}")
    print(f"📊 GARCH({p},{q}) MODEL: {series_name}")
    print(f"{'='*70}\n")
    
    # Clean data
    series_clean = series.dropna() * 100  # Scale to percentage for better numerical stability
    
    # Specify GARCH model
    # Mean model: constant mean (can also use AR, but we found white noise)
    # Volatility model: GARCH(p,q)
    model = arch_model(
        series_clean, 
        mean='Constant',  # Constant mean (since returns are white noise)
        vol='GARCH',      # GARCH volatility
        p=p,              # ARCH order
        q=q,              # GARCH order
        dist=dist         # Error distribution
    )
    
    # Fit model
    fitted_model = model.fit(disp='off')
    
    # Display results
    print(fitted_model.summary())
    
    return fitted_model

def garch_forecast_30d(fitted_garch):
    """Return next-day sigma and cumulative 30-day sigma (daily units, %)."""
    fc = fitted_garch.forecast(horizon=30, reindex=False)
    var_path = fc.variance.values[-1, :]          # %^2 daily
    sigma1 = float(np.sqrt(var_path[0]))          # next-day %
    sigma30_cum = float(np.sqrt(var_path.sum()))  # cumulative 30d %
    params = fitted_garch.params
    alpha = float(params.get('alpha[1]', np.nan))
    beta  = float(params.get('beta[1]',  np.nan))
    persistence = alpha + beta
    return sigma1, sigma30_cum, alpha, beta, persistence


def visualize_garch_results(fitted_garch, series, series_name):
    """
    Visualizes GARCH model results
    """
    
    print(f"\n{'='*70}")
    print(f"📈 GARCH VISUALIZATION: {series_name}")
    print(f"{'='*70}\n")
    
    # Extract components
    conditional_volatility = fitted_garch.conditional_volatility
    standardized_residuals = fitted_garch.std_resid
    
    # Create visualization
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    
    # -------------------------
    # 1. Returns with conditional volatility bands
    # -------------------------
    series_scaled = series.dropna() * 100
    axes[0, 0].plot(series_scaled.index, series_scaled, linewidth=0.5, 
                    color='steelblue', alpha=0.6, label='Returns')
    axes[0, 0].plot(conditional_volatility.index, conditional_volatility, 
                    color='red', linewidth=1.5, label='Conditional Volatility')
    axes[0, 0].plot(conditional_volatility.index, -conditional_volatility, 
                    color='red', linewidth=1.5)
    axes[0, 0].fill_between(conditional_volatility.index, 
                            -conditional_volatility, conditional_volatility,
                            color='red', alpha=0.1)
    axes[0, 0].set_title(f'{series_name}: Returns with Volatility Bands', 
                         fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('Return (%)', fontsize=10)
    axes[0, 0].legend(fontsize=9)
    axes[0, 0].grid(True, alpha=0.3)
    
    # -------------------------
    # 2. Conditional volatility over time
    # -------------------------
    axes[0, 1].plot(conditional_volatility.index, conditional_volatility, 
                    linewidth=1.5, color='darkred')
    axes[0, 1].set_title('Conditional Volatility (σ_t)', 
                         fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('Volatility (%)', fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)
    
    # -------------------------
    # 3. Standardized residuals
    # -------------------------
    axes[1, 0].plot(standardized_residuals.index, standardized_residuals, 
                    linewidth=0.5, color='steelblue', alpha=0.7)
    axes[1, 0].axhline(y=0, color='red', linestyle='--', linewidth=1)
    axes[1, 0].set_title('Standardized Residuals', 
                         fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('Std. Residual', fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)
    
    # -------------------------
    # 4. Histogram of standardized residuals
    # -------------------------
    axes[1, 1].hist(standardized_residuals, bins=50, color='coral', 
                    alpha=0.7, edgecolor='black', density=True)
    
    # Overlay normal distribution
    x = np.linspace(standardized_residuals.min(), standardized_residuals.max(), 100)
    axes[1, 1].plot(x, stats.norm.pdf(x, 0, 1), 'r-', linewidth=2, 
                    label='Standard Normal')
    axes[1, 1].set_title('Distribution of Standardized Residuals', 
                         fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Std. Residual', fontsize=10)
    axes[1, 1].legend(fontsize=9)
    axes[1, 1].grid(True, alpha=0.3)
    
    # -------------------------
    # 5. ACF of standardized residuals
    # -------------------------
    plot_acf(standardized_residuals, lags=40, ax=axes[2, 0], alpha=0.05)
    axes[2, 0].set_title('ACF of Standardized Residuals', 
                         fontsize=12, fontweight='bold')
    axes[2, 0].grid(True, alpha=0.3)
    
    # -------------------------
    # 6. ACF of squared standardized residuals
    # -------------------------
    plot_acf(standardized_residuals**2, lags=40, ax=axes[2, 1], alpha=0.05)
    axes[2, 1].set_title('ACF of Squared Std. Residuals (Should be White Noise)', 
                         fontsize=12, fontweight='bold')
    axes[2, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Statistics on standardized residuals
    print("\n📊 STANDARDIZED RESIDUALS STATISTICS:")
    print("-" * 70)
    print(f"   Mean: {standardized_residuals.mean():.6f} (should be ≈ 0)")
    print(f"   Std Dev: {standardized_residuals.std():.6f} (should be ≈ 1)")
    print(f"   Skewness: {stats.skew(standardized_residuals):.4f}")
    print(f"   Kurtosis: {stats.kurtosis(standardized_residuals):.4f}")
    
    # Re-test for ARCH effects
    from statsmodels.stats.diagnostic import het_arch
    arch_test = het_arch(standardized_residuals, nlags=10)
    
    print("\n📌 ARCH-LM TEST ON STANDARDIZED RESIDUALS:")
    print(f"   P-value: {arch_test[1]:.4f}")
    
    if arch_test[1] > 0.05:
        print("   ✅ GARCH successfully captured volatility clustering!")
    else:
        print("   ⚠️ Some ARCH effects remain - consider higher order or different distribution")
    
    print(f"\n{'='*70}\n")


# ============================================================================
# FIT GARCH MODELS
# ============================================================================

print("\n" + "📈" * 35)
print("GARCH MODELING FOR VOLATILITY FORECASTING")
print("📈" * 35)

garch_models = {}

# Focus on DOGE (has ARCH effects) but also fit for comparison
for asset in focus_assets:
    
    print(f"\n{'█' * 70}")
    print(f"🎯 Processing: {asset}")
    
    # Check if ARCH effects were detected
    needs_garch = diagnostic_results[asset]['arch_pvalue'] < 0.05
    
    if needs_garch:
        print(f"   🎯 ARCH effects detected (p={diagnostic_results[asset]['arch_pvalue']:.3f})")
        print(f"   → Fitting GARCH model...")
    else:
        print(f"   ℹ️ No strong ARCH effects (p={diagnostic_results[asset]['arch_pvalue']:.3f})")
        print(f"   → Fitting GARCH for comparison/demonstration...")
    
    print(f"{'█' * 70}")
    
    # Fit GARCH(1,1) - most common specification
    fitted_garch = fit_garch_model(
        log_returns_df[asset],
        f"{asset} Log Returns",
        p=1,
        q=1,
        dist='normal'  # Can also try 't' or 'skewt' for fat tails
    )
    
    # Visualize results
    visualize_garch_results(
        fitted_garch,
        log_returns_df[asset],
        asset
    )
    
    garch_models[asset] = fitted_garch

# ============================================================================
# GARCH SUMMARY COMPARISON
# ============================================================================

print("\n" + "="*70)
print("📋 GARCH MODEL COMPARISON")
print("="*70 + "\n")

garch_summary = []
for asset, model in garch_models.items():
    params = model.params
    
    garch_summary.append({
        'Asset': asset,
        'ω (omega)': f"{params['omega']:.6f}",
        'α (alpha)': f"{params['alpha[1]']:.4f}",
        'β (beta)': f"{params['beta[1]']:.4f}",
        'α + β': f"{params['alpha[1]'] + params['beta[1]']:.4f}",
        'AIC': f"{model.aic:.2f}",
        'BIC': f"{model.bic:.2f}"
    })

garch_df = pd.DataFrame(garch_summary)
print(garch_df.to_string(index=False))

print("\n" + "="*70)
print("🎓 GARCH INTERPRETATION:")
print("="*70)
print("📌 α (alpha): Impact of past shocks on volatility")
print("📌 β (beta): Persistence of volatility")
print("📌 α + β < 1: Volatility is mean-reverting (stationary)")
print("📌 α + β ≈ 1: High persistence (volatility shocks last long)")
print("📌 Higher β: Volatility clustering is strong")

###########################--------------------------------------------------======================#######6666666666666666666666666666

# ============================================================================
# Cell 9: Time-Series Forecasting - Predicting Returns & Volatility
# ============================================================================

"""
FORECASTING STRATEGY:

1. ARIMA Forecasting:
   - Predicts future RETURNS (mean forecast)
   - Usually converges to mean quickly (especially for white noise)
   
2. GARCH Forecasting:
   - Predicts future VOLATILITY (variance forecast)
   - More useful for risk management than return prediction
   
3. Price Reconstruction:
   - Use forecasted log returns to project price paths
   - Include volatility bands from GARCH
"""

def forecast_arima_garch(arima_model, garch_model, series, asset_name, 
                         horizon=30, n_simulations=1000):
    """
    Comprehensive forecasting with ARIMA + GARCH
    
    Parameters:
    -----------
    arima_model : ARIMAResults
        Fitted ARIMA model
    garch_model : ARCHModelResult
        Fitted GARCH model
    series : pd.Series
        Original log returns series
    asset_name : str
        Asset name
    horizon : int
        Forecast horizon in days
    n_simulations : int
        Number of Monte Carlo paths (for uncertainty)
    
    Returns:
    --------
    dict : Forecast results
    """
    
    print(f"\n{'='*70}")
    print(f"🔮 FORECASTING: {asset_name}")
    print(f"   Horizon: {horizon} days ahead")
    print(f"{'='*70}\n")
    
    # -------------------------
    # 1. ARIMA Mean Forecast
    # -------------------------
    arima_forecast = arima_model.forecast(steps=horizon)
    arima_forecast_mean = arima_forecast.values if hasattr(arima_forecast, 'values') else arima_forecast
    
    # ARIMA confidence intervals (from model)
    forecast_result = arima_model.get_forecast(steps=horizon)
    arima_ci = forecast_result.conf_int()
    
    print("📊 ARIMA FORECAST (Returns):")
    print(f"   Mean return forecast: {arima_forecast_mean.mean():.6f}")
    print(f"   Return range: [{arima_forecast_mean.min():.6f}, {arima_forecast_mean.max():.6f}]")
    
    # -------------------------
    # 2. GARCH Volatility Forecast
    # -------------------------
    garch_forecast = garch_model.forecast(horizon=horizon, reindex=False)
    
    # Extract variance forecast and convert to volatility (std dev)
    variance_forecast = garch_forecast.variance.values[-1, :]
    volatility_forecast = np.sqrt(variance_forecast) / 100  # Convert back from percentage
    
    print(f"\n📈 GARCH FORECAST (Volatility):")
    print(f"   Initial volatility: {volatility_forecast[0]:.6f}")
    print(f"   Final volatility (day {horizon}): {volatility_forecast[-1]:.6f}")
    print(f"   Mean volatility: {volatility_forecast.mean():.6f}")
    
    # -------------------------
    # 3. Generate Forecast Dates
    # -------------------------
    last_date = final_prices_df[asset_name].dropna().index[-1]
    forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), 
                                   periods=horizon, freq='D')
    
    # -------------------------
    # 4. Monte Carlo Simulation (Price Paths)
    # -------------------------
    print(f"\n🎲 Monte Carlo Simulation ({n_simulations} paths)...")
    
    # Get last observed price (need to convert log returns back)
    last_price = final_prices_df[asset_name].iloc[-1]
    
    # Simulate price paths
    simulated_paths = np.zeros((n_simulations, horizon + 1))
    simulated_paths[:, 0] = last_price
    
    for sim in range(n_simulations):
        for t in range(horizon):
            # Use ARIMA mean + GARCH volatility for each step
            random_shock = np.random.normal(0, volatility_forecast[t])
            log_return = arima_forecast_mean[t] + random_shock
            simulated_paths[sim, t+1] = simulated_paths[sim, t] * np.exp(log_return)
    
    # Calculate percentiles
    percentile_5 = np.percentile(simulated_paths[:, 1:], 5, axis=0)
    percentile_25 = np.percentile(simulated_paths[:, 1:], 25, axis=0)
    percentile_50 = np.percentile(simulated_paths[:, 1:], 50, axis=0)
    percentile_75 = np.percentile(simulated_paths[:, 1:], 75, axis=0)
    percentile_95 = np.percentile(simulated_paths[:, 1:], 95, axis=0)
    
    print(f"   ✓ Simulation complete!")
    print(f"\n📊 {horizon}-Day Price Forecast:")
    print(f"   Current price: ${last_price:.2f}")
    print(f"   Median forecast: ${percentile_50[-1]:.2f}")
    print(f"   90% CI: [${percentile_5[-1]:.2f}, ${percentile_95[-1]:.2f}]")
    
    
    # ------ Probability of positive return over horizon ---
    final_prices = simulated_paths[:,-1]
    pos_prob = np.mean(final_prices>last_price) #in price level
    pos_prob_ret = np.mean((final_prices/last_price-1)>0) #equality
    print(f"   Prob( {asset_name} {horizon}-day return > 0) = {pos_prob_ret:.3%}")
    
    
    
    
    
    # -------------------------
    # 5. Visualization
    # -------------------------
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    # Plot 1: Historical + Forecast Price Paths
    # Show last 180 days of history
    historical_window = min(180, len(series))
    hist_prices = final_prices_df[asset_name].iloc[-historical_window:]
    
    axes[0, 0].plot(hist_prices.index, hist_prices, 
                    linewidth=2, color='steelblue', label='Historical', alpha=0.8)
    
    # Plot some simulated paths (not all, too many)
    for i in range(min(50, n_simulations)):
        axes[0, 0].plot(forecast_dates, simulated_paths[i, 1:], 
                       color='gray', alpha=0.05, linewidth=0.5)
    
    # Plot percentiles
    axes[0, 0].plot(forecast_dates, percentile_50, 
                    color='red', linewidth=2, label='Median Forecast')
    axes[0, 0].fill_between(forecast_dates, percentile_5, percentile_95,
                            color='red', alpha=0.2, label='90% CI')
    axes[0, 0].fill_between(forecast_dates, percentile_25, percentile_75,
                            color='red', alpha=0.3, label='50% CI')
    
    axes[0, 0].axvline(x=last_date, color='black', linestyle='--', 
                      linewidth=2, alpha=0.5, label='Forecast Start')
    axes[0, 0].set_title(f'{asset_name}: Price Forecast ({horizon} days)', 
                        fontsize=13, fontweight='bold')
    axes[0, 0].set_ylabel('Price (USD)', fontsize=11)
    axes[0, 0].legend(loc='best', fontsize=9)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Volatility Forecast
    axes[0, 1].plot(forecast_dates, volatility_forecast * 100, 
                    linewidth=2, color='darkred', marker='o', markersize=4)
    axes[0, 1].set_title(f'Volatility Forecast', 
                        fontsize=13, fontweight='bold')
    axes[0, 1].set_ylabel('Daily Volatility (%)', fontsize=11)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Return Forecast Distribution (Final Day)
    final_returns = (simulated_paths[:, -1] / last_price - 1) * 100
    axes[1, 0].hist(final_returns, bins=50, color='coral', alpha=0.7, 
                    edgecolor='black', density=True)
    axes[1, 0].axvline(x=np.median(final_returns), color='red', 
                      linestyle='--', linewidth=2, label=f'Median: {np.median(final_returns):.2f}%')
    axes[1, 0].axvline(x=0, color='black', linestyle='-', linewidth=1.5, alpha=0.5)
    axes[1, 0].set_title(f'Return Distribution ({horizon}-day)', 
                        fontsize=13, fontweight='bold')
    axes[1, 0].set_xlabel('Return (%)', fontsize=11)
    axes[1, 0].set_ylabel('Density', fontsize=11)
    axes[1, 0].legend(fontsize=9)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Price Forecast with Volatility Bands
    axes[1, 1].plot(forecast_dates, percentile_50, 
                    color='steelblue', linewidth=2.5, label='Median')
    
    # Add GARCH-based volatility bands (±2 std devs)
    cumulative_vol = np.sqrt(np.cumsum(variance_forecast)) / 100
    upper_band = percentile_50 * np.exp(2 * cumulative_vol)
    lower_band = percentile_50 * np.exp(-2 * cumulative_vol)
    
    axes[1, 1].plot(forecast_dates, upper_band, 
                    color='red', linewidth=1.5, linestyle='--', label='±2σ Bands')
    axes[1, 1].plot(forecast_dates, lower_band, 
                    color='red', linewidth=1.5, linestyle='--')
    axes[1, 1].fill_between(forecast_dates, lower_band, upper_band,
                            color='red', alpha=0.1)
    
    axes[1, 1].set_title('Price Forecast with GARCH Volatility Bands', 
                        fontsize=13, fontweight='bold')
    axes[1, 1].set_ylabel('Price (USD)', fontsize=11)
    axes[1, 1].set_xlabel('Date', fontsize=11)
    axes[1, 1].legend(fontsize=9)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print(f"\n{'='*70}\n")
    
    return {
        'forecast_dates': forecast_dates,
        'arima_forecast': arima_forecast_mean,
        'volatility_forecast': volatility_forecast,
        'simulated_paths': simulated_paths,
        'prob_pos_return': float(pos_prob_ret),
        'percentiles': {
            '5%': percentile_5,
            '25%': percentile_25,
            '50%': percentile_50,
            '75%': percentile_75,
            '95%': percentile_95
        }
    }


# ============================================================================
# GENERATE FORECASTS FOR ALL ASSETS
# ============================================================================

print("\n" + "🔮" * 35)
print("GENERATING PRICE & VOLATILITY FORECASTS")
print("🔮" * 35)

forecast_results = {}

for asset in focus_assets:
    print(f"\n{'█' * 70}")
    print(f"Processing: {asset}")
    print(f"{'█' * 70}")
    
    # Get models
    arima_model = fitted_models[asset]['best_model']
    garch_model = garch_models[asset]
    
    # Generate forecast
    forecast = forecast_arima_garch(
        arima_model=arima_model,
        garch_model=garch_model,
        series=log_returns_df[asset],
        asset_name=asset,
        horizon=30,  # 30-day forecast
        n_simulations=1000
    )
    
    forecast_results[asset] = forecast

print("\n" + "="*70)
print("✅ FORECASTING COMPLETE!")
print("="*70)

# Summary table
print("\n📊 FORECAST SUMMARY (30-day horizon):\n")

summary_data = []
for asset, forecast in forecast_results.items():
    current_price = final_prices_df[asset].iloc[-1]
    median_forecast = forecast['percentiles']['50%'][-1]
    lower_95 = forecast['percentiles']['5%'][-1]
    upper_95 = forecast['percentiles']['95%'][-1]
    
    expected_return = (median_forecast / current_price - 1) * 100
    
    summary_data.append({
        'Asset': asset,
        'Current Price': f'${current_price:.2f}',
        'Forecast (Median)': f'${median_forecast:.2f}',
        'Expected Return': f'{expected_return:.2f}%',
        '90% CI': f'[${lower_95:.2f}, ${upper_95:.2f}]',
        'Avg Volatility': f'{forecast["volatility_forecast"].mean()*100:.2f}%'
    })

summary_df = pd.DataFrame(summary_data)
print(summary_df.to_string(index=False))

print("\n" + "="*70)
print("🎓 KEY INSIGHTS:")
print("="*70)
print("✅ ARIMA captures mean return (often ≈ 0 for efficient markets)")
print("✅ GARCH captures time-varying volatility (risk management)")
print("✅ Monte Carlo combines both for realistic price paths")
print("✅ Wide confidence intervals = High uncertainty (typical in crypto!)")
print("\n💡 Next: Model evaluation & performance metrics!")





#**********666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666
# ============================================================================
# 📦 SAVE RESULTS TO FILES
# ============================================================================

print("\n💾 Saving all analysis results to files...")

# 1. Save stationarity summary
summary_df.to_csv("stationarity_summary.csv", index=False)

# 2. Save ARIMA order suggestions
suggestion_df.to_csv("arima_suggestions.csv", index=False)

# 3. Save full ARIMA model search results per asset
for asset, result in fitted_models.items():
    asset_name = asset.replace("-", "_")
    arima_results_df = result['results_df']
    arima_results_df.to_csv(f"arima_results_{asset_name}.csv", index=False)

# 4. Save fitted models as pickle for future use
import pickle
with open("fitted_arima_models.pkl", "wb") as f:
    pickle.dump(fitted_models, f)

print("✅ All results successfully saved!")
print("📁 Files created:")
print("   - stationarity_summary.csv")
print("   - arima_suggestions.csv")
print("   - arima_results_<asset>.csv")
print("   - fitted_arima_models.pkl")

# ============================================================================
# 💾 SAVE GARCH RESULTS
# ============================================================================

print("\n💾 Extracting & saving GARCH results...")

import pandas as pd
import pickle

garch_summary = []

for asset, fitted in garch_models.items():  
    params = fitted.params  # Contains ω, α, β etc.
    omega = params.get('omega', None)
    alpha = params.get('alpha[1]', None)  # Or 'alpha' depending on arch version
    beta = params.get('beta[1]', None)    # Or 'beta'
    
    # Persistence = α + β (volatility clustering level)
    persistence = (alpha + beta) if (alpha is not None and beta is not None) else None
    
    # Long-run variance: ω / (1 - α - β)
    long_run_var = (omega / (1 - alpha - beta)) if (persistence is not None and persistence < 1) else None
    
    garch_summary.append({
        "Asset": asset,
        "Omega": omega,
        "Alpha": alpha,
        "Beta": beta,
        "Persistence (Alpha+Beta)": persistence,
        "Long-Run Variance": long_run_var
    })

# Convert to DataFrame
garch_df = pd.DataFrame(garch_summary)

# Sort by persistence descending (more clustering first)
garch_df = garch_df.sort_values(by="Persistence (Alpha+Beta)", ascending=False)

# Save results
garch_df.to_csv("garch_results.csv", index=False)

# Save fitted models
with open("garch_fitted_models.pkl", "wb") as f:
    pickle.dump(garch_models, f)

print("✅ GARCH results saved!")
print("📁 Files created:")
print("   - garch_results.csv")
print("   - garch_fitted_models.pkl")

# ============================================================================
# 📄 EXPORT FULL ANALYSIS TO HTML REPORT
# ============================================================================

import os
import json
import html
from datetime import datetime
from textwrap import indent
import pandas as pd
import numpy as np
import pprint

report_filename = "analysis_report.html"
now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")

def safe_html_table(df, title=None):
    try:
        html_table = df.to_html(index=False, classes="dataframe", border=0, justify="left")
        if title:
            return f"<h3>{html.escape(title)}</h3>\n{html_table}"
        return html_table
    except Exception as e:
        return f"<pre>Could not render DataFrame: {e}</pre>"

def safe_pre(obj, title=None):
    text = ""
    try:
        if isinstance(obj, (pd.DataFrame, pd.Series)):
            text = obj.to_string()
        else:
            text = pprint.pformat(obj, width=140, compact=False)
    except Exception as e:
        text = f"Failed to pretty-print object: {e}"
    if title:
        return f"<h3>{html.escape(title)}</h3>\n<pre>{html.escape(text)}</pre>"
    return f"<pre>{html.escape(text)}</pre>"

# Build sections: try to include rich tables where possible, otherwise text dumps
sections = []
sections.append(f"<h1>Analysis Report</h1><p>Generated: {now}</p>")
sections.append("<p>This report aggregates the main DataFrames and summaries produced by the script.</p>")

# 1) Data overview (if available)
try:
    sections.append("<h2>Data Overview</h2>")
    if 'final_prices_df' in globals():
        sections.append(safe_html_table(
            pd.DataFrame({
                "Dataframe": ["final_prices_df", "returns_df", "log_returns_df"],
                "Shape": [str(final_prices_df.shape), str(returns_df.shape), str(log_returns_df.shape)]
            }),
            title="Loaded DataFrames & Shapes"
        ))
    else:
        sections.append(safe_pre("final_prices_df / returns_df / log_returns_df not found in globals()", title="Dataframes"))
except Exception as e:
    sections.append(safe_pre(str(e), title="Data Overview Error"))

# 2) Time-series summary (dates & assets)
try:
    ts_lines = []
    try:
        ts_lines.append(f"Date Range (prices): {final_prices_df.index.min()} to {final_prices_df.index.max()}")
        ts_lines.append(f"Total Days: {len(final_prices_df)}")
        ts_lines.append(f"Assets available: {', '.join(list(final_prices_df.columns))}")
    except Exception:
        ts_lines.append("final_prices_df not available or missing index/columns")
    if 'focus_assets' in globals():
        ts_lines.append(f"Focus assets: {', '.join(focus_assets)}")
    sections.append(safe_pre("\n".join(ts_lines), title="Time-series Summary"))
except Exception as e:
    sections.append(safe_pre(str(e), title="Time-series Summary Error"))

# 3) Stationarity results (table + raw dicts)
try:
    if 'summary_df' in globals():
        sections.append("<h2>Stationarity Test Summary</h2>")
        sections.append(safe_html_table(summary_df, title="Stationarity Summary (table)"))
    elif 'stationarity_results' in globals():
        # convert stationarity_results dict to DataFrame
        rows = []
        for k, v in stationarity_results.items():
            row = {
                "Series": k,
                "ADF p-value": v.get('adf_pvalue'),
                "ADF Stationary": v.get('adf_stationary'),
                "KPSS p-value": v.get('kpss_pvalue'),
                "KPSS Stationary": v.get('kpss_stationary'),
                "Conclusion": v.get('conclusion')
            }
            rows.append(row)
        df_st = pd.DataFrame(rows)
        sections.append(safe_html_table(df_st, title="Stationarity Results"))
    else:
        sections.append(safe_pre("No stationarity results found (summary_df / stationarity_results missing).", title="Stationarity"))
except Exception as e:
    sections.append(safe_pre(str(e), title="Stationarity Error"))

# 4) ARIMA suggestions & search results
try:
    if 'suggestion_df' in globals():
        sections.append("<h2>ARIMA Order Suggestions</h2>")
        sections.append(safe_html_table(suggestion_df if 'suggestion_df' in globals() else suggestion_df, title="Suggested ARIMA Orders"))
    if 'arima_suggestions' in globals():
        # pretty print dict of suggestions
        sections.append(safe_pre(arima_suggestions, title="ARIMA Suggestions (detailed dict)"))
    if 'fitted_models' in globals():
        # summary table for fitted_models (comparison_df or build from fitted_models)
        if 'comparison_df' in globals():
            sections.append("<h2>ARIMA Model Selection Summary</h2>")
            sections.append(safe_html_table(comparison_df, title="Model Comparison (AIC/BIC)"))
        else:
            rows = []
            for asset, info in fitted_models.items():
                order = info.get('best_order') if isinstance(info, dict) else None
                model = info.get('best_model') if isinstance(info, dict) else None
                rows.append({
                    "Asset": asset,
                    "Best Order": str(order),
                    "AIC": f"{model.aic:.3f}" if model is not None else None,
                    "BIC": f"{model.bic:.3f}" if model is not None else None
                })
            if rows:
                sections.append(safe_html_table(pd.DataFrame(rows), title="Fitted ARIMA Models Summary"))
    else:
        sections.append(safe_pre("No fitted ARIMA models found in memory.", title="ARIMA Models"))
except Exception as e:
    sections.append(safe_pre(str(e), title="ARIMA Export Error"))

# 5) Diagnostics summary
try:
    if 'summary_df' in globals() and 'diagnostic_results' in globals():
        # There may be two different summary_df names; safe approach: use diagnostic summary created earlier (summary_df overwritten?)
        # Use the diagnostic-summary we created toward the end if present (variable summary_df may be used earlier too)
        # Instead use summary created near diagnostics: summary_df variable name collides; we try diagnostic summary_df else build one
        diag_rows = []
        try:
            # If diagnostic_results dict exists, build table
            for asset, diag in diagnostic_results.items():
                diag_rows.append({
                    "Asset": asset,
                    "Model": f"ARIMA{fitted_models[asset]['best_order'] if asset in fitted_models else ''}",
                    "LB p-val": f"{diag.get('ljungbox_pvalue'):.3f}" if diag.get('ljungbox_pvalue') is not None else None,
                    "JB p-val": f"{diag.get('jb_pvalue'):.3f}" if diag.get('jb_pvalue') is not None else None,
                    "ARCH p-val": f"{diag.get('arch_pvalue'):.3f}" if diag.get('arch_pvalue') is not None else None,
                    "Kurtosis": f"{diag.get('kurtosis'):.3f}" if diag.get('kurtosis') is not None else None,
                    "Need GARCH?": ('YES' if diag.get('arch_pvalue') is not None and diag.get('arch_pvalue') < 0.05 else 'No')
                })
            if diag_rows:
                sections.append("<h2>Model Diagnostics Summary</h2>")
                sections.append(safe_html_table(pd.DataFrame(diag_rows), title="Diagnostics"))
        except Exception as e:
            sections.append(safe_pre(str(e), title="Diagnostics Build Error"))
    elif 'diagnostic_results' in globals():
        sections.append(safe_pre(diagnostic_results, title="Diagnostics (raw dict)"))
    else:
        sections.append(safe_pre("No diagnostic_results found.", title="Diagnostics"))
except Exception as e:
    sections.append(safe_pre(str(e), title="Diagnostics Error"))

# 6) GARCH summary and parameters
try:
    if 'garch_df' in globals():
        sections.append("<h2>GARCH Summary</h2>")
        sections.append(safe_html_table(garch_df, title="GARCH Results (table)"))
    elif 'garch_summary' in globals():
        # if only list-of-dicts exists
        sections.append(safe_html_table(pd.DataFrame(garch_summary), title="GARCH Results (from garch_summary variable)"))
    elif 'garch_models' in globals():
        # build summary from garch_models
        rows = []
        for asset, fitted in garch_models.items():
            try:
                params = fitted.params
                alpha = params.get('alpha[1]') if 'alpha[1]' in params else (params.get('alpha') if 'alpha' in params else None)
                beta = params.get('beta[1]') if 'beta[1]' in params else (params.get('beta') if 'beta' in params else None)
                omega = params.get('omega')
                persistence = (alpha + beta) if (alpha is not None and beta is not None) else None
                rows.append({
                    "Asset": asset,
                    "Omega": omega,
                    "Alpha": alpha,
                    "Beta": beta,
                    "Persistence": persistence
                })
            except Exception as e:
                rows.append({"Asset": asset, "Error": str(e)})
        if rows:
            sections.append(safe_html_table(pd.DataFrame(rows), title="GARCH Models Summary"))
    else:
        sections.append(safe_pre("No GARCH results found in memory.", title="GARCH"))
except Exception as e:
    sections.append(safe_pre(str(e), title="GARCH Error"))

# 7) Save key DataFrames as separate HTML fragments (optional) and provide links
artifacts = []
try:
    # Save key tables (if exist) to separate HTML for quick open
    for name, var in [
        ("stationarity_summary", globals().get('summary_df')),
        ("arima_suggestions", globals().get('suggestion_df') or globals().get('suggestion_df')),
        ("model_comparison", globals().get('comparison_df') or globals().get('comparison_df')),
        ("garch_results", globals().get('garch_df') or globals().get('garch_df'))
    ]:
        if var is not None:
            fname = f"{name}.html"
            try:
                open(fname, "w", encoding="utf-8").write(f"<html><body>{safe_html_table(var, title=name)}</body></html>")
                artifacts.append(fname)
            except Exception:
                # fallback: save as text
                open(fname, "w", encoding="utf-8").write(safe_pre(var, title=name))
                artifacts.append(fname)
except Exception:
    pass

# 8) Console-like raw output reconstruction (best-effort): include the main printed strings
console_blocks = []
try:
    # Add generic summaries printed in the script where available
    if 'stats_summary' in globals():
        console_blocks.append(safe_pre(stats_summary, title="Log Returns Statistics (stats_summary)"))
    if 'stationarity_results' in globals():
        console_blocks.append(safe_pre(stationarity_results, title="Stationarity Results (raw dict)"))
    if 'arima_suggestions' in globals():
        console_blocks.append(safe_pre(arima_suggestions, title="ACF/PACF ARIMA Suggestions (dict)"))
    if 'fitted_models' in globals():
        # produce a short textual summary for each fitted model
        fm_text = {}
        for asset, info in fitted_models.items():
            try:
                best = info.get('best_order') if isinstance(info, dict) else None
                aic = info['best_model'].aic if isinstance(info, dict) and info.get('best_model') is not None else None
                bic = info['best_model'].bic if isinstance(info, dict) and info.get('best_model') is not None else None
                fm_text[asset] = {"best_order": best, "AIC": aic, "BIC": bic}
            except Exception:
                fm_text[asset] = "Error extracting summary"
        console_blocks.append(safe_pre(fm_text, title="Fitted ARIMA Models (summary)"))
    if 'diagnostic_results' in globals():
        console_blocks.append(safe_pre(diagnostic_results, title="Diagnostics (raw dict)"))
    if 'garch_models' in globals():
        console_blocks.append(safe_pre({k: getattr(v, 'params', None) for k, v in garch_models.items()}, title="GARCH Params (per asset)"))
except Exception as e:
    console_blocks.append(safe_pre(str(e), title="Console reconstruction error"))

# Append console-like blocks to sections
sections.append("<h2>Console-like Outputs (reconstructed)</h2>")
sections.extend(console_blocks)

# Footer with artifact links
if artifacts:
    sections.append("<h2>Saved Artifacts</h2><ul>")
    for a in artifacts:
        sections.append(f'<li><a href="{a}" target="_blank">{a}</a></li>')
    sections.append("</ul>")

# Final assembly: add simple CSS
html_page = f"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Analysis Report</title>
<style>
body {{ font-family: Arial, Helvetica, sans-serif; margin: 24px; color: #222; background: #fafafa; }}
h1 {{ color: #0b5394; }}
h2 {{ color: #1155cc; border-bottom: 1px solid #ddd; padding-bottom:6px; }}
h3 {{ color: #333; }}
pre {{ background: #fff; border: 1px solid #e6e6e6; padding: 10px; overflow-x: auto; }}
table.dataframe {{ border-collapse: collapse; width: 100%; margin-bottom: 18px; }}
table.dataframe th {{ background: #f2f2f2; padding: 8px; text-align: left; }}
table.dataframe td {{ padding: 6px; border-bottom: 1px solid #eee; }}
a {{ color: #0b5394; }}
</style>
</head>
<body>
{''.join(sections)}
<hr/>
<p style="font-size:0.9em;color:#666">Report generated by analysis script — {now}</p>
</body>
</html>
"""

# Write file
with open(report_filename, "w", encoding="utf-8") as f:
    f.write(html_page)

print(f"\n✅ HTML report created: {report_filename}")
print("   - Άνοιξε με browser για πλήρη προβολή.")
if artifacts:
    print(f"   - Επιπλέον αποθηκευμένα αρχεία: {', '.join(artifacts)}")


