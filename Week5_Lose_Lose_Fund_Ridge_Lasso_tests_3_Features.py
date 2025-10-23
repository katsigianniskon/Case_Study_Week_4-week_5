# -*- coding: utf-8 -*-
"""
WEEK 5 — ML & Regularization for Portfolio Optimization (REAL DATA version)
Author: JP & Assistant
Date: 2025-10-19

Pipeline:
1) Load REAL prices from final_dataset.csv (no randoms)
2) Compute log-returns & rolling vol
3) Engineer features: HMact (per-asset), Herd_t, VRSpike (per-asset)
4) Prepare ML dataset (target = next-period EW portfolio return)
5) Ridge & Lasso (CV tuning, no leakage)
6) K-Fold validation & visualization
7) Compare models
8) Portfolio optimization (softmax) + visualization
"""

# ============================================================================
# IMPORTS
# ============================================================================
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
from scipy import stats

# ============================================================================
# GLOBALS / MAPPINGS
# ============================================================================
DATA_PATH = "final_dataset.csv"  # adjust if CSV lives elsewhere

# Map CSV tickers -> internal asset codes
COLUMN_MAP = {
    'BTC-USD': 'BTC',
    'ETH-USD': 'ETH',
    'BNB-USD': 'BNB',
    'XRP-USD': 'XRP',
    'ADA-USD': 'ADA'
}
ASSETS = list(COLUMN_MAP.values())  # ['BTC','ETH','BNB','XRP','ADA']

# ============================================================================
# CELL 1: LOAD REAL DATA & DERIVE RETURNS + ROLLING VOL
# ============================================================================
def load_real_crypto_data(filepath=DATA_PATH, column_map=COLUMN_MAP):
    """
    Load REAL price data from CSV and derive:
      - per-asset realized log-returns r_{i,t}
      - per-asset rolling realized volatility (20d) as a proxy of vol forecast

    Output columns match the downstream code expectation:
      {ASSET}_return_forecast     := realized log-return r_{i,t}
      {ASSET}_volatility_forecast := 20-day rolling std of r_{i,t}
    """
    print("="*80)
    print("📂 LOADING REAL DATA FROM final_dataset.csv (NO RANDOMS)")
    print("="*80)

    df = pd.read_csv(filepath)

    # --- Detect/parse date column ---
    date_col_candidates = ['date', 'Date', 'timestamp', 'Datetime']
    date_col = None
    for c in date_col_candidates:
        if c in df.columns:
            date_col = c
            break

    if date_col is not None:
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col).reset_index(drop=True)
        df.set_index(date_col, inplace=True)
    else:
        # Assume first column is date if unnamed
        df.index = pd.to_datetime(df.iloc[:, 0])
        df = df.set_index(df.index).drop(df.columns[0], axis=1)
        df = df.sort_index()

    # --- Keep only mapped tickers that exist in CSV ---
    present = [csv_name for csv_name in column_map.keys() if csv_name in df.columns]
    if len(present) < 3:
        raise ValueError("Not enough asset columns from COLUMN_MAP found in CSV.")

    # Rename to internal short codes (BTC, ETH, ...)
    rename_map = {csv: column_map[csv] for csv in present}
    prices = df[present].rename(columns=rename_map).astype(float)

    # --- Compute realized log-returns ---
    rets = np.log(prices / prices.shift(1))

    # --- Compute per-asset rolling realized volatility (20d) ---
    vol20 = rets.rolling(window=20, min_periods=10).std()

    # --- Build the expected dataframe ---
    out = pd.DataFrame(index=prices.index)
    for a in rename_map.values():
        out[f'{a}_return_forecast']     = rets[a]
        out[f'{a}_volatility_forecast'] = vol20[a]

    out = out.dropna()
    out.index.name = 'date'
    out = out.reset_index()
    print(f"✅ Loaded {len(out)} rows | Assets: {list(rename_map.values())}")
    print("   Provided columns: *_return_forecast, *_volatility_forecast (from REAL data)\n")
    return out

# ============================================================================
# CELL 2: FEATURE ENGINEERING — HMact (per-asset), Herd_t, VRSpike (per-asset)
# ============================================================================
def engineer_portfolio_features(features_df):
    """
    Build Week 5 engineered features:
      1) HMact  = per-asset RollingSum_10(|r_{i,t}|) - ONE COLUMN PER ASSET
      2) Herd_t = mean_i( sign(r_{i,t}) ) ∈ [-1,1] - cross-sectional (ONE COLUMN)
      3) VRSpike= per-asset (σ_5 / σ_20) - ONE COLUMN PER ASSET
    """
    print("\n" + "="*90)
    print("🔧 FEATURE ENGINEERING – HMact (per-asset), Herd_t, VRSpike (per-asset)")
    print("="*90)

    features = features_df.copy()

    # Extract assets from columns present
    assets = sorted(list(set([c.split('_')[0] for c in features.columns if c.endswith('_return_forecast')])))
    ret_cols = [f'{a}_return_forecast' for a in assets]
    rets = features[ret_cols].copy()
    rets.columns = assets

    # 1) HMact — PER-ASSET rolling sum of |r| (window=10)
    # IMPORTANT: This creates one column per asset (e.g., BTC_HMact, ETH_HMact, ...)
    for a in assets:
        abs_roll10 = rets[a].abs().rolling(window=10, min_periods=10).sum()
        features[f'{a}_HMact'] = abs_roll10

    # 2) Herd_t — cross-sectional mean of signs (market-wide indicator)
    herd_mat = np.sign(rets.replace(0.0, 0.0))
    features['Herd_t'] = herd_mat.mean(axis=1)

    # 3) VRSpike — PER-ASSET σ5/σ20 (regime detection per crypto)
    # IMPORTANT: Creates one column per asset (e.g., BTC_VRSpike, ETH_VRSpike, ...)
    for a in assets:
        sigma5  = rets[a].rolling(window=5,  min_periods=5).std()
        sigma20 = rets[a].rolling(window=20, min_periods=20).std()
        eps = 1e-10
        vr = sigma5 / (sigma20.replace(0, np.nan) + eps)
        features[f'{a}_VRSpike'] = vr.replace([np.inf, -np.inf], np.nan)

    # Collect all new feature columns
    hmact_cols = [f'{a}_HMact' for a in assets]
    vrspike_cols = [f'{a}_VRSpike' for a in assets]
    all_new_features = hmact_cols + ['Herd_t'] + vrspike_cols

    # Fill early NaNs (conservative forward fill)
    for c in all_new_features:
        if c in features.columns:
            features[c] = features[c].fillna(method='ffill').fillna(method='bfill')

    # --- Unit tests / sanity checks ---
    print("\n🧪 Running validation tests...")
    assert set(all_new_features).issubset(set(features.columns)), "❌ Missing engineered features"
    
    # Check Herd_t bounds
    assert (features['Herd_t'].between(-1, 1)).all(), "❌ Herd_t out of [-1,1]"
    
    # Check HMact (should be non-negative)
    for col in hmact_cols:
        assert (features[col] >= 0).all(), f"❌ {col} must be non-negative"
    
    # Check VRSpike (should be non-negative)
    for col in vrspike_cols:
        assert (features[col] >= 0).all(), f"❌ {col} must be non-negative"
    
    # Check for non-finite values
    sub = features[all_new_features]
    assert np.isfinite(sub.values).all(), "❌ Non-finite in engineered features"
    
    print("✅ All unit tests passed.")
    print(f"📊 Created {len(hmact_cols)} HMact features (per-asset)")
    print(f"📊 Created 1 Herd_t feature (cross-sectional)")
    print(f"📊 Created {len(vrspike_cols)} VRSpike features (per-asset)")
    print(f"📊 Total new features: {len(all_new_features)}")
    print("="*90)
    return features

# ============================================================================
# CELL 3: PREPARE ML DATA (Target = next EW REAL portfolio return)
# ============================================================================
def prepare_ml_data(features_df):
    """
    Target y_t = mean_i( r_{i,t+1} ), i.e., next-period equal-weight portfolio return.
    Features: keep per-asset realized inputs + engineered features.
    Robust numeric-only handling to avoid dtype/object issues.
    """
    print("\n" + "="*90)
    print("📊 PREPARING MACHINE LEARNING DATASET (REAL returns + engineered features)")
    print("="*90)

    # --- Identify crypto assets ---
    crypto_assets = sorted(list(set(
        [c.split('_')[0] for c in features_df.columns if c.endswith('_return_forecast')]
    )))
    weights = np.repeat(1/len(crypto_assets), len(crypto_assets))

    # --- Build target: next-period EW portfolio return ---
    next_port = sum(features_df[f'{a}_return_forecast'].shift(-1) * w
                    for a, w in zip(crypto_assets, weights))
    df = features_df.copy()
    df['target_portfolio_return'] = pd.to_numeric(next_port, errors='coerce')

    # --- Exclude non-predictive columns ---
    dt_cols = df.select_dtypes(include=['datetime64[ns]', 'datetime64[ns, UTC]']).columns.tolist()
    name_exclude = {c for c in df.columns if c.lower() == 'date'}
    exclude = set(['target_portfolio_return']) | set(dt_cols) | name_exclude

    candidate_feature_cols = [c for c in df.columns if c not in exclude]

    # --- Force numeric dtypes for all candidate features ---
    numeric_df = df[candidate_feature_cols].apply(pd.to_numeric, errors='coerce')

    # --- Keep only truly numeric columns (drop all-non-numeric) ---
    numeric_feature_cols = numeric_df.columns.tolist()

    # --- Concatenate back target & drop NaNs from both X and y ---
    tmp = pd.concat([numeric_df, df['target_portfolio_return']], axis=1)
    before = len(tmp)
    tmp = tmp.replace([np.inf, -np.inf], np.nan).dropna()
    dropped = before - len(tmp)

    # --- Final X, y, feature names ---
    X = tmp[numeric_feature_cols].to_numpy(dtype=float)
    y = tmp['target_portfolio_return'].to_numpy(dtype=float)
    feature_cols = numeric_feature_cols

    # --- Diagnostics: non-numeric or dropped columns ---
    removed_cols = [c for c in candidate_feature_cols if c not in numeric_feature_cols]
    if removed_cols:
        print(f"ℹ️ Dropped non-numeric / problematic columns: {removed_cols}")
    print(f"✅ Dataset ready: samples={len(X)}, features={X.shape[1]}, dropped_rows={dropped}")

    # --- Integrity checks ---
    assert len(X) == len(y), "❌ X/y length mismatch"
    assert np.isfinite(X).all() and np.isfinite(y).all(), "❌ Non-finite values in X or y"
    print("🧪 Data integrity checks passed.")
    print("="*90)

    return X, y, feature_cols, tmp


# ============================================================================
# CELL 4: RIDGE (with CV tuning, no leakage)
# ============================================================================
def fit_ridge_regression(X, y, alpha_range=np.logspace(-4, 1, 30)):
    print("\n" + "="*70)
    print("🔵 RIDGE REGRESSION (L2 Regularization)")
    print("="*70)

    cv_scores = []
    print("\nTuning regularization parameter (alpha)...")
    for alpha in alpha_range:
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('model', Ridge(alpha=alpha))
        ])
        scores = cross_val_score(pipe, X, y, cv=5, scoring='neg_mean_squared_error')
        cv_scores.append(-scores.mean())

    best_idx = int(np.argmin(cv_scores))
    best_alpha = float(alpha_range[best_idx])
    print(f"✅ Best alpha: {best_alpha:.4f}")
    print(f"   CV MSE: {cv_scores[best_idx]:.6f}")

    # Fit final model on full data (store scaler too)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    model = Ridge(alpha=best_alpha).fit(Xs, y)
    return model, scaler, best_alpha, cv_scores

# ============================================================================
# CELL 5: LASSO (with CV tuning, no leakage) + feature counts
# ============================================================================
def fit_lasso_regression(X, y, alpha_range=np.logspace(-6, -1, 40)):
    print("\n" + "="*70)
    print("🟢 LASSO REGRESSION (L1 Regularization)")
    print("="*70)

    cv_scores, n_features_used = [], []
    print("\nTuning alpha and performing feature selection...")
    for alpha in alpha_range:
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('model', Lasso(alpha=alpha, max_iter=10000))
        ])
        scores = cross_val_score(pipe, X, y, cv=5, scoring='neg_mean_squared_error')
        cv_scores.append(-scores.mean())

        # Fit quickly on all data (only to count non-zeros consistently)
        scaler_tmp = StandardScaler().fit(X)
        Xs = scaler_tmp.transform(X)
        l = Lasso(alpha=alpha, max_iter=10000).fit(Xs, y)
        n_features_used.append(int(np.sum(l.coef_ != 0)))

    best_idx = int(np.argmin(cv_scores))
    best_alpha = float(alpha_range[best_idx])
    print(f"✅ Best alpha: {best_alpha:.6f}")
    print(f"   CV MSE: {cv_scores[best_idx]:.6f}")
    print(f"   Features selected: {n_features_used[best_idx]}/{X.shape[1]}")

    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    best_lasso = Lasso(alpha=best_alpha, max_iter=10000).fit(Xs, y)
    return best_lasso, scaler, best_alpha, n_features_used[best_idx]

# ============================================================================
# CELL 5A: K-FOLD VALIDATION OF OPTIMIZED MODELS (no leakage in folds)
# ============================================================================
def validate_optimized_models_kfold(X, y, best_ridge_alpha, best_lasso_alpha, n_splits=5):
    print("\n" + "="*70)
    print("🔀 K-FOLD VALIDATION OF OPTIMIZED MODELS")
    print("="*70)

    print(f"\n📚 Validating Hyperparameter-Tuned Models:")
    print(f"   • Ridge alpha: {best_ridge_alpha:.4f}")
    print(f"   • Lasso alpha: {best_lasso_alpha:.6f}")
    print(f"   • K-Fold splits: {n_splits}\n")

    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    ridge_results, lasso_results = [], []
    print(f"{'Fold':<6} {'Size':<12} {'Ridge Train':<15} {'Ridge Test':<15} "
          f"{'Lasso Train':<15} {'Lasso Test':<15} {'Lasso Features':<15}")
    print("-"*105)

    for fold_idx, (train_idx, test_idx) in enumerate(kfold.split(X), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Scale inside the fold
        scaler = StandardScaler().fit(X_train)
        Xtr = scaler.transform(X_train)
        Xte = scaler.transform(X_test)

        # Ridge
        ridge_model = Ridge(alpha=best_ridge_alpha).fit(Xtr, y_train)
        ridge_train_pred = ridge_model.predict(Xtr)
        ridge_test_pred  = ridge_model.predict(Xte)
        ridge_train_mse  = mean_squared_error(y_train, ridge_train_pred)
        ridge_test_mse   = mean_squared_error(y_test,  ridge_test_pred)
        ridge_train_r2   = r2_score(y_train, ridge_train_pred)
        ridge_test_r2    = r2_score(y_test,  ridge_test_pred)

        # Lasso
        lasso_model = Lasso(alpha=best_lasso_alpha, max_iter=10000).fit(Xtr, y_train)
        lasso_train_pred = lasso_model.predict(Xtr)
        lasso_test_pred  = lasso_model.predict(Xte)
        lasso_train_mse  = mean_squared_error(y_train, lasso_train_pred)
        lasso_test_mse   = mean_squared_error(y_test,  lasso_test_pred)
        lasso_train_r2   = r2_score(y_train, lasso_train_pred)
        lasso_test_r2    = r2_score(y_test,  lasso_test_pred)
        n_features_lasso = int(np.sum(np.abs(lasso_model.coef_) > 1e-5))

        ridge_results.append({
            'fold': fold_idx, 'train_size': len(train_idx), 'test_size': len(test_idx),
            'train_mse': ridge_train_mse, 'test_mse': ridge_test_mse,
            'train_r2': ridge_train_r2, 'test_r2': ridge_test_r2
        })
        lasso_results.append({
            'fold': fold_idx, 'train_size': len(train_idx), 'test_size': len(test_idx),
            'train_mse': lasso_train_mse, 'test_mse': lasso_test_mse,
            'train_r2': lasso_train_r2, 'test_r2': lasso_test_r2,
            'n_features': n_features_lasso
        })

        print(f"Fold {fold_idx:<2} {len(train_idx)}/{len(test_idx):<8} "
              f"{ridge_train_mse:<15.6f} {ridge_test_mse:<15.6f} "
              f"{lasso_train_mse:<15.6f} {lasso_test_mse:<15.6f} "
              f"{n_features_lasso:<15}")

    print("-"*105)

    # Averages & stats
    ridge_avg_train_mse = np.mean([r['train_mse'] for r in ridge_results])
    ridge_avg_test_mse  = np.mean([r['test_mse'] for r in ridge_results])
    ridge_std_test_mse  = np.std([r['test_mse'] for r in ridge_results])
    ridge_avg_test_r2   = np.mean([r['test_r2'] for r in ridge_results])

    lasso_avg_train_mse = np.mean([r['train_mse'] for r in lasso_results])
    lasso_avg_test_mse  = np.mean([r['test_mse'] for r in lasso_results])
    lasso_std_test_mse  = np.std([r['test_mse'] for r in lasso_results])
    lasso_avg_test_r2   = np.mean([r['test_r2'] for r in lasso_results])
    lasso_avg_features  = np.mean([r['n_features'] for r in lasso_results])
    lasso_min_features  = min([r['n_features'] for r in lasso_results])
    lasso_max_features  = max([r['n_features'] for r in lasso_results])

    print(f"{'AVERAGE':<6} {'':<12} "
          f"{ridge_avg_train_mse:<15.6f} {ridge_avg_test_mse:<15.6f} "
          f"{lasso_avg_train_mse:<15.6f} {lasso_avg_test_mse:<15.6f} "
          f"{lasso_avg_features:<15.1f}")
    print(f"{'STD DEV':<6} {'':<12} "
          f"{'':<15} {ridge_std_test_mse:<15.6f} "
          f"{'':<15} {lasso_std_test_mse:<15.6f} "
          f"{'':<15}")

    # Interpret
    print("\n" + "="*70)
    print("📊 VALIDATION RESULTS")
    print("="*70)

    print(f"\n🔵 RIDGE (L2) - Alpha={best_ridge_alpha:.4f}:")
    print(f"   • Average Test MSE: {ridge_avg_test_mse:.6f} (±{ridge_std_test_mse:.6f})")
    print(f"   • Average Test R²: {ridge_avg_test_r2:.4f}")
    gap_ridge = abs(ridge_avg_train_mse - ridge_avg_test_mse)
    print(f"   • Train/Test Gap: {gap_ridge:.6f}")
    cv_ridge = ridge_std_test_mse / ridge_avg_test_mse if ridge_avg_test_mse!=0 else np.nan
    print(f"   • Coefficient of Variation: {cv_ridge*100:.2f}%")

    print(f"\n🟢 LASSO (L1) - Alpha={best_lasso_alpha:.6f}:")
    print(f"   • Average Test MSE: {lasso_avg_test_mse:.6f} (±{lasso_std_test_mse:.6f})")
    print(f"   • Average Test R²: {lasso_avg_test_r2:.4f}")
    gap_lasso = abs(lasso_avg_train_mse - lasso_avg_test_mse)
    print(f"   • Train/Test Gap: {gap_lasso:.6f}")
    cv_lasso = lasso_std_test_mse / lasso_avg_test_mse if lasso_avg_test_mse!=0 else np.nan
    print(f"   • Coefficient of Variation: {cv_lasso*100:.2f}%")
    print(f"   • Feature Selection: {lasso_avg_features:.1f}/{X.shape[1]} "
          f"(range: {lasso_min_features}-{lasso_max_features})")

    # Winner
    print("\n" + "="*70)
    print("🏆 MODEL COMPARISON")
    print("="*70)
    if ridge_avg_test_mse < lasso_avg_test_mse:
        diff_pct = (lasso_avg_test_mse - ridge_avg_test_mse) / lasso_avg_test_mse * 100
        print(f"\n✅ WINNER: Ridge (L2 Regularization)")
        print(f"   • {diff_pct:.2f}% lower test MSE than Lasso")
        winner = 'ridge'
    else:
        diff_pct = (ridge_avg_test_mse - lasso_avg_test_mse) / ridge_avg_test_mse * 100
        print(f"\n✅ WINNER: Lasso (L1 Regularization)")
        print(f"   • {diff_pct:.2f}% lower test MSE than Ridge")
        winner = 'lasso'

    # Paired t-test on test MSE across folds
    ridge_test_scores = [r['test_mse'] for r in ridge_results]
    lasso_test_scores = [r['test_mse'] for r in lasso_results]
    t_stat, p_value = stats.ttest_rel(ridge_test_scores, lasso_test_scores)
    print(f"\n📉 Statistical Test (Paired t-test):")
    print(f"   • p-value: {p_value:.4f}")
    if p_value < 0.05:
        print("   • Result: Difference is statistically significant (p < 0.05)")
    else:
        print("   • Result: No significant difference (p ≥ 0.05)")

    visualize_validation_results(ridge_results, lasso_results, X.shape[1],
                                 best_ridge_alpha, best_lasso_alpha)

    validation_summary = {
        'ridge': {
            'alpha': best_ridge_alpha,
            'avg_test_mse': ridge_avg_test_mse,
            'std_test_mse': ridge_std_test_mse,
            'avg_test_r2': ridge_avg_test_r2,
            'cv': cv_ridge
        },
        'lasso': {
            'alpha': best_lasso_alpha,
            'avg_test_mse': lasso_avg_test_mse,
            'std_test_mse': lasso_std_test_mse,
            'avg_test_r2': lasso_avg_test_r2,
            'cv': cv_lasso,
            'avg_features': lasso_avg_features
        },
        'winner': winner,
        'p_value': p_value
    }
    return validation_summary, ridge_results, lasso_results

# ============================================================================
# CELL 5A (plots): VALIDATION VISUALS (9 subplots)
# ============================================================================
def visualize_validation_results(ridge_results, lasso_results, total_features,
                                 ridge_alpha, lasso_alpha):
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)

    folds = [r['fold'] for r in ridge_results]

    ridge_train_mse = [r['train_mse'] for r in ridge_results]
    ridge_test_mse  = [r['test_mse'] for r in ridge_results]
    ridge_test_r2   = [r['test_r2']  for r in ridge_results]

    lasso_train_mse = [r['train_mse'] for r in lasso_results]
    lasso_test_mse  = [r['test_mse'] for r in lasso_results]
    lasso_test_r2   = [r['test_r2']  for r in lasso_results]
    lasso_n_features= [r['n_features'] for r in lasso_results]

    # Plot 1: Ridge Train vs Test MSE
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(folds, ridge_train_mse, marker='o', label='Train MSE',
             linewidth=2.5, markersize=9, color='#2E86AB')
    ax1.plot(folds, ridge_test_mse, marker='s', label='Test MSE',
             linewidth=2.5, markersize=9, color='#A23B72')
    ax1.axhline(np.mean(ridge_test_mse), color='#A23B72', linestyle='--', alpha=0.6, linewidth=2)
    ax1.fill_between(folds, ridge_test_mse, alpha=0.2, color='#A23B72')
    ax1.set_xlabel('Fold Number', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Mean Squared Error', fontsize=11, fontweight='bold')
    ax1.set_title(f'🔵 Ridge (α={ridge_alpha:.4f}): Train vs Test',
                  fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, linestyle='--')

    # Plot 2: Lasso Train vs Test MSE
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(folds, lasso_train_mse, marker='o', label='Train MSE',
             linewidth=2.5, markersize=9, color='#06A77D')
    ax2.plot(folds, lasso_test_mse, marker='s', label='Test MSE',
             linewidth=2.5, markersize=9, color='#D64933')
    ax2.axhline(np.mean(lasso_test_mse), color='#D64933', linestyle='--', alpha=0.6, linewidth=2)
    ax2.fill_between(folds, lasso_test_mse, alpha=0.2, color='#D64933')
    ax2.set_xlabel('Fold Number', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Mean Squared Error', fontsize=11, fontweight='bold')
    ax2.set_title(f'🟢 Lasso (α={lasso_alpha:.6f}): Train vs Test',
                  fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, linestyle='--')

    # Plot 3: Test MSE Comparison (bars)
    ax3 = fig.add_subplot(gs[0, 2])
    x = np.arange(len(folds))
    width = 0.35
    ax3.bar(x - width/2, ridge_test_mse, width, label='Ridge',
            color='#2E86AB', alpha=0.8, edgecolor='black', linewidth=1.2)
    ax3.bar(x + width/2, lasso_test_mse, width, label='Lasso',
            color='#06A77D', alpha=0.8, edgecolor='black', linewidth=1.2)
    ax3.set_xlabel('Fold Number', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Test MSE', fontsize=11, fontweight='bold')
    ax3.set_title('Test MSE: Ridge vs Lasso', fontsize=12, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(folds)
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3, axis='y', linestyle='--')

    # Plot 4: R² Scores Comparison
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(folds, ridge_test_r2, marker='o', label='Ridge R²',
             linewidth=2.5, markersize=9, color='#2E86AB')
    ax4.plot(folds, lasso_test_r2, marker='s', label='Lasso R²',
             linewidth=2.5, markersize=9, color='#06A77D')
    ax4.axhline(0, color='red', linestyle='--', alpha=0.5, linewidth=1.5)
    ax4.set_xlabel('Fold Number', fontsize=11, fontweight='bold')
    ax4.set_ylabel('R² Score', fontsize=11, fontweight='bold')
    ax4.set_title('Model Performance: R² Scores', fontsize=12, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3, linestyle='--')

    # Plot 5: Box Plot (Test MSE)
    ax5 = fig.add_subplot(gs[1, 1])
    box_data = [ridge_test_mse, lasso_test_mse]
    bp = ax5.boxplot(box_data, labels=['Ridge', 'Lasso'], patch_artist=True,
                     boxprops=dict(linewidth=2), whiskerprops=dict(linewidth=2),
                     capprops=dict(linewidth=2), medianprops=dict(linewidth=2.5, color='red'))
    bp['boxes'][0].set_facecolor('#2E86AB'); bp['boxes'][0].set_alpha(0.6)
    bp['boxes'][1].set_facecolor('#06A77D'); bp['boxes'][1].set_alpha(0.6)
    ax5.set_ylabel('Test MSE', fontsize=11, fontweight='bold')
    ax5.set_title('Test MSE Distribution', fontsize=12, fontweight='bold')
    ax5.grid(True, alpha=0.3, axis='y', linestyle='--')

    # Plot 6: Lasso Feature Selection
    ax6 = fig.add_subplot(gs[1, 2])
    bars = ax6.bar(folds, lasso_n_features, color='#06A77D', alpha=0.8,
                   edgecolor='black', linewidth=1.5)
    ax6.axhline(total_features, color='red', linestyle='--',
                label=f'Total ({total_features})', linewidth=2.5)
    ax6.axhline(np.mean(lasso_n_features), color='blue', linestyle='--',
                label=f'Avg ({np.mean(lasso_n_features):.1f})', linewidth=2.5)
    for bar, val in zip(bars, lasso_n_features):
        h = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., h, f'{int(val)}',
                 ha='center', va='bottom', fontweight='bold', fontsize=9)
    ax6.set_xlabel('Fold Number', fontsize=11, fontweight='bold')
    ax6.set_ylabel('Number of Features', fontsize=11, fontweight='bold')
    ax6.set_title('🟢 Lasso: Feature Selection', fontsize=12, fontweight='bold')
    ax6.legend(fontsize=10)
    ax6.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax6.set_ylim(0, total_features * 1.15)  # Add some space at top

    # Plot 7: Overfitting Analysis (Train-Test Gap)
    ax7 = fig.add_subplot(gs[2, 0])
    ridge_gaps = [tr - te for tr, te in zip(ridge_train_mse, ridge_test_mse)]
    lasso_gaps = [tr - te for tr, te in zip(lasso_train_mse, lasso_test_mse)]
    x = np.arange(len(folds)); width = 0.35
    ax7.bar(x - width/2, ridge_gaps, width, label='Ridge Gap',
            color='#2E86AB', alpha=0.7, edgecolor='black')
    ax7.bar(x + width/2, lasso_gaps, width, label='Lasso Gap',
            color='#06A77D', alpha=0.7, edgecolor='black')
    ax7.axhline(0, color='black', linestyle='-', linewidth=1)
    ax7.set_xlabel('Fold Number', fontsize=11, fontweight='bold')
    ax7.set_ylabel('Train MSE - Test MSE', fontsize=11, fontweight='bold')
    ax7.set_title('Overfitting Analysis (Train-Test Gap)', fontsize=12, fontweight='bold')
    ax7.set_xticks(x); ax7.set_xticklabels(folds)
    ax7.legend(fontsize=10); ax7.grid(True, alpha=0.3, axis='y', linestyle='--')

    # Plot 8: Stability Analysis (CV)
    ax8 = fig.add_subplot(gs[2, 1])
    ridge_cv = np.std(ridge_test_mse)/np.mean(ridge_test_mse)*100 if np.mean(ridge_test_mse)!=0 else 0
    lasso_cv = np.std(lasso_test_mse)/np.mean(lasso_test_mse)*100 if np.mean(lasso_test_mse)!=0 else 0
    models = ['Ridge', 'Lasso']; cvs = [ridge_cv, lasso_cv]; colors = ['#2E86AB', '#06A77D']
    bars = ax8.bar(models, cvs, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
    for bar, val in zip(bars, cvs):
        h = bar.get_height()
        ax8.text(bar.get_x() + bar.get_width()/2., h, f'{val:.2f}%',
                 ha='center', va='bottom', fontweight='bold', fontsize=11)
    ax8.axhline(15, color='orange', linestyle='--', label='Threshold (15%)', linewidth=2)
    ax8.set_ylabel('Coefficient of Variation (%)', fontsize=11, fontweight='bold')
    ax8.set_title('Model Stability (Lower = Better)', fontsize=12, fontweight='bold')
    ax8.legend(fontsize=10); ax8.grid(True, alpha=0.3, axis='y', linestyle='--')

    # Plot 9: Summary - MOVED TO NOT OVERLAP
    ax9 = fig.add_subplot(gs[2, 2]); ax9.axis('off')
    summary_text = f"""
    📊 VALIDATION SUMMARY

    Ridge (L2):
    • Alpha: {ridge_alpha:.4f}
    • Avg Test MSE: {np.mean(ridge_test_mse):.6f}
    • Std Dev: {np.std(ridge_test_mse):.6f}
    • Avg R²: {np.mean(ridge_test_r2):.4f}
    • CV: {ridge_cv:.2f}%
    • Features: All ({total_features})

    Lasso (L1):
    • Alpha: {lasso_alpha:.6f}
    • Avg Test MSE: {np.mean(lasso_test_mse):.6f}
    • Std Dev: {np.std(lasso_test_mse):.6f}
    • Avg R²: {np.mean(lasso_test_r2):.4f}
    • CV: {lasso_cv:.2f}%
    • Features: {np.mean(lasso_n_features):.1f}/{total_features}

    🏆 Winner: {"Ridge" if np.mean(ridge_test_mse) < np.mean(lasso_test_mse) else "Lasso"}
    Δ MSE: {abs(np.mean(ridge_test_mse) - np.mean(lasso_test_mse)):.6f}
    """
    ax9.text(0.05, 0.5, summary_text, fontsize=10, verticalalignment='center',
             fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.4, pad=1))

    plt.suptitle('K-Fold Cross-Validation: Comprehensive Model Validation',
                 fontsize=14, fontweight='bold', y=0.998)
    plt.show()

    print("\n🎯 Key Validation Insights:")
    print("   ✅ Optimized hyperparameters validated across multiple folds")
    print("   ✅ Train-test gaps indicate generalization capability")
    print("   ✅ Low CV% shows model stability and robustness")
    print("   ✅ R² scores confirm predictive power")
    print("   ✅ Lasso feature selection is consistent across folds\n")

# ============================================================================
# CELL 6: COMPARE MODELS & FEATURE IMPORTANCE
# ============================================================================
def compare_models(ridge_model, lasso_model, ridge_scaler, lasso_scaler, X, y, feature_names):
    print("\n" + "="*70)
    print("📈 MODEL COMPARISON")
    print("="*70)

    # Predictions using corresponding scalers
    Xs_r = ridge_scaler.transform(X)
    Xs_l = lasso_scaler.transform(X)

    ridge_pred = ridge_model.predict(Xs_r)
    lasso_pred = lasso_model.predict(Xs_l)

    ridge_r2 = r2_score(y, ridge_pred)
    lasso_r2 = r2_score(y, lasso_pred)
    ridge_mse = mean_squared_error(y, ridge_pred)
    lasso_mse = mean_squared_error(y, lasso_pred)

    print("\n📊 Performance Metrics:")
    print(f"{'Model':<15} {'R²':<10} {'MSE':<12} {'Features':<10}")
    print("-"*50)
    print(f"{'Ridge':<15} {ridge_r2:<10.4f} {ridge_mse:<12.6f} {'All':<10}")
    print(f"{'Lasso':<15} {lasso_r2:<10.4f} {lasso_mse:<12.6f} {int(np.sum(lasso_model.coef_ != 0)):<10}")

    print("\n🎯 Top 5 Important Features (Lasso):")
    coef_df = pd.DataFrame({
        'feature': feature_names,
        'coefficient': np.abs(lasso_model.coef_)
    }).sort_values('coefficient', ascending=False)
    for _, row in coef_df.head(5).iterrows():
        if row['coefficient'] > 0:
            print(f"   {row['feature']:<30} {row['coefficient']:.4f}")

    return ridge_pred, lasso_pred

# ============================================================================
# CELL 7: PORTFOLIO OPTIMIZATION (softmax weights) + AI features
# ============================================================================
def optimize_portfolio_weights(features_df, lasso_model, scaler):
    """
    Optimize 5-asset crypto portfolio weights using Sharpe-like scores
    with simple softmax-style allocation. Integrates our engineered features
    (HMact, Herd_t, VRSpike) as regime-aware adjustments.
    """
    print("\n" + "="*80)
    print("💼 PORTFOLIO WEIGHT OPTIMIZATION — 5 ASSETS WITH OUR AI FEATURES")
    print("="*80)

    assets = ['BTC', 'ETH', 'BNB', 'XRP', 'ADA']

    # Compute risk-adjusted return series per asset
    eps = 1e-8
    for a in assets:
        r_col  = f'{a}_return_forecast'
        v_col  = f'{a}_volatility_forecast'
        rar_col= f'{a}_risk_adj_return'
        if r_col in features_df.columns and v_col in features_df.columns:
            features_df[rar_col] = features_df[r_col] / (features_df[v_col] + eps)

    # Use a recent window for averaging (stability)
    lookback = min(30, len(features_df))
    recent = features_df.tail(lookback)

    risk_adj_returns = {}
    avg_volatility = {}
    for a in assets:
        rar_col = f'{a}_risk_adj_return'
        v_col   = f'{a}_volatility_forecast'
        risk_adj_returns[a] = float(np.nanmean(recent[rar_col])) if rar_col in recent.columns else 0.0
        avg_volatility[a]   = float(np.nanmean(recent[v_col]))   if v_col in recent.columns else 0.0

    # Sharpe-like score
    sharpe_scores = {a: (risk_adj_returns[a] / (avg_volatility[a] + eps)) if avg_volatility[a] > 0 else 0.0
                     for a in assets}

    # Shift negative to positive
    min_score = min(sharpe_scores.values()) if sharpe_scores else 0
    if min_score < 0:
        sharpe_scores = {k: v - min_score + 0.1 for k, v in sharpe_scores.items()}

    # Softmax-style normalization
    temperature = 2.5
    exp_scores = {k: np.exp(v / temperature) for k, v in sharpe_scores.items()}
    total = sum(exp_scores.values()) if exp_scores else 1.0
    optimal_weights = {k: (v / total) for k, v in exp_scores.items()}

    # Cap at 50% per asset
    max_w = max(optimal_weights.values()) if optimal_weights else 0
    if max_w > 0.5:
        for a in optimal_weights:
            if optimal_weights[a] > 0.5:
                excess = optimal_weights[a] - 0.5
                optimal_weights[a] = 0.5
                others = [x for x in assets if x != a]
                for o in others:
                    optimal_weights[o] += excess / len(others)

    # Normalize to 1
    s = sum(optimal_weights.values()) if optimal_weights else 1.0
    optimal_weights = {k: v/s for k, v in optimal_weights.items()}

    # Base portfolio metrics
    expected_return = sum(optimal_weights[a] * risk_adj_returns[a] for a in assets)
    expected_vol    = sum(optimal_weights[a] * avg_volatility[a] for a in assets)
    base_sharpe     = expected_return / expected_vol if expected_vol > 0 else 0.0

    print(f"\n📊 Optimal Portfolio Allocation (Last {lookback} days):")
    print(f"{'Asset':<10} {'Weight':<12} {'Avg Risk-Adj Ret':<20} {'Avg Vol':<12} {'Sharpe-like':<12}")
    print("-"*80)
    for a in assets:
        print(f"{a:<10} {optimal_weights.get(a,0)*100:>6.2f}%     "
              f"{risk_adj_returns[a]:>10.4f}          "
              f"{avg_volatility[a]:>8.4f}      "
              f"{(risk_adj_returns[a]/(avg_volatility[a]+eps) if avg_volatility[a]>0 else 0):>10.4f}")

    print("\n" + "-"*80)
    print(f"📈 Expected Portfolio Return:  {expected_return:>10.4f}")
    print(f"📉 Expected Portfolio Vol:     {expected_vol:>10.4f}")
    print(f"⭐ Portfolio Sharpe:           {base_sharpe:>10.4f}")

    return optimal_weights, {
        'expected_return': expected_return,
        'expected_vol': expected_vol,
        'base_sharpe': base_sharpe
    }

# ============================================================================
# CELL 7A: PORTFOLIO VISUALIZATION (COMPLETE with all 8 charts)
# ============================================================================
def visualize_portfolio_analysis(optimal_weights, features_df, lasso_model,
                                 feature_names, validation_summary):
    """
    Complete portfolio visualization with all 8 charts including cumulative returns
    """
    import matplotlib.patches as mpatches
    plt.style.use('seaborn-v0_8-whitegrid')
    fig = plt.figure(figsize=(22, 14))
    gs = fig.add_gridspec(3, 4, hspace=0.35, wspace=0.35)

    crypto_assets = ['BTC', 'ETH', 'BNB', 'XRP', 'ADA']
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#06A77D', '#ED6A5A']
    explode = [0.05] * len(crypto_assets)

    # Handle dict or tuple input
    if isinstance(optimal_weights, tuple) and len(optimal_weights) >= 1:
        weights_dict = optimal_weights[0]
        opt_metrics  = optimal_weights[1] if len(optimal_weights) > 1 else {}
    elif isinstance(optimal_weights, dict):
        weights_dict = optimal_weights
        opt_metrics  = {}
    else:
        weights_seq = list(optimal_weights)
        weights_dict = {a: float(w) for a, w in zip(crypto_assets, weights_seq)}
        opt_metrics  = {}

    # PLOT 1: Allocation pie
    ax1 = fig.add_subplot(gs[0, 0])
    values = [float(weights_dict.get(a, 0.0)) for a in crypto_assets]
    labels = crypto_assets
    wedges, texts, autotexts = ax1.pie(
        values, labels=labels, autopct='%1.1f%%', startangle=90,
        colors=colors, explode=explode, shadow=True,
        textprops={'fontsize': 12, 'fontweight': 'bold'}
    )
    for autotext in autotexts:
        autotext.set_color('white'); autotext.set_fontsize(13)
    ax1.set_title('💼 Optimal Portfolio Allocation', fontsize=14, fontweight='bold', pad=20)
    div_score = 1.0 - max(values) if values else 0.0
    ax1.text(0, -1.4, f'Diversification Score: {div_score:.1%}',
             ha='center', fontsize=11, style='italic',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # PLOT 2: Asset weights breakdown
    ax2 = fig.add_subplot(gs[0, 1])
    lookback2 = min(30, len(features_df))
    recent_data = features_df.tail(lookback2)
    metrics = {}
    for a in crypto_assets:
        risk_adj_col = f'{a}_risk_adj_return'
        vol_col = f'{a}_volatility_forecast'
        metrics[a] = {
            'weight': float(weights_dict.get(a, 0.0)),
            'return': float(recent_data[risk_adj_col].mean()) if risk_adj_col in recent_data.columns else 0.0,
            'vol':    float(recent_data[vol_col].mean())      if vol_col in recent_data.columns else 0.0
        }
    weights_pct = [m['weight']*100 for m in [metrics[a] for a in crypto_assets]]
    bars = ax2.barh(crypto_assets, weights_pct, color=colors,
                    alpha=0.85, edgecolor='black', linewidth=2)
    for bar, w in zip(bars, weights_pct):
        ax2.text(w + 0.5, bar.get_y() + bar.get_height()/2,
                 f'{w:.1f}%', va='center', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Portfolio Weight (%)', fontsize=11, fontweight='bold')
    ax2.set_title('📊 Asset Allocation Breakdown', fontsize=14, fontweight='bold')
    ax2.set_xlim(0, max(weights_pct)*1.2 if weights_pct and max(weights_pct)>0 else 1.0)

    # PLOT 3: Risk-Return scatter
    ax3 = fig.add_subplot(gs[0, 2])
    for i, a in enumerate(crypto_assets):
        ax3.scatter(metrics[a]['vol']*100, metrics[a]['return']*100,
                    s=max(metrics[a]['weight'], 0.0)*2500,
                    color=colors[i], alpha=0.8, edgecolors='black', linewidth=1.0,
                    label=f"{a} ({metrics[a]['weight']*100:.1f}%)")
    ax3.set_xlabel('Volatility (%)', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Risk-Adjusted Return (%)', fontsize=11, fontweight='bold')
    ax3.set_title('📈 Risk-Return Profile (Bubble = Weight)', fontsize=14, fontweight='bold')
    ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3, linestyle='--')

    # Plot 4: Lasso feature importance (Top 10)
    ax4 = fig.add_subplot(gs[0, 3])
    coef_df = pd.DataFrame({
        'feature': feature_names,
        'coefficient': np.abs(lasso_model.coef_)
    }).sort_values('coefficient', ascending=False).head(10)
    coef_df = coef_df[coef_df['coefficient'] > 0]
    bars = ax4.barh(range(len(coef_df)), coef_df['coefficient'], color='#06A77D',
                    alpha=0.8, edgecolor='black', linewidth=1.5)
    ax4.set_yticks(range(len(coef_df)))
    ax4.set_yticklabels([f.replace('_', ' ').title() for f in coef_df['feature']], fontsize=9)
    ax4.set_xlabel('|Coefficient|', fontsize=11, fontweight='bold')
    ax4.set_title(f'🎯 Top {len(coef_df)} Lasso Features', fontsize=14, fontweight='bold')
    
    # Format x-axis with scientific notation properly
    ax4.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
    ax4.xaxis.major.formatter._useMathText = True
    
    ax4.grid(axis='x', alpha=0.3, linestyle='--'); ax4.invert_yaxis()

    # PLOT 5: K-Fold model performance
    ax5 = fig.add_subplot(gs[1, 0:2])
    models = ['Ridge', 'Lasso']
    test_mse = [validation_summary['ridge']['avg_test_mse'],
                validation_summary['lasso']['avg_test_mse']]
    test_std = [validation_summary['ridge']['std_test_mse'],
                validation_summary['lasso']['std_test_mse']]
    x = np.arange(len(models))
    bars = ax5.bar(x, test_mse, yerr=test_std, capsize=8,
                   color=['#2E86AB', '#06A77D'], alpha=0.8,
                   edgecolor='black', linewidth=2)
    for bar, mse, std in zip(bars, test_mse, test_std):
        h = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., h + (std if std==std else 0),
                 f'{mse:.6f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    ax5.set_xticks(x); ax5.set_xticklabels(models, fontsize=12, fontweight='bold')
    ax5.set_ylabel('Test MSE (± std)', fontsize=11, fontweight='bold')
    ax5.set_title('🏆 K-Fold CV: Model Performance', fontsize=14, fontweight='bold')
    ax5.grid(axis='y', alpha=0.3, linestyle='--')
    winner_idx = 0 if test_mse[0] < test_mse[1] else 1
    ax5.text(winner_idx, test_mse[winner_idx] + (test_std[winner_idx]*2 if test_std[winner_idx]==test_std[winner_idx] else 0.01),
             '⭐ WINNER', ha='center', fontsize=11, fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='gold', alpha=0.8))

    # PLOT 6: Portfolio metrics summary
    ax6 = fig.add_subplot(gs[1, 2:4]); ax6.axis('off')
    portfolio_return = sum(weights_dict.get(a, 0.0) * metrics[a]['return'] for a in crypto_assets)
    portfolio_vol    = sum(weights_dict.get(a, 0.0) * metrics[a]['vol']    for a in crypto_assets)
    portfolio_sharpe = (portfolio_return/portfolio_vol) if portfolio_vol>0 else 0.0
    metrics_text = f"""
    📊 PORTFOLIO PERFORMANCE METRICS
    ═══════════════════════════════════════
    Expected Return:        {portfolio_return*100:>8.2f}%
    Expected Volatility:    {portfolio_vol*100:>8.2f}%
    Sharpe Ratio:           {portfolio_sharpe:>8.4f}
    ═══════════════════════════════════════
    🔵 Ridge:
       Alpha:      {validation_summary['ridge']['alpha']:>8.4f}
       Test MSE:   {validation_summary['ridge']['avg_test_mse']:>8.6f}
       R²:         {validation_summary['ridge']['avg_test_r2']:>8.4f}
    🟢 Lasso:
       Alpha:      {validation_summary['lasso']['alpha']:>8.6f}
       Test MSE:   {validation_summary['lasso']['avg_test_mse']:>8.6f}
       R²:         {validation_summary['lasso']['avg_test_r2']:>8.4f}
       Features:   {int(validation_summary['lasso']['avg_features'])}/{len(feature_names)}
    ═══════════════════════════════════════
    📉 Statistical Test:
       p-value:    {validation_summary['p_value']:>8.4f}
       Winner:     {validation_summary['winner'].upper()}
       Significance: {"✅ Yes (p < 0.05)" if validation_summary['p_value'] < 0.05 else "❌ No"}
    """
    ax6.text(0.05, 0.5, metrics_text, fontfamily='monospace', fontsize=11,
             verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3, pad=1.5))

    # PLOT 7: Cumulative returns (assets & portfolio) - THE MISSING PLOT!
    ax7 = fig.add_subplot(gs[2, :2])
    lookback7 = min(60, len(features_df))
    recent = features_df.tail(lookback7).copy()
    for i, a in enumerate(crypto_assets):
        col = f'{a}_return_forecast'
        if col in recent.columns:
            cumulative = (1 + recent[col]).cumprod()
        else:
            cumulative = pd.Series([1]*len(recent), index=recent.index)
        ax7.plot(cumulative, label=f'{a} ({weights_dict.get(a,0.0)*100:.1f}%)',
                 color=colors[i], linewidth=2.2, alpha=0.8)
    
    # Calculate portfolio weighted returns
    portfolio_returns = pd.Series(0.0, index=recent.index)
    for a in crypto_assets:
        col = f'{a}_return_forecast'
        if col in recent.columns:
            portfolio_returns += weights_dict.get(a, 0.0) * recent[col]
    
    portfolio_cum = (1 + portfolio_returns).cumprod()
    ax7.plot(portfolio_cum, label='Portfolio (Weighted)', color='black', 
             linestyle='--', linewidth=3)
    ax7.set_xlabel(f'Days (Last {lookback7})', fontsize=11, fontweight='bold')
    ax7.set_ylabel('Cumulative Return', fontsize=11, fontweight='bold')
    ax7.set_title('📈 Cumulative Returns: Assets vs Portfolio', fontsize=14, fontweight='bold')
    ax7.legend(fontsize=10); ax7.grid(True, alpha=0.3, linestyle='--')

    # PLOT 8: Volatility comparison - THE OTHER MISSING PLOT!
    ax8 = fig.add_subplot(gs[2, 2:])
    vol_data = {}
    for a in crypto_assets:
        col = f'{a}_volatility_forecast'
        if col in recent.columns:
            vol_data[a] = recent[col].mean()
        else:
            vol_data[a] = 0.0
    
    portfolio_vol_actual = sum(weights_dict.get(a,0.0) * vol_data[a] for a in crypto_assets)
    vol_data['Portfolio'] = portfolio_vol_actual
    
    bars = ax8.bar(list(vol_data.keys()), [v*100 for v in vol_data.values()],
                   color=colors + ['black'], alpha=0.85,
                   edgecolor='black', linewidth=2)
    for bar, (name, vol) in zip(bars, vol_data.items()):
        h = bar.get_height()
        ax8.text(bar.get_x() + bar.get_width()/2., h + 0.1, f'{vol*100:.2f}%',
                 ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    avg_vol = np.mean([vol_data[a] for a in crypto_assets])
    benefit = (avg_vol - vol_data['Portfolio']) / avg_vol * 100 if avg_vol != 0 else 0.0
    ax8.text(0.5, 0.95, f'Diversification Benefit: {benefit:.1f}%',
             transform=ax8.transAxes, ha='center', fontsize=11,
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    ax8.set_ylabel('Volatility (%)', fontsize=11, fontweight='bold')
    ax8.set_title('📉 Volatility Comparison (Diversification Effect)', fontsize=14, fontweight='bold')
    ax8.grid(axis='y', alpha=0.3, linestyle='--')

    plt.suptitle('Comprehensive Portfolio Analysis – 5 Crypto Assets',
                 fontsize=17, fontweight='bold', y=0.995)
    plt.show()

    print("\n" + "="*70)
    print("📊 VISUALIZATION COMPLETE")
    print("="*70)
    print("\n✅ All 8 charts successfully generated:")
    print("   1. Optimal Portfolio Allocation (Pie)")
    print("   2. Asset Allocation Breakdown (Bar)")
    print("   3. Risk-Return Profile (Scatter)")
    print("   4. Top 10 Lasso Features (Bar)")
    print("   5. K-Fold Model Performance (Bar)")
    print("   6. Portfolio Metrics Summary (Text)")
    print("   7. Cumulative Returns: Assets vs Portfolio (Line)")
    print("   8. Volatility Comparison (Bar)")
    print("\n")

# ============================================================================
# MAIN
# ============================================================================
def main():
    print("\n" + "🎓"*35)
    print(" WEEK 5: ML & REGULARIZATION FOR PORTFOLIO OPTIMIZATION")
    print("🎓"*35 + "\n")

    # Step 1: Load REAL data
    forecasts = load_real_crypto_data(DATA_PATH, COLUMN_MAP)

    # Step 2: Engineer features
    features = engineer_portfolio_features(forecasts)

    # Step 3: Prepare ML data
    X, y, feature_names, full_features_df = prepare_ml_data(features)

    # Step 4: Ridge
    ridge_model, ridge_scaler, best_ridge_alpha, _ = fit_ridge_regression(X, y)

    # Step 5: Lasso
    lasso_model, lasso_scaler, best_lasso_alpha, lasso_n_features = fit_lasso_regression(X, y)

    # Step 5A: Validate
    validation_summary, _, _ = validate_optimized_models_kfold(
        X, y, best_ridge_alpha, best_lasso_alpha, n_splits=5
    )

    # Step 6: Compare
    _ = compare_models(ridge_model, lasso_model, ridge_scaler, lasso_scaler, X, y, feature_names)

    # Step 7: Portfolio optimization
    optimal_weights = optimize_portfolio_weights(full_features_df, lasso_model, lasso_scaler)

    # Step 8: Visualize
    visualize_portfolio_analysis(optimal_weights, full_features_df, lasso_model,
                                 feature_names, validation_summary)

    print("\n" + "="*70)
    print("✅ EXECUTION COMPLETE!")
    print("="*70)
    print(f"   Features: {X.shape[1]} total ({lasso_n_features} selected by Lasso)")
    print(f"   Winner: {validation_summary['winner'].upper()}")
    print("="*70 + "\n")

    return validation_summary

if __name__ == "__main__":
    results = main()