"""
Project 10: Urban Energy Grid Forecasting
Step 04: Time Series — SARIMA
"""

import warnings

warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tqdm import tqdm
import pickle
import os
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(BASE, "data", "raw")
PROCESSED = os.path.join(BASE, "data", "processed")
MODELS = os.path.join(BASE, "models")
CHARTS = os.path.join(BASE, "charts")

os.makedirs(PROCESSED, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)
os.makedirs(CHARTS, exist_ok=True)

print("=" * 60)
print("STEP 04: Time Series — SARIMA")
print("=" * 60)

start_time = time.time()

# Load data
df = pd.read_csv(os.path.join(RAW, "pjm_hourly_energy.csv"), parse_dates=["Datetime"])
df.set_index("Datetime", inplace=True)
df.sort_index(inplace=True)

ts_daily = df["PJM_Load_MW"].resample("D").mean().dropna()
print(f"\nDaily series: {ts_daily.shape}")
print(f"Date range: {ts_daily.index.min()} to {ts_daily.index.max()}")

# 1. Time Series Decomposition
print("\n[1/4] Time series decomposition...")
for i in tqdm(range(1), desc="  Decomposition"):
    decomp = seasonal_decompose(ts_daily, model="additive", period=7)
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    decomp.observed.plot(ax=axes[0], title="Observed")
    decomp.trend.plot(ax=axes[1], title="Trend")
    decomp.seasonal.plot(ax=axes[2], title="Seasonal (period=7)")
    decomp.resid.plot(ax=axes[3], title="Residual")
    for ax in axes:
        ax.set_ylabel("MW")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS, "ts_decomposition.png"), dpi=150)
    plt.close()

# 2. ACF / PACF
print("\n[2/4] ACF/PACF analysis...")
for i in tqdm(range(1), desc="  ACF/PACF plots"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    plot_acf(ts_daily, lags=40, ax=axes[0], title="ACF (40 lags)")
    plot_pacf(ts_daily, lags=40, ax=axes[1], title="PACF (40 lags)", method="ywm")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS, "acf_pacf.png"), dpi=150)
    plt.close()

# 3. SARIMA Model
print("\n[3/4] Fitting SARIMA(1,1,1)(1,1,1,7)...")
train_ts = ts_daily.loc[:"2017-12-31"]
test_ts = ts_daily.loc["2018-01-01":]
print(
    f"  Train: {train_ts.index.min().date()} to {train_ts.index.max().date()} ({len(train_ts)} days)"
)
print(
    f"  Test:  {test_ts.index.min().date()} to {test_ts.index.max().date()} ({len(test_ts)} days)"
)

order = (1, 1, 1)
seasonal_order = (1, 1, 1, 7)

for i in tqdm(range(1), desc="  SARIMA fitting"):
    model = SARIMAX(
        train_ts,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    results = model.fit(disp=False)

print(f"  AIC: {results.aic:.2f}")
print(f"  BIC: {results.bic:.2f}")

forecast_res = results.get_forecast(steps=len(test_ts))
forecast_mean = forecast_res.predicted_mean
ci = forecast_res.conf_int()

# 4. Forecast Visualization
print("\n[4/4] Generating forecast plots...")
for i in tqdm(range(1), desc="  Forecast charts"):
    # Full forecast
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.plot(
        train_ts.index, train_ts, color="gray", alpha=0.6, label="Train (2015-2017)"
    )
    ax.plot(test_ts.index, test_ts, color="blue", label="Actual (2018)")
    ax.plot(forecast_mean.index, forecast_mean, color="red", label="SARIMA Forecast")
    ax.fill_between(
        ci.index, ci.iloc[:, 0], ci.iloc[:, 1], color="red", alpha=0.15, label="95% CI"
    )
    ax.set_title("SARIMA(1,1,1)(1,1,1,7) — Daily Energy Forecast")
    ax.set_ylabel("Load (MW)")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS, "sarima_forecast.png"), dpi=150)
    plt.close()

    # Zoomed last 90 days
    zoom_start = test_ts.index.max() - pd.Timedelta(days=90)
    mask_test = test_ts.index >= zoom_start
    mask_fc = forecast_mean.index >= zoom_start
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(test_ts.index[mask_test], test_ts[mask_test], color="blue", label="Actual")
    ax.plot(
        forecast_mean.index[mask_fc],
        forecast_mean[mask_fc],
        color="red",
        label="Forecast",
    )
    ax.fill_between(
        ci.index[mask_fc],
        ci.iloc[:, 0][mask_fc],
        ci.iloc[:, 1][mask_fc],
        color="red",
        alpha=0.15,
        label="95% CI",
    )
    ax.set_title("SARIMA Forecast — Last 90 Days of Test Set")
    ax.set_ylabel("Load (MW)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS, "sarima_forecast_zoomed.png"), dpi=150)
    plt.close()

# 5. SARIMA Evaluation
actual = test_ts.values
predicted = forecast_mean.values

rmse_val = np.sqrt(mean_squared_error(actual, predicted))
mape_val = np.mean(np.abs((actual - predicted) / actual)) * 100
r2_val = r2_score(actual, predicted)
mae_val = mean_absolute_error(actual, predicted)

print(f"\n  SARIMA Results:")
print(f"    RMSE: {rmse_val:.2f} MW")
print(f"    MAE:  {mae_val:.2f} MW")
print(f"    MAPE: {mape_val:.2f}%")
print(f"    R2:   {r2_val:.4f}")

# Residuals
residuals = actual - predicted
resid_df = pd.DataFrame(
    {
        "date": test_ts.index,
        "actual": actual,
        "predicted": predicted,
        "residual": residuals,
    }
)
resid_df.to_csv(os.path.join(PROCESSED, "sarima_residuals.csv"), index=False)

metrics = {
    "RMSE": rmse_val,
    "MAE": mae_val,
    "MAPE": mape_val,
    "R2": r2_val,
    "AIC": results.aic,
    "BIC": results.bic,
}
with open(os.path.join(MODELS, "sarima_metrics.pkl"), "wb") as f:
    pickle.dump(metrics, f)

# Residual charts
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(test_ts.index, residuals, color="purple", alpha=0.6)
axes[0].axhline(0, color="black", linestyle="--", linewidth=0.8)
axes[0].set_title("Residuals Over Time")
axes[0].set_ylabel("Residual (MW)")
axes[1].hist(residuals, bins=40, edgecolor="black", alpha=0.7, density=True)
from scipy.stats import gaussian_kde

kde = gaussian_kde(residuals)
xr = np.linspace(residuals.min(), residuals.max(), 200)
axes[1].plot(xr, kde(xr), color="red", linewidth=2)
axes[1].set_title("Residual Distribution")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS, "sarima_residuals.png"), dpi=150)
plt.close()

elapsed = time.time() - start_time
print(f"\n{'=' * 60}")
print(f"STEP 04 COMPLETE | Time: {elapsed:.1f}s")
print(f"{'=' * 60}")
