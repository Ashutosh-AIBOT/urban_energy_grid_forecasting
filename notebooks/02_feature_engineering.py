"""
Project 10: Urban Energy Grid Forecasting
Step 02: Feature Engineering
"""

import warnings

warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import PowerTransformer, StandardScaler
from tqdm import tqdm
import pickle
import os
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(BASE, "data", "raw")
PROCESSED = os.path.join(BASE, "data", "processed")
CHARTS = os.path.join(BASE, "charts")

os.makedirs(PROCESSED, exist_ok=True)
os.makedirs(CHARTS, exist_ok=True)

print("=" * 60)
print("STEP 02: Feature Engineering")
print("=" * 60)

start_time = time.time()

df = pd.read_csv(os.path.join(RAW, "pjm_hourly_energy.csv"), parse_dates=["Datetime"])
print(f"\nDataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# 1. Cyclical Encoding
print("\n[1/4] Cyclical encoding (sin/cos)...")
for i in tqdm(range(1), desc="  Cyclical features"):
    df["sin_hour"] = np.sin(2 * np.pi * df["Hour"] / 24)
    df["cos_hour"] = np.cos(2 * np.pi * df["Hour"] / 24)
    df["sin_dow"] = np.sin(2 * np.pi * df["DayOfWeek"] / 7)
    df["cos_dow"] = np.cos(2 * np.pi * df["DayOfWeek"] / 7)
    df["sin_month"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["cos_month"] = np.cos(2 * np.pi * df["Month"] / 12)
    df["day_of_year"] = df["Datetime"].dt.dayofyear
    df["sin_doy"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
    df["cos_doy"] = np.cos(2 * np.pi * df["day_of_year"] / 365)

print(f"  Unit circle check (sin^2+cos^2 ≈ 1.0):")
print(f"    hour:  {(df['sin_hour'] ** 2 + df['cos_hour'] ** 2).mean():.6f}")
print(f"    dow:   {(df['sin_dow'] ** 2 + df['cos_dow'] ** 2).mean():.6f}")
print(f"    month: {(df['sin_month'] ** 2 + df['cos_month'] ** 2).mean():.6f}")
print(f"    doy:   {(df['sin_doy'] ** 2 + df['cos_doy'] ** 2).mean():.6f}")

# 2. Lag Features & Rolling Statistics
print("\n[2/4] Lag features & rolling statistics...")
for i in tqdm(range(1), desc="  Lag/rolling features"):
    df["load_lag_1h"] = df["PJM_Load_MW"].shift(1)
    df["load_lag_24h"] = df["PJM_Load_MW"].shift(24)
    df["load_lag_168h"] = df["PJM_Load_MW"].shift(168)
    df["load_rolling_24h_mean"] = df["PJM_Load_MW"].rolling(24).mean()
    df["load_rolling_24h_std"] = df["PJM_Load_MW"].rolling(24).std()
    df["load_rolling_168h_mean"] = df["PJM_Load_MW"].rolling(168).mean()
    df["load_rolling_168h_std"] = df["PJM_Load_MW"].rolling(168).std()

print(f"  Shape before dropping NaN: {df.shape}")
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"  Shape after dropping NaN: {df.shape}")

# 3. Yeo-Johnson Power Transformation
print("\n[3/4] Yeo-Johnson power transformation...")
for i in tqdm(range(1), desc="  Power transform"):
    pt = PowerTransformer(method="yeo-johnson")
    yj_cols = ["PJM_Load_MW", "load_rolling_24h_std"]
    yj_transformed = pt.fit_transform(df[yj_cols])
    for j, col in enumerate(yj_cols):
        df[f"{col}_yeojohnson"] = yj_transformed[:, j]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for j, col in enumerate(yj_cols):
        axes[0, j].hist(df[col], bins=50, color="steelblue", edgecolor="black")
        axes[0, j].set_title(f"{col} (Original)")
        axes[1, j].hist(
            df[f"{col}_yeojohnson"], bins=50, color="coral", edgecolor="black"
        )
        axes[1, j].set_title(f"{col} (Yeo-Johnson)")
    plt.tight_layout()
    plt.savefig(
        os.path.join(CHARTS, "yeojohnson_transforms.png"), dpi=150, bbox_inches="tight"
    )
    plt.close()

# 4. Interaction & Derived Features
print("\n[4/4] Interaction & derived features...")
for i in tqdm(range(1), desc="  Derived features"):
    df["load_diff_1h"] = df["PJM_Load_MW"] - df["load_lag_1h"]
    df["is_peak_hour"] = df["Hour"].isin([14, 15, 16, 17]).astype(int)
    p95 = df["PJM_Load_MW"].quantile(0.95)
    df["is_extreme_load"] = (df["PJM_Load_MW"] >= p95).astype(int)
    df["hour_bucket"] = pd.cut(
        df["Hour"],
        bins=[0, 6, 12, 18, 24],
        labels=["night", "morning", "afternoon", "evening"],
        include_lowest=True,
        right=False,
    )
    df = pd.get_dummies(df, columns=["hour_bucket"], prefix="hb")

print(f"\n  Final shape: {df.shape}")
print(f"  Total features: {len(df.columns)}")

# 5. Train/Test Split (Time-Based)
print("\n  Performing time-based train/test split (cutoff: 2017-07-01)...")
train = df[df["Datetime"] < "2017-07-01"].copy()
test = df[df["Datetime"] >= "2017-07-01"].copy()

target = "PJM_Load_MW"
exclude_cols = ["Datetime", target]
feature_cols = [
    c
    for c in df.columns
    if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])
]

scaler = StandardScaler()
train[feature_cols] = scaler.fit_transform(train[feature_cols])
test[feature_cols] = scaler.transform(test[feature_cols])

train.to_csv(os.path.join(PROCESSED, "train.csv"), index=False)
test.to_csv(os.path.join(PROCESSED, "test.csv"), index=False)
with open(os.path.join(PROCESSED, "feature_columns.pkl"), "wb") as f:
    pickle.dump(feature_cols, f)
with open(os.path.join(PROCESSED, "scaler.pkl"), "wb") as f:
    pickle.dump(scaler, f)

print(
    f"\n  Train: {train.shape} | {train['Datetime'].min()} to {train['Datetime'].max()}"
)
print(f"  Test:  {test.shape} | {test['Datetime'].min()} to {test['Datetime'].max()}")
print(f"  Features: {len(feature_cols)}")

elapsed = time.time() - start_time
print(f"\n{'=' * 60}")
print(f"STEP 02 COMPLETE | Time: {elapsed:.1f}s")
print(f"{'=' * 60}")
