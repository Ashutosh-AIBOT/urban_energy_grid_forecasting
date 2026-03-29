"""
Project 10: Urban Energy Grid Forecasting
Step 01: Dataset Generation & EDA
"""

import warnings

warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import zscore
from tqdm import tqdm
import os
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(BASE, "data", "raw")
PROCESSED = os.path.join(BASE, "data", "processed")
CHARTS = os.path.join(BASE, "charts")

os.makedirs(PROCESSED, exist_ok=True)
os.makedirs(CHARTS, exist_ok=True)

print("=" * 60)
print("STEP 01: Dataset Loading & EDA")
print("=" * 60)

start_time = time.time()

# 1. Load Data
print("\n[1/5] Loading PJME hourly dataset...")
df = pd.read_csv(os.path.join(RAW, "PJME_hourly.csv"), parse_dates=["Datetime"])
print(f"  Shape: {df.shape}")
print(f"  Date Range: {df['Datetime'].min()} to {df['Datetime'].max()}")
print(f"  Missing: {df.isnull().sum().sum()} total")
print(f"  Duplicates: {df.duplicated(subset=['Datetime']).sum()}")

# 2. Basic Stats
print("\n[2/5] Computing basic statistics...")
df["Hour"] = df["Datetime"].dt.hour
df["DayOfWeek"] = df["Datetime"].dt.dayofweek
df["Month"] = df["Datetime"].dt.month
df["Year"] = df["Datetime"].dt.year
df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)
df = df.rename(columns={"PJME_MW": "PJM_Load_MW"})

print(f"\n  Descriptive Stats:")
print(f"  Mean Load: {df['PJM_Load_MW'].mean():.1f} MW")
print(f"  Std Load:  {df['PJM_Load_MW'].std():.1f} MW")
print(f"  Min Load:  {df['PJM_Load_MW'].min():.1f} MW")
print(f"  Max Load:  {df['PJM_Load_MW'].max():.1f} MW")

# Save enhanced dataset
df.to_csv(os.path.join(RAW, "pjm_hourly_energy.csv"), index=False)
print(f"\n  Saved enhanced dataset: {df.shape}")

# 3. Temporal Patterns
print("\n[3/5] Generating temporal pattern charts...")
for i in tqdm(range(1), desc="  Temporal charts"):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    df.iloc[: 24 * 30].plot(
        x="Datetime", y="PJM_Load_MW", ax=axes[0, 0], legend=False, color="steelblue"
    )
    axes[0, 0].set_title("Load - First 30 Days")
    axes[0, 0].set_ylabel("MW")
    df.groupby("Hour")["PJM_Load_MW"].mean().plot.bar(ax=axes[0, 1], color="coral")
    axes[0, 1].set_title("Average Load by Hour")
    axes[0, 1].set_ylabel("MW")
    df.groupby("Month")["PJM_Load_MW"].mean().plot.bar(ax=axes[1, 0], color="seagreen")
    axes[1, 0].set_title("Average Load by Month")
    axes[1, 0].set_ylabel("MW")
    df.groupby("DayOfWeek")["PJM_Load_MW"].mean().plot.bar(
        ax=axes[1, 1], color="mediumpurple"
    )
    axes[1, 1].set_title("Average Load by Day of Week")
    axes[1, 1].set_ylabel("MW")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS, "temporal_patterns.png"), dpi=150)
    plt.close()

# 4. Distribution Analysis
print("\n[4/5] Generating distribution charts...")
for i in tqdm(range(1), desc="  Distribution charts"):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    sns.histplot(df["PJM_Load_MW"], kde=True, ax=axes[0, 0], color="steelblue", bins=60)
    axes[0, 0].set_title("Load Distribution")
    sns.histplot(df["Hour"], kde=True, ax=axes[0, 1], color="coral", bins=24)
    axes[0, 1].set_title("Hour Distribution")
    df.boxplot(column="PJM_Load_MW", by="Month", ax=axes[1, 0])
    axes[1, 0].set_title("Load by Month")
    axes[1, 0].set_xlabel("Month")
    axes[1, 0].set_ylabel("MW")
    df.boxplot(column="PJM_Load_MW", by="DayOfWeek", ax=axes[1, 1])
    axes[1, 1].set_title("Load by Day of Week")
    axes[1, 1].set_xlabel("DayOfWeek")
    axes[1, 1].set_ylabel("MW")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS, "distribution_analysis.png"), dpi=150)
    plt.close()

# 5. Spike Detection
print("\n[5/5] Spike detection (Z-Score)...")
for i in tqdm(range(1), desc="  Spike detection"):
    z_scores = zscore(df["PJM_Load_MW"])
    spikes = df[np.abs(z_scores) > 2.5]
    print(f"\n  Spike count (|z| > 2.5): {len(spikes)}")
    print(f"  Spike %: {100 * len(spikes) / len(df):.2f}%")

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(
        df["Datetime"],
        df["PJM_Load_MW"],
        linewidth=0.5,
        color="steelblue",
        alpha=0.7,
        label="Load",
    )
    ax.scatter(
        spikes["Datetime"],
        spikes["PJM_Load_MW"],
        color="red",
        s=10,
        label="Spikes (|z|>2.5)",
        zorder=5,
    )
    ax.set_title("PJM Energy Load with Spike Detection")
    ax.set_ylabel("MW")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS, "spike_detection.png"), dpi=150)
    plt.close()

# Correlation Heatmap
print("\n  Generating correlation heatmap...")
numeric_cols = ["PJM_Load_MW", "Hour", "DayOfWeek", "Month", "Year", "IsWeekend"]
corr = df[numeric_cols].corr()
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
ax.set_title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS, "correlation_heatmap.png"), dpi=150)
plt.close()

elapsed = time.time() - start_time
print(f"\n{'=' * 60}")
print(f"STEP 01 COMPLETE | Time: {elapsed:.1f}s")
print(f"{'=' * 60}")
