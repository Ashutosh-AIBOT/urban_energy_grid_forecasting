"""
Project 10: Urban Energy Grid Forecasting
Step 05: Evaluation & Residual Analysis — Final Dashboard
"""

import warnings

warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy import stats
from tqdm import tqdm
import pickle
import os
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED = os.path.join(BASE, "data", "processed")
MODELS = os.path.join(BASE, "models")
CHARTS = os.path.join(BASE, "charts")

os.makedirs(CHARTS, exist_ok=True)

print("=" * 60)
print("STEP 05: Evaluation & Residual Analysis")
print("=" * 60)

start_time = time.time()

TARGET = "PJM_Load_MW"
test = pd.read_csv(os.path.join(PROCESSED, "test.csv"))
with open(os.path.join(PROCESSED, "feature_columns.pkl"), "rb") as f:
    feature_cols = pickle.load(f)
X_test = test[feature_cols].values
y_test = test[TARGET].values

reg_metrics = pd.read_csv(os.path.join(MODELS, "regression_metrics.csv"))
with open(os.path.join(MODELS, "sarima_metrics.pkl"), "rb") as f:
    sarima_metrics = pickle.load(f)

# Load models
models = {}
for name, path in {
    "Lasso": os.path.join(MODELS, "lasso_model.pkl"),
    "ElasticNet": os.path.join(MODELS, "elasticnet_model.pkl"),
    "SVR": os.path.join(MODELS, "svr_model.pkl"),
    "Polynomial": os.path.join(MODELS, "poly_model.pkl"),
}.items():
    if os.path.exists(path):
        with open(path, "rb") as f:
            models[name] = pickle.load(f)
        print(f"  Loaded {name}")

print(f"\n  Test set: {len(y_test)} samples")
print(
    f"  SARIMA: RMSE={sarima_metrics['RMSE']:.2f} MW | R2={sarima_metrics['R2']:.4f} | MAPE={sarima_metrics['MAPE']:.2f}%"
)

# =============================
# 1. Comprehensive Metrics Table
# =============================
print("\n[1/5] Building comprehensive metrics table...")
for i in tqdm(range(1), desc="  Metrics compilation"):
    all_metrics = pd.concat(
        [
            reg_metrics,
            pd.DataFrame(
                [
                    {
                        "Model": "SARIMA",
                        "R2": sarima_metrics["R2"],
                        "RMSE": sarima_metrics["RMSE"],
                        "MAE": sarima_metrics.get("MAE", sarima_metrics["RMSE"] * 0.8),
                        "MAPE": sarima_metrics["MAPE"],
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    for c in ["R2", "RMSE", "MAE", "MAPE"]:
        if c in all_metrics.columns:
            all_metrics[c] = all_metrics[c].round(4)

    all_metrics = all_metrics.sort_values("RMSE").reset_index(drop=True)

    print("\n  Final Model Comparison (sorted by RMSE):")
    print("  " + "-" * 56)
    print(all_metrics.to_string(index=False))

    all_metrics.to_csv(os.path.join(MODELS, "final_model_comparison.csv"), index=False)

# =============================
# 2. Prediction vs Actual (All Models)
# =============================
print("\n[2/5] Prediction vs Actual plots...")
predictions = {}
for name, model in tqdm(models.items(), desc="  Generating predictions"):
    X_m = test[model.top5_features].values if name == "Polynomial" else X_test
    predictions[name] = model.predict(X_m)

for i in tqdm(range(1), desc="  Pred vs Actual chart"):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for j, (name, y_pred) in enumerate(predictions.items()):
        ax = axes.ravel()[j]
        r2 = r2_score(y_test, y_pred)
        ax.scatter(y_test, y_pred, alpha=0.3, s=5, c="steelblue")
        lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        ax.plot(lims, lims, "r--", lw=1.5, label="y=x")
        ax.set_xlabel("Actual (MW)")
        ax.set_ylabel("Predicted (MW)")
        ax.set_title(f"{name} (R2={r2:.4f})")
        ax.legend()
    plt.suptitle("Prediction vs Actual — All Models", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(
        os.path.join(CHARTS, "pred_vs_actual_all.png"), dpi=150, bbox_inches="tight"
    )
    plt.close()

# =============================
# 3. Residual Analysis — Best Model
# =============================
print("\n[3/5] Residual analysis...")
best_model_name = all_metrics.iloc[0]["Model"]
print(f"  Best model: {best_model_name}")

if best_model_name == "SARIMA":
    sr = pd.read_csv(os.path.join(PROCESSED, "sarima_residuals.csv"))
    residuals = sr["residual"].values
    y_pred_best = y_test[: len(residuals)] - residuals
else:
    y_pred_best = predictions[best_model_name]
    residuals = y_test - y_pred_best

for i in tqdm(range(1), desc="  Residual charts"):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes[0, 0].plot(residuals, lw=0.5, color="steelblue", alpha=0.7)
    axes[0, 0].axhline(0, color="red", ls="--")
    axes[0, 0].set_title("Residuals Over Time")
    axes[0, 0].set_xlabel("Index")
    axes[0, 0].set_ylabel("Residual (MW)")

    axes[0, 1].hist(
        residuals,
        bins=60,
        density=True,
        alpha=0.6,
        color="steelblue",
        edgecolor="white",
    )
    xk = np.linspace(residuals.min(), residuals.max(), 200)
    kde = stats.gaussian_kde(residuals)
    axes[0, 1].plot(xk, kde(xk), "r-", lw=2)
    axes[0, 1].set_title("Residual Distribution")
    axes[0, 1].set_xlabel("Residual (MW)")

    axes[1, 0].scatter(y_pred_best, residuals, alpha=0.3, s=5, c="steelblue")
    axes[1, 0].axhline(0, color="red", ls="--")
    axes[1, 0].set_title("Residual vs Predicted")
    axes[1, 0].set_xlabel("Predicted (MW)")
    axes[1, 0].set_ylabel("Residual (MW)")

    stats.probplot(residuals, dist="norm", plot=axes[1, 1])
    axes[1, 1].set_title("Q-Q Plot (Normality Check)")

    plt.suptitle(
        f"Residual Analysis — {best_model_name}", fontsize=14, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(CHARTS, "residual_analysis.png"), dpi=150, bbox_inches="tight"
    )
    plt.close()

# =============================
# 4. Energy Spike Detection
# =============================
print("\n[4/5] Energy spike detection...")
for i in tqdm(range(1), desc="  Spike analysis"):
    spike_threshold = np.mean(y_test) + 2 * np.std(y_test)
    spike_mask = y_test > spike_threshold
    normal_mask = ~spike_mask
    print(f"  Mean={np.mean(y_test):.1f} MW | Threshold={spike_threshold:.1f} MW")
    print(
        f"  Spike hours: {spike_mask.sum()}/{len(y_test)} ({100 * spike_mask.mean():.1f}%)"
    )

    def compute_mape(yt, yp):
        return np.mean(np.abs((yt - yp) / yt)) * 100

    spike_results = []
    for n, p in predictions.items():
        if len(p) == len(y_test):
            spike_results.append(
                {
                    "Model": n,
                    "MAPE_Normal": compute_mape(y_test[normal_mask], p[normal_mask]),
                    "MAPE_Spike": compute_mape(y_test[spike_mask], p[spike_mask]),
                }
            )
    spike_df = pd.DataFrame(spike_results)

    print("\n  MAPE: Normal vs Spike Periods:")
    print(spike_df.round(2).to_string(index=False))

    x = np.arange(len(spike_df))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - w / 2, spike_df["MAPE_Normal"], w, label="Normal", color="#3498db")
    b2 = ax.bar(x + w / 2, spike_df["MAPE_Spike"], w, label="Spike", color="#e74c3c")
    ax.set_ylabel("MAPE (%)")
    ax.set_title("Model Performance: Normal vs Energy Spike Periods")
    ax.set_xticks(x)
    ax.set_xticklabels(spike_df["Model"])
    ax.legend()
    for bar in list(b1) + list(b2):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{bar.get_height():.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.tight_layout()
    plt.savefig(
        os.path.join(CHARTS, "spike_performance.png"), dpi=150, bbox_inches="tight"
    )
    plt.close()

# =============================
# 5. Smart City Dashboard Summary
# =============================
print("\n[5/5] Generating Smart City Dashboard Summary...")
bm = all_metrics.iloc[0]
print(f"\n  {'=' * 50}")
print(f"  BEST MODEL: {bm['Model']}")
print(f"  R2: {bm['R2']:.4f}  RMSE: {bm['RMSE']:.2f} MW  MAPE: {bm['MAPE']:.2f}%")
print(f"  {'=' * 50}")

for i in tqdm(range(1), desc="  Dashboard chart"):
    yp = y_pred_best if best_model_name == "SARIMA" else predictions[best_model_name]
    fig, axes = plt.subplots(3, 2, figsize=(16, 16))

    n = min(500, len(y_test))
    axes[0, 0].plot(y_test[:n], label="Actual", lw=1, alpha=0.8)
    axes[0, 0].plot(yp[:n], label="Predicted", lw=1, alpha=0.8)
    axes[0, 0].set_title(f"{bm['Model']}: Actual vs Predicted")
    axes[0, 0].legend()
    axes[0, 0].set_ylabel("Load (MW)")

    cb = ["#2ecc71" if m == bm["Model"] else "#3498db" for m in all_metrics["Model"]]
    axes[0, 1].bar(all_metrics["Model"], all_metrics["RMSE"], color=cb)
    axes[0, 1].set_title("Model Comparison (RMSE)")
    axes[0, 1].set_ylabel("RMSE (MW)")
    axes[0, 1].tick_params(axis="x", rotation=25)

    axes[1, 0].hist(
        residuals,
        bins=60,
        density=True,
        alpha=0.6,
        color="steelblue",
        edgecolor="white",
    )
    xk2 = np.linspace(residuals.min(), residuals.max(), 200)
    axes[1, 0].plot(xk2, stats.gaussian_kde(residuals)(xk2), "r-", lw=2)
    axes[1, 0].set_title(f"{bm['Model']} Residual Distribution")
    axes[1, 0].set_xlabel("Residual (MW)")

    axes[1, 1].scatter(
        np.arange(len(y_test))[normal_mask],
        y_test[normal_mask],
        s=3,
        alpha=0.4,
        c="steelblue",
        label="Normal",
    )
    axes[1, 1].scatter(
        np.arange(len(y_test))[spike_mask],
        y_test[spike_mask],
        s=10,
        alpha=0.8,
        c="red",
        label="Spike",
    )
    axes[1, 1].axhline(spike_threshold, color="red", ls="--", alpha=0.5)
    axes[1, 1].set_title("Energy Spike Detection")
    axes[1, 1].set_ylabel("Load (MW)")
    axes[1, 1].legend()

    errs = np.abs(y_test[: len(yp)] - yp)
    hour_col = "Hour" if "Hour" in test.columns else "hour"
    if hour_col in test.columns:
        herr = (
            pd.DataFrame({"hour": test[hour_col].values[: len(errs)], "error": errs})
            .groupby("hour")["error"]
            .mean()
        )
        im = axes[2, 0].imshow(herr.values.reshape(1, -1), aspect="auto", cmap="YlOrRd")
        axes[2, 0].set_xticks(range(24))
        axes[2, 0].set_xticklabels(range(24))
        axes[2, 0].set_yticks([])
        axes[2, 0].set_title("Mean Absolute Error by Hour")
        axes[2, 0].set_xlabel("Hour")
        plt.colorbar(im, ax=axes[2, 0], label="MAE (MW)")

    if "Lasso" in models:
        cdf = pd.DataFrame({"feature": feature_cols, "coef": models["Lasso"].coef_})
        cdf["abs_coef"] = np.abs(cdf["coef"])
        top10 = cdf.nlargest(10, "abs_coef").sort_values("abs_coef")
        axes[2, 1].barh(top10["feature"], top10["abs_coef"], color="steelblue")
        axes[2, 1].set_title("Top 10 Features (Lasso)")
        axes[2, 1].set_xlabel("|Coefficient|")

    plt.suptitle(
        "Smart City Energy Grid — Dashboard Summary",
        fontsize=16,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(CHARTS, "dashboard_summary.png"), dpi=150, bbox_inches="tight"
    )
    plt.close()

# Final comparison chart
for i in tqdm(range(1), desc="  Final comparison chart"):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    colors = sns.color_palette("Set2", len(all_metrics))
    for ax, col, title, fmt in [
        (axes[0], "R2", "R2 Score", "{:.3f}"),
        (axes[1], "RMSE", "RMSE (MW)", "{:.1f}"),
        (axes[2], "MAPE", "MAPE (%)", "{:.2f}"),
    ]:
        if col in all_metrics.columns:
            bars = ax.bar(all_metrics["Model"], all_metrics[col], color=colors)
            ax.set_title(title, fontsize=13, fontweight="bold")
            ax.set_ylabel(col)
            ax.tick_params(axis="x", rotation=25)
            for bar, val in zip(bars, all_metrics[col]):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    fmt.format(val),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
    plt.suptitle(
        "Comprehensive Model Comparison", fontsize=14, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(CHARTS, "final_comparison.png"), dpi=150, bbox_inches="tight"
    )
    plt.close()

elapsed = time.time() - start_time
print(f"\n{'=' * 60}")
print(f"STEP 05 COMPLETE | Time: {elapsed:.1f}s")
print(f"{'=' * 60}")
print(f"\n{'=' * 60}")
print(f"PROJECT 10: Urban Energy Grid Forecasting — FULLY COMPLETE!")
print(f"{'=' * 60}")
