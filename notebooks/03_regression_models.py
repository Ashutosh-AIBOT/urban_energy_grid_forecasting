"""
Project 10: Urban Energy Grid Forecasting
Step 03: Regression Models with Bayesian/Randomized Search
"""

import warnings

warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pickle
import os
import time
from tqdm import tqdm
from sklearn.linear_model import Lasso, ElasticNet, Ridge
from sklearn.svm import SVR
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from scipy.stats import loguniform, uniform

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED = os.path.join(BASE, "data", "processed")
MODELS = os.path.join(BASE, "models")
CHARTS = os.path.join(BASE, "charts")

os.makedirs(MODELS, exist_ok=True)
os.makedirs(CHARTS, exist_ok=True)

print("=" * 60)
print("STEP 03: Regression Models Training")
print("=" * 60)

start_time = time.time()

# Load data
train = pd.read_csv(os.path.join(PROCESSED, "train.csv"))
test = pd.read_csv(os.path.join(PROCESSED, "test.csv"))
with open(os.path.join(PROCESSED, "feature_columns.pkl"), "rb") as f:
    feature_cols = pickle.load(f)

TARGET = "PJM_Load_MW"
X_train = train[feature_cols].values
y_train = train[TARGET].values
X_test = test[feature_cols].values
y_test = test[TARGET].values
print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")

tscv = TimeSeriesSplit(n_splits=3)


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def evaluate_model(name, y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rms = rmse(y_true, y_pred)
    m = mape(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    print(
        f"  {name}: R2={r2:.4f} | RMSE={rms:.2f} MW | MAE={mae:.2f} MW | MAPE={m:.2f}%"
    )
    return {"Model": name, "R2": r2, "RMSE": rms, "MAE": mae, "MAPE": m}


# =============================
# Model 1: Lasso Regression
# =============================
print("\n[1/4] Training Lasso Regression...")
model_start = time.time()
lasso_params = {"alpha": loguniform(1e-3, 10)}
lasso = Lasso(max_iter=5000, random_state=42)

search = RandomizedSearchCV(
    lasso,
    lasso_params,
    n_iter=10,
    cv=tscv,
    scoring="neg_root_mean_squared_error",
    random_state=42,
)
for i in tqdm(range(1), desc="  Lasso CV search"):
    search.fit(X_train, y_train)

print(f"  Best alpha: {search.best_params_['alpha']:.4f}")
y_pred = search.predict(X_test)
result_lasso = evaluate_model("Lasso", y_test, y_pred)
result_lasso["Train_Time_s"] = round(time.time() - model_start, 2)

lasso_model = search.best_estimator_
with open(os.path.join(MODELS, "lasso_model.pkl"), "wb") as f:
    pickle.dump(lasso_model, f)

coef_df = pd.DataFrame({"feature": feature_cols, "coef": lasso_model.coef_})
coef_df["abs_coef"] = np.abs(coef_df["coef"])
top_coef = coef_df.nlargest(10, "abs_coef")
print("\n  Top 10 Features by |coef|:")
for _, row in top_coef.iterrows():
    print(f"    {row['feature']:30s} | {row['coef']:.4f}")

# =============================
# Model 2: ElasticNet Regression
# =============================
print("\n[2/4] Training ElasticNet Regression...")
model_start = time.time()
enet_params = {"alpha": loguniform(1e-3, 10), "l1_ratio": uniform(0.1, 0.8)}
enet = ElasticNet(max_iter=5000, random_state=42)

search = RandomizedSearchCV(
    enet,
    enet_params,
    n_iter=10,
    cv=tscv,
    scoring="neg_root_mean_squared_error",
    random_state=42,
)
for i in tqdm(range(1), desc="  ElasticNet CV search"):
    search.fit(X_train, y_train)

bp = search.best_params_
print(f"  Best: alpha={bp['alpha']:.4f}, l1_ratio={bp['l1_ratio']:.4f}")
y_pred = search.predict(X_test)
result_enet = evaluate_model("ElasticNet", y_test, y_pred)
result_enet["Train_Time_s"] = round(time.time() - model_start, 2)

enet_model = search.best_estimator_
with open(os.path.join(MODELS, "elasticnet_model.pkl"), "wb") as f:
    pickle.dump(enet_model, f)

# =============================
# Model 3: SVR
# =============================
print("\n[3/4] Training SVR (subset 30k for speed)...")
model_start = time.time()
sub_size = min(15000, len(X_train))
X_sub = X_train[:sub_size]
y_sub = y_train[:sub_size]

svr_params = {
    "C": loguniform(0.1, 100),
    "gamma": ["scale", "auto"],
    "epsilon": uniform(0.01, 1.0),
}
svr = SVR(kernel="rbf")

search = RandomizedSearchCV(
    svr,
    svr_params,
    n_iter=5,
    cv=TimeSeriesSplit(n_splits=2),
    scoring="neg_root_mean_squared_error",
    random_state=42,
    n_jobs=-1,
)
for i in tqdm(range(1), desc="  SVR CV search"):
    search.fit(X_sub, y_sub)

bp = search.best_params_
print(f"  Best: C={bp['C']:.4f}, gamma={bp['gamma']}, epsilon={bp['epsilon']:.4f}")

svr_best = search.best_estimator_

y_pred = svr_best.predict(X_test)
result_svr = evaluate_model("SVR", y_test, y_pred)
result_svr["Train_Time_s"] = round(time.time() - model_start, 2)

with open(os.path.join(MODELS, "svr_model.pkl"), "wb") as f:
    pickle.dump(svr_best, f)

# =============================
# Model 4: Polynomial Regression
# =============================
print("\n[4/4] Training Polynomial Regression (degree=2, top 5 features)...")
model_start = time.time()
top5_features = coef_df.nlargest(5, "abs_coef")["feature"].tolist()
print(f"  Top 5 features: {top5_features}")

X_train_top5 = train[top5_features].values
X_test_top5 = test[top5_features].values

poly_pipe = Pipeline(
    [("poly", PolynomialFeatures(degree=2, interaction_only=True)), ("ridge", Ridge())]
)
poly_params = {"ridge__alpha": loguniform(1e-3, 10)}

search = RandomizedSearchCV(
    poly_pipe,
    poly_params,
    n_iter=8,
    cv=tscv,
    scoring="neg_root_mean_squared_error",
    random_state=42,
)
for i in tqdm(range(1), desc="  Poly CV search"):
    search.fit(X_train_top5, y_train)

print(f"  Best alpha: {search.best_params_['ridge__alpha']:.4f}")
y_pred = search.predict(X_test_top5)
result_poly = evaluate_model("Polynomial", y_test, y_pred)
result_poly["Train_Time_s"] = round(time.time() - model_start, 2)

poly_model = search.best_estimator_
poly_model.top5_features = top5_features
with open(os.path.join(MODELS, "poly_model.pkl"), "wb") as f:
    pickle.dump(poly_model, f)

# =============================
# Model Comparison
# =============================
print("\n" + "=" * 60)
print("MODEL COMPARISON (sorted by RMSE)")
print("=" * 60)

results = [result_lasso, result_enet, result_svr, result_poly]
df_results = pd.DataFrame(results).sort_values("RMSE")
print(df_results.to_string(index=False))

# Bar chart
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
colors = ["#2ecc71", "#3498db", "#e74c3c", "#9b59b6"]

bars = axes[0].bar(
    df_results["Model"], df_results["RMSE"], color=colors[: len(df_results)]
)
axes[0].set_ylabel("RMSE (MW)")
axes[0].set_title("RMSE (Lower = Better)")
for bar, r2 in zip(bars, df_results["R2"]):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 50,
        f"R2={r2:.3f}",
        ha="center",
        va="bottom",
        fontsize=9,
    )

bars = axes[1].bar(
    df_results["Model"], df_results["R2"], color=colors[: len(df_results)]
)
axes[1].set_ylabel("R2 Score")
axes[1].set_title("R2 Score (Higher = Better)")

bars = axes[2].bar(
    df_results["Model"], df_results["MAPE"], color=colors[: len(df_results)]
)
axes[2].set_ylabel("MAPE (%)")
axes[2].set_title("MAPE (Lower = Better)")

plt.suptitle("Regression Model Comparison", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS, "model_comparison.png"), dpi=150, bbox_inches="tight")
plt.close()

df_results.to_csv(os.path.join(MODELS, "regression_metrics.csv"), index=False)

elapsed = time.time() - start_time
print(f"\n{'=' * 60}")
print(f"STEP 03 COMPLETE | Time: {elapsed:.1f}s")
print(f"{'=' * 60}")
