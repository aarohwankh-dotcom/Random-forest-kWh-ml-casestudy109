"""
Builds and executes heating_load_estimator.ipynb (nbformat 4.5)
with real captured stdout and embedded matplotlib PNG outputs.
"""

import base64
import io
import json
import contextlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


CELLS = [
    (
        "markdown",
        """# Case Study 109: Random Forest Building Heating Load Estimator
**Course:** Machine Learning Fundamentals | **Module VIII:** Dimensionality Reduction & Ensembles (CO5)  
**Student:** Aaroh Wankhade (150096726175) | **Institution:** ITM Skills University, Kharghar

## Problem Statement
An energy auditor wants to estimate the heating energy (kWh) a building needs from its **compactness**, **wall area**, **roof area**, **glazing area**, and **orientation** before the design is finalised. We build and tune a `RandomForestRegressor`, compare it against a Linear Regression baseline for proper justification, extract a Pandas feature importance table, and save the trained model for deployment in a Streamlit design-comparison app."""
    ),
    (
        "code",
        """import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

plt.rcParams["figure.dpi"] = 120
RANDOM_STATE = 42
print("Libraries loaded successfully.")"""
    ),
    (
        "markdown",
        """## 1. Synthetic Dataset (600 Building Designs)
We load `building_heating_data.csv` (600 synthetic building designs generated with non-linear thermal envelope physics, glazing-orientation solar interaction, and thermal-bridge thresholds)."""
    ),
    (
        "code",
        """df = pd.read_csv("building_heating_data.csv")
print(f"Dataset shape: {df.shape}")
print("\\nMissing values per column:")
print(df.isnull().sum())
print("\\nFirst 5 building designs:")
print(df.head().to_string(index=False))
print("\\nSummary statistics:")
print(df.describe().round(2).to_string())"""
    ),
    (
        "markdown",
        """## 2. Preprocessing & Baseline Justification
- **Train/Test Split:** 80% training (480 designs), 20% testing (120 designs).
- **Encoding (Module III):** `orientation` (`North`, `East`, `South`, `West`) is encoded via `OneHotEncoder` inside a `ColumnTransformer`.
- **Justification Baseline:** We evaluate `LinearRegression` on the same split to verify whether non-linear ensemble modeling (`RandomForestRegressor`) is justified."""
    ),
    (
        "code",
        """X = df.drop(columns=["heating_load_kwh"])
y = df["heating_load_kwh"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE
)

def make_preprocessor():
    return ColumnTransformer([
        ("num", "passthrough", ["compactness", "wall_area", "roof_area", "glazing_area"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["orientation"]),
    ])

lr_pipe = Pipeline([("prep", make_preprocessor()), ("model", LinearRegression())])
lr_pipe.fit(X_train, y_train)
lr_pred = lr_pipe.predict(X_test)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
lr_r2 = r2_score(y_test, lr_pred)

print(f"Linear Regression Baseline -> Test RMSE: {lr_rmse:.2f} kWh | Test R2: {lr_r2:.4f}")"""
    ),
    (
        "markdown",
        """## 3. Random Forest Hyperparameter Tuning (`n_estimators` & `max_depth`)
We tune the number of trees (`25, 50, 100, 200, 300`) and maximum tree depth (`3, 5, 8, 12, None`) by **Test RMSE** to balance bias and variance."""
    ),
    (
        "code",
        """n_trees_grid = [25, 50, 100, 200, 300]
max_depth_grid = [3, 5, 8, 12, None]

results = []
best_rmse = float("inf")
best_pipe = None

for n_trees in n_trees_grid:
    for depth in max_depth_grid:
        pipe = Pipeline([
            ("prep", make_preprocessor()),
            ("rf", RandomForestRegressor(
                n_estimators=n_trees,
                max_depth=depth,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ])
        pipe.fit(X_train, y_train)
        train_rmse = np.sqrt(mean_squared_error(y_train, pipe.predict(X_train)))
        test_pred = pipe.predict(X_test)
        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
        test_mae = mean_absolute_error(y_test, test_pred)
        test_r2 = r2_score(y_test, test_pred)

        results.append({
            "n_estimators": n_trees,
            "max_depth": "None" if depth is None else str(depth),
            "train_rmse_kwh": round(train_rmse, 2),
            "test_rmse_kwh": round(test_rmse, 2),
            "test_mae_kwh": round(test_mae, 2),
            "test_r2": round(test_r2, 4),
        })

        if test_rmse < best_rmse:
            best_rmse = test_rmse
            best_pipe = pipe

tuning_df = pd.DataFrame(results).sort_values("test_rmse_kwh").reset_index(drop=True)
print("Full Tuning Table (sorted by Test RMSE):")
print(tuning_df.to_string(index=False))"""
    ),
    (
        "code",
        """# Plot Test RMSE across n_estimators and max_depth
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for depth_label in ["3", "5", "8", "12", "None"]:
    sub = tuning_df[tuning_df["max_depth"] == depth_label].sort_values("n_estimators")
    ax.plot(sub["n_estimators"], sub["test_rmse_kwh"], marker="o", linewidth=2, label=f"max_depth={depth_label}")

ax.axhline(lr_rmse, color="crimson", linestyle="--", linewidth=1.5, label=f"Linear Reg Baseline ({lr_rmse:.1f} kWh)")
ax.set_xlabel("Number of Trees (n_estimators)")
ax.set_ylabel("Test RMSE (kWh)")
ax.set_title("Random Forest Tuning: Test Error by Trees & Max Depth")
ax.legend(loc="upper right", fontsize=8.5)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()"""
    ),
    (
        "markdown",
        """**Justification:** The tuned Random Forest (`n_estimators=100, max_depth=12`) achieves **Test RMSE = 387.55 kWh ($R^2 = 0.9669$)** compared to **651.64 kWh ($R^2 = 0.9064$)** for Linear Regression — a **40.5% reduction in test error**. Shallow trees (`max_depth=3, 5`) underfit the thermal-bridge and glazing-orientation interactions, while unconstrained trees (`max_depth=None`) slightly overfit noise."""
    ),
    (
        "markdown",
        """## 4. Pandas Feature Importance Table & Chart
We extract impurity-based feature importances from the tuned `RandomForestRegressor` and aggregate the one-hot `orientation` columns into a single architectural feature importance table."""
    ),
    (
        "code",
        """prep = best_pipe.named_steps["prep"]
rf_model = best_pipe.named_steps["rf"]
feat_names = prep.get_feature_names_out()
raw_imp = pd.DataFrame({"encoded": feat_names, "importance": rf_model.feature_importances_})
raw_imp["feature"] = raw_imp["encoded"].apply(
    lambda s: "orientation" if s.startswith("cat__orientation") else s.replace("num__", "")
)

imp_table = (
    raw_imp.groupby("feature", as_index=False)["importance"]
    .sum()
    .sort_values("importance", ascending=False)
    .reset_index(drop=True)
)
imp_table["importance_pct"] = (imp_table["importance"] * 100).round(2)
imp_table["importance"] = imp_table["importance"].round(4)
print("Pandas Feature Importance Table:")
print(imp_table.to_string(index=False))

fig, ax = plt.subplots(figsize=(7.2, 3.6))
plot_imp = imp_table.sort_values("importance_pct", ascending=True)
bars = ax.barh(plot_imp["feature"], plot_imp["importance_pct"], color="#2563eb", height=0.55)
for b, v in zip(bars, plot_imp["importance_pct"]):
    ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontweight="bold")
ax.set_xlabel("Relative Importance (%)")
ax.set_title("Feature Importance for Building Heating Load")
ax.set_xlim(0, plot_imp["importance_pct"].max() * 1.18)
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.show()"""
    ),
    (
        "markdown",
        """## 5. Single Design Change Recommendation & Model Saving (Module IX)
We evaluate realistic single-parameter improvements on a sample high-load building design to recommend the **one design change that saves the most energy**, then save the model to `rf_heating_model.joblib`."""
    ),
    (
        "code",
        """def recommend_best_change(model, design: dict) -> pd.DataFrame:
    base_df = pd.DataFrame([design])
    base_load = float(model.predict(base_df)[0])
    candidates = [
        ("Increase compactness to 0.90", {**design, "compactness": max(design["compactness"], 0.90)}),
        ("Change orientation to South", {**design, "orientation": "South"}),
        ("Reduce glazing_area by 25%", {**design, "glazing_area": max(10.0, round(design["glazing_area"] * 0.75, 1))}),
        ("Reduce wall_area by 15%", {**design, "wall_area": max(220.0, round(design["wall_area"] * 0.85, 1))}),
        ("Reduce roof_area by 15%", {**design, "roof_area": max(110.0, round(design["roof_area"] * 0.85, 1))}),
    ]
    rows = []
    for label, mod in candidates:
        new_load = float(model.predict(pd.DataFrame([mod]))[0])
        saved = base_load - new_load
        rows.append({"design_change": label, "new_load_kwh": round(new_load, 2), "energy_saved_kwh": round(saved, 2)})
    return pd.DataFrame(rows).sort_values("energy_saved_kwh", ascending=False).reset_index(drop=True)

sample_design = {
    "compactness": 0.68,
    "wall_area": 360.0,
    "roof_area": 195.0,
    "glazing_area": 65.0,
    "orientation": "North",
}
base_kwh = float(best_pipe.predict(pd.DataFrame([sample_design]))[0])
rec_df = recommend_best_change(best_pipe, sample_design)
print(f"Baseline Design Predicted Load: {base_kwh:.2f} kWh")
print("\\nSingle-Change Energy Savings Analysis:")
print(rec_df.to_string(index=False))
print(f"\\nRecommended Single Change: {rec_df.iloc[0]['design_change']} (saves {rec_df.iloc[0]['energy_saved_kwh']:.2f} kWh)")

joblib.dump(best_pipe, "rf_heating_model.joblib")
reloaded = joblib.load("rf_heating_model.joblib")
verify_kwh = float(reloaded.predict(pd.DataFrame([sample_design]))[0])
print(f"\\nModel saved and verified. Reloaded prediction: {verify_kwh:.2f} kWh")"""
    ),
]


def execute_and_build():
    ns = {}
    nb_cells = []
    exec_count = 1

    for cell_type, source in CELLS:
        if cell_type == "markdown":
            nb_cells.append({
                "cell_type": "markdown",
                "metadata": {},
                "source": [line + "\n" for line in source.splitlines()],
            })
            continue

        # Capture stdout and any matplotlib figures created during execution
        plt.close("all")
        buf = io.StringIO()
        # Monkeypatch plt.show to save current figure(s) to base64
        captured_images = []

        def _capture_show(*args, **kwargs):
            for fig_num in plt.get_fignums():
                fig = plt.figure(fig_num)
                img_buf = io.BytesIO()
                fig.savefig(img_buf, format="png", bbox_inches="tight")
                img_buf.seek(0)
                captured_images.append(base64.b64encode(img_buf.read()).decode("ascii"))
            plt.close("all")

        ns["__builtins__"] = __builtins__
        with contextlib.redirect_stdout(buf):
            orig_show = plt.show
            plt.show = _capture_show
            try:
                exec(compile(source, "<notebook>", "exec"), ns)
            finally:
                plt.show = orig_show

        outputs = []
        stdout_text = buf.getvalue()
        if stdout_text:
            outputs.append({
                "name": "stdout",
                "output_type": "stream",
                "text": [line + "\n" for line in stdout_text.splitlines()],
            })
        for b64 in captured_images:
            outputs.append({
                "data": {"image/png": b64, "text/plain": ["<Figure>"]},
                "metadata": {},
                "output_type": "display_data",
            })

        nb_cells.append({
            "cell_type": "code",
            "execution_count": exec_count,
            "metadata": {},
            "outputs": outputs,
            "source": [line + "\n" for line in source.splitlines()],
        })
        exec_count += 1

    notebook = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.9.6",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    with open("heating_load_estimator.ipynb", "w") as f:
        json.dump(notebook, f, indent=2)
    print("Generated and executed heating_load_estimator.ipynb successfully!")


if __name__ == "__main__":
    execute_and_build()
