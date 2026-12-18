"""
Case Study 109: Random Forest Building Heating Load Estimator
Generates synthetic dataset of 600 building designs, tunes RandomForestRegressor
over n_estimators and max_depth by test error, computes feature importances,
and saves the best model pipeline.
"""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RANDOM_STATE = 42
N_SAMPLES = 600


def generate_building_dataset(n_samples: int = N_SAMPLES, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate a physically grounded synthetic dataset of building designs."""
    rng = np.random.default_rng(seed)

    compactness = np.round(rng.uniform(0.60, 0.98, n_samples), 3)
    wall_area = np.round(rng.uniform(220.0, 440.0, n_samples), 1)
    roof_area = np.round(rng.uniform(110.0, 240.0, n_samples), 1)
    glazing_area = np.round(rng.uniform(10.0, 95.0, n_samples), 1)
    orientations = rng.choice(["North", "East", "South", "West"], size=n_samples, p=[0.25, 0.25, 0.25, 0.25])

    # Orientation thermal factor: South gets passive solar gain (-), North loses most (+)
    is_north = (orientations == "North").astype(float)
    is_south = (orientations == "South").astype(float)
    is_east_west = ((orientations == "East") | (orientations == "West")).astype(float)

    # Non-linear building thermal physics model (kWh annual heating load)
    # 1. Non-linear compactness effect (quadratic + sharp thermal-bridge regime below 0.74)
    compact_factor = 1.65 - 1.25 * (compactness ** 2)
    thermal_bridge = np.where(compactness < 0.74, 1450.0, 0.0) + np.where(compactness > 0.88, -650.0, 0.0)

    # 2. Envelope conduction loss (wall + roof) with non-linear surface-to-volume scaling
    envelope_loss = (6.8 * wall_area + 9.2 * roof_area) * compact_factor

    # 3. Strong non-linear glazing x orientation interaction:
    #    - North glazing causes steep quadratic heat loss
    #    - South glazing provides passive solar gain up to ~55 m2, then diminishes
    #    - East/West glazing has moderate non-linear loss
    glazing_effect = (
        is_north * (28.0 * glazing_area + 0.28 * (glazing_area ** 2))
        + is_south * (-12.0 * np.minimum(glazing_area, 55.0) + 18.0 * np.maximum(glazing_area - 55.0, 0.0))
        + is_east_west * (14.0 * glazing_area + 0.08 * (glazing_area ** 2))
    )

    # 4. Roof x Wall thermal coupling regime when both exceed thresholds
    coupling_penalty = np.where((wall_area > 340.0) & (roof_area > 180.0), 750.0, 0.0)

    noise = rng.normal(0.0, 95.0, n_samples)
    heating_load_kwh = np.round(
        np.clip(envelope_loss + thermal_bridge + glazing_effect + coupling_penalty + noise, 900.0, None),
        2,
    )

    df = pd.DataFrame({
        "compactness": compactness,
        "wall_area": wall_area,
        "roof_area": roof_area,
        "glazing_area": glazing_area,
        "orientation": orientations,
        "heating_load_kwh": heating_load_kwh,
    })
    return df


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing transformer for numeric and categorical features."""
    numeric_features = ["compactness", "wall_area", "roof_area", "glazing_area"]
    categorical_features = ["orientation"]
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ]
    )


def main() -> None:
    df = generate_building_dataset()
    df.to_csv("building_heating_data.csv", index=False)
    print(f"Saved building_heating_data.csv with shape {df.shape}")

    X = df.drop(columns=["heating_load_kwh"])
    y = df["heating_load_kwh"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    # Baseline Linear Regression for justification comparison
    lr_pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("model", LinearRegression()),
    ])
    lr_pipe.fit(X_train, y_train)
    lr_pred = lr_pipe.predict(X_test)
    lr_rmse = float(np.sqrt(mean_squared_error(y_test, lr_pred)))
    lr_r2 = float(r2_score(y_test, lr_pred))
    print(f"Linear Regression Baseline -> Test RMSE: {lr_rmse:.2f} kWh | R2: {lr_r2:.4f}")

    # Hyperparameter tuning grid: n_estimators x max_depth
    n_trees_grid = [25, 50, 100, 200, 300]
    max_depth_grid = [3, 5, 8, 12, None]

    tuning_rows = []
    best_rmse = float("inf")
    best_pipe = None
    best_params = {}

    for n_trees in n_trees_grid:
        for depth in max_depth_grid:
            pipe = Pipeline([
                ("prep", build_preprocessor()),
                ("rf", RandomForestRegressor(
                    n_estimators=n_trees,
                    max_depth=depth,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                )),
            ])
            pipe.fit(X_train, y_train)
            train_pred = pipe.predict(X_train)
            test_pred = pipe.predict(X_test)

            train_rmse = float(np.sqrt(mean_squared_error(y_train, train_pred)))
            test_rmse = float(np.sqrt(mean_squared_error(y_test, test_pred)))
            test_mae = float(mean_absolute_error(y_test, test_pred))
            test_r2 = float(r2_score(y_test, test_pred))

            tuning_rows.append({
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
                best_params = {
                    "n_estimators": n_trees,
                    "max_depth": "None" if depth is None else depth,
                    "train_rmse_kwh": round(train_rmse, 2),
                    "test_rmse_kwh": round(test_rmse, 2),
                    "test_mae_kwh": round(test_mae, 2),
                    "test_r2": round(test_r2, 4),
                }

    tuning_df = pd.DataFrame(tuning_rows).sort_values("test_rmse_kwh").reset_index(drop=True)
    tuning_df.to_csv("tuning_results.csv", index=False)
    print("\nTop 5 Hyperparameter Configurations (by Test RMSE):")
    print(tuning_df.head(5).to_string(index=False))

    # Save best model
    joblib.dump(best_pipe, "rf_heating_model.joblib")
    print(f"\nSaved best model to rf_heating_model.joblib: {best_params}")

    # Feature importance table (aggregated for orientation)
    prep = best_pipe.named_steps["prep"]
    rf = best_pipe.named_steps["rf"]
    feature_names = prep.get_feature_names_out()
    importances = rf.feature_importances_

    raw_imp_df = pd.DataFrame({
        "encoded_feature": feature_names,
        "importance": importances,
    })

    # Map back to original 5 architectural features
    def map_feature(name: str) -> str:
        if name.startswith("num__"):
            return name.replace("num__", "")
        if name.startswith("cat__orientation"):
            return "orientation"
        return name

    raw_imp_df["feature"] = raw_imp_df["encoded_feature"].apply(map_feature)
    imp_df = (
        raw_imp_df.groupby("feature", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    imp_df["importance_pct"] = (imp_df["importance"] * 100).round(2)
    imp_df["importance"] = imp_df["importance"].round(4)
    imp_df.to_csv("feature_importance.csv", index=False)
    print("\nFeature Importance Table:")
    print(imp_df.to_string(index=False))

    # Save metadata summary for app & reports
    metadata = {
        "n_samples": len(df),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "linear_baseline_rmse_kwh": round(lr_rmse, 2),
        "linear_baseline_r2": round(lr_r2, 4),
        "best_params": best_params,
        "feature_importance": imp_df.to_dict(orient="records"),
    }
    with open("model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # Generate dark-themed feature importance chart for reports/slides
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(7.5, 4.0), facecolor="#111215")
    ax.set_facecolor("#16181d")
    plot_df = imp_df.sort_values("importance_pct", ascending=True)
    colors = ["#475569", "#64748b", "#38bdf8", "#818cf8", "#22c55e"]
    bars = ax.barh(plot_df["feature"], plot_df["importance_pct"], color=colors[: len(plot_df)], height=0.58)
    for bar, val in zip(bars, plot_df["importance_pct"]):
        ax.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", color="#e2e8f0", fontsize=10, fontweight="bold")
    ax.set_xlabel("Relative Importance (%)", color="#94a3b8", fontsize=10)
    ax.set_title("Random Forest Feature Importance — Heating Load (kWh)", color="#f8fafc", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlim(0, max(plot_df["importance_pct"]) * 1.18)
    ax.grid(axis="x", linestyle="--", alpha=0.2, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=200, facecolor="#111215")
    plt.close(fig)

    # Also generate light-themed chart for the university PDF report
    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(7.2, 3.6), facecolor="#ffffff")
    ax.set_facecolor("#f8fafc")
    bars = ax.barh(plot_df["feature"], plot_df["importance_pct"], color=["#94a3b8", "#64748b", "#0284c7", "#4f46e5", "#16a34a"], height=0.56)
    for bar, val in zip(bars, plot_df["importance_pct"]):
        ax.text(val + 0.8, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", color="#1e293b", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Relative Importance (%)", color="#334155", fontsize=9.5)
    ax.set_title("Feature Importance for Building Heating Load (Random Forest)", color="#0f172a", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlim(0, max(plot_df["importance_pct"]) * 1.18)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#cbd5e1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("feature_importance_light.png", dpi=200, facecolor="#ffffff")
    plt.close(fig)


if __name__ == "__main__":
    main()
