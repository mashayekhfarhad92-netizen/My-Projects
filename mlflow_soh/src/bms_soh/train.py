import argparse
import os

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def generate_synthetic_battery_data(n_samples: int, random_state: int) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    cycle_count = rng.integers(1, 1200, size=n_samples)

    avg_temperature_c = rng.normal(30, 7, size=n_samples)
    max_temperature_c = avg_temperature_c + rng.normal(8, 3, size=n_samples)

    charge_c_rate = rng.uniform(0.3, 2.0, size=n_samples)
    discharge_c_rate = rng.uniform(0.3, 3.0, size=n_samples)

    internal_resistance_mohm = (
        35
        + 0.025 * cycle_count
        + 0.4 * np.maximum(avg_temperature_c - 25, 0)
        + 2.0 * charge_c_rate
        + rng.normal(0, 3, size=n_samples)
    )

    soh_percent = (
        100
        - 0.018 * cycle_count
        - 0.20 * np.maximum(avg_temperature_c - 25, 0)
        - 1.5 * np.maximum(charge_c_rate - 1.0, 0)
        - 1.0 * np.maximum(discharge_c_rate - 1.5, 0)
        - 0.08 * np.maximum(internal_resistance_mohm - 40, 0)
        + rng.normal(0, 1.5, size=n_samples)
    )

    soh_percent = np.clip(soh_percent, 60, 100)

    return pd.DataFrame(
        {
            "cycle_count": cycle_count,
            "avg_temperature_c": avg_temperature_c,
            "max_temperature_c": max_temperature_c,
            "charge_c_rate": charge_c_rate,
            "discharge_c_rate": discharge_c_rate,
            "internal_resistance_mohm": internal_resistance_mohm,
            "soh_percent": soh_percent,
        }
    )


def save_prediction_plot(y_true, y_pred, output_path: str) -> None:
    plt.figure()
    plt.scatter(y_true, y_pred, alpha=0.7)
    plt.xlabel("True SOH (%)")
    plt.ylabel("Predicted SOH (%)")
    plt.title("Battery SOH Prediction")

    min_value = min(y_true.min(), y_pred.min())
    max_value = max(y_true.max(), y_pred.max())
    plt.plot([min_value, max_value], [min_value, max_value], linestyle="--")

    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)

    args = parser.parse_args()

    df = generate_synthetic_battery_data(
        n_samples=args.n_samples,
        random_state=args.random_state,
    )

    features = [
        "cycle_count",
        "avg_temperature_c",
        "max_temperature_c",
        "charge_c_rate",
        "discharge_c_rate",
        "internal_resistance_mohm",
    ]

    target = "soh_percent"

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    mlflow.set_experiment("bms-soh-estimation")

    run_name = f"rf_trees_{args.n_estimators}_depth_{args.max_depth}"

    with mlflow.start_run(run_name=run_name):
        model = RandomForestRegressor(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            random_state=args.random_state,
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = mean_squared_error(y_test, y_pred) ** 0.5
        r2 = r2_score(y_test, y_pred)

        mlflow.log_param("project", "battery-bms-soh-estimation")
        mlflow.log_param("problem_type", "regression")
        mlflow.log_param("target", target)
        mlflow.log_param("model_type", "RandomForestRegressor")
        mlflow.log_param("n_samples", args.n_samples)
        mlflow.log_param("n_estimators", args.n_estimators)
        mlflow.log_param("max_depth", args.max_depth)
        mlflow.log_param("test_size", args.test_size)
        mlflow.log_param("random_state", args.random_state)

        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)

        os.makedirs("artifacts", exist_ok=True)

        data_path = "artifacts/synthetic_battery_data.csv"
        plot_path = "artifacts/soh_predictions.png"

        df.to_csv(data_path, index=False)
        save_prediction_plot(y_test, y_pred, plot_path)

        mlflow.log_artifact(data_path)
        mlflow.log_artifact(plot_path)

        mlflow.sklearn.log_model(
            sk_model=model,
            name="soh_model",
            input_example=X_test.head(3),
        )

        print("Run finished.")
        print(f"MAE:  {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R2:   {r2:.4f}")


if __name__ == "__main__":
    main()