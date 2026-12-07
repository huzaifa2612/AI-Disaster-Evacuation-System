import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)

from train_classifiers import load_split

ROOT = Path(__file__).resolve().parent

# Water depth target hai, is liye inputs mein shamil nahi.
INPUTS = ["rainfall_mm", "route_access_ratio"]
TARGET = "water_depth_m"


def train_regression():
    metadata = json.loads(
        (ROOT / "ml_data" / "metadata.json").read_text(encoding="utf-8")
    )

    train = load_split("train", metadata)
    validation = load_split("validation", metadata)

    assert set(train["scenario_id"]).isdisjoint(
        validation["scenario_id"]
    )
    assert TARGET not in INPUTS

    X_train = train[INPUTS]
    y_train = train[TARGET]

    X_val = validation[INPUTS]
    y_val = validation[TARGET]

    models = {
        # Comparison: training depths ka average hamesha predict karo.
        "mean_baseline": DummyRegressor(strategy="mean"),

        "linear_regression": LinearRegression(),

        "decision_tree": DecisionTreeRegressor(
            max_depth=4,
            min_samples_leaf=10,
            random_state=42,
        ),
    }

    folder = ROOT / "models" / "regression"
    folder.mkdir(parents=True, exist_ok=True)

    rows = []
    predictions = validation[
        ["scenario_id", "observation_id", TARGET]
    ].copy()

    for name, model in models.items():
        # Learning sirf training data par.
        model.fit(X_train, y_train)

        # Hamare synthetic data ki depth range: 0–3 metres.
        prediction = np.clip(model.predict(X_val), 0, 3)
        predictions[name] = prediction

        rows.append({
            "Model": name,
            "MAE_m": float(mean_absolute_error(y_val, prediction)),
            "RMSE_m": float(root_mean_squared_error(y_val, prediction)),
            "R2": float(r2_score(y_val, prediction)),
        })

        joblib.dump(
            {
                "model": model,
                "features": INPUTS,
                "target": TARGET,
                "prediction_bounds": [0, 3],
            },
            folder / f"{name}.joblib",
        )

    table = pd.DataFrame(rows)

    table.to_csv(
        folder / "validation_metrics.csv", index=False
    )
    predictions.to_csv(
        folder / "validation_predictions.csv", index=False
    )

    details = {
        "source": "SYNTHETIC simulation; not a real flood forecast",
        "features": INPUTS,
        "target": TARGET,
        "prediction_bounds": [0, 3],
        "evaluation_split": "validation",
        "test_evaluated": False,
        "data_hashes": {
            name: metadata["files"][name]["sha256"]
            for name in ("train", "validation")
        },
    }

    (folder / "experiment.json").write_text(
        json.dumps(details, indent=2),
        encoding="utf-8",
    )

    print("Source: SYNTHETIC simulation")
    print("Inputs: rainfall_mm, route_access_ratio")
    print("Target: water_depth_m (excluded from inputs)")
    print(table.round(3).to_string(index=False))
    print("Saved in:", folder)
    print("Test set remains reserved. Not a real flood forecast.")


if __name__ == "__main__":
    train_regression()