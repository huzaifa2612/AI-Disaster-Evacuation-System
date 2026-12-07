"""Final synthetic regression and one-step sequence evaluation; no training."""
import hashlib
import json
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from train_classifiers import load_split
from train_rnn import load_windows, FEATURES as SEQUENCE_FEATURES, WINDOW
from simple_rnn import SimpleRNN

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_data(folder, split_key, experiment):
    metadata = read_json(ROOT / folder / "metadata.json")
    splits = metadata[split_key]
    for a, b in combinations(("train", "validation", "test"), 2):
        if not set(splits[a]).isdisjoint(splits[b]):
            raise ValueError(f"Overlapping splits: {folder}.")
    for name in ("train", "validation", "test"):
        expected = metadata["files"][name]["sha256"]
        if sha256(ROOT / folder / f"{name}.csv") != expected:
            raise ValueError(f"Dataset changed: {folder}/{name}.csv.")
        if name != "test" and experiment["data_hashes"][name] != expected:
            raise ValueError(f"Training/validation provenance mismatch: {folder}.")
    return metadata


def best_validation(path, expected_models):
    table = pd.read_csv(path)
    if (len(table) != len(expected_models)
            or set(table["Model"]) != set(expected_models)
            or not np.isfinite(table[["MAE_m", "RMSE_m", "R2"]]).all().all()):
        raise ValueError("Unexpected validation comparison.")
    # Rule fixed before test: lowest validation RMSE, then MAE, then name.
    return str(table.sort_values(["RMSE_m", "MAE_m", "Model"]).iloc[0]["Model"])


def metrics(name, actual, prediction):
    prediction = np.asarray(prediction, dtype=float)
    if prediction.shape != np.asarray(actual).shape or not np.isfinite(prediction).all():
        raise ValueError(f"Invalid predictions: {name}.")
    return {
        "Model": name,
        "MAE_m": float(mean_absolute_error(actual, prediction)),
        "RMSE_m": float(root_mean_squared_error(actual, prediction)),
        "R2": float(r2_score(actual, prediction)),
    }


def main():
    reg_folder = ROOT / "models" / "regression"
    rnn_folder = ROOT / "models" / "rnn"
    reg = read_json(reg_folder / "experiment.json")
    sequence = read_json(rnn_folder / "experiment.json")
    version = read_json(ROOT / "models" / "selection.json")["versions"]["scikit-learn"]
    if sklearn.__version__ != version:
        raise ValueError(f"Use training scikit-learn version {version}; current={sklearn.__version__}.")
    if reg["features"] != ["rainfall_mm", "route_access_ratio"] or reg["target"] != "water_depth_m":
        raise ValueError("Regression schema changed.")
    if sequence["features"] != SEQUENCE_FEATURES or sequence["window"] != WINDOW:
        raise ValueError("Sequence schema changed.")

    ml_metadata = check_data("ml_data", "split_scenarios", reg)
    sequence_metadata = check_data("sequence_data", "split_events", sequence)
    reg_names = ["mean_baseline", "linear_regression", "decision_tree"]
    sequence_names = ["persistence_baseline", "rnn"]
    selected_reg = best_validation(reg_folder / "validation_metrics.csv", reg_names)
    selected_sequence = best_validation(rnn_folder / "validation_comparison.csv", sequence_names)

    files = [reg_folder / f"{name}.joblib" for name in reg_names] + [
        reg_folder / "experiment.json", reg_folder / "validation_metrics.csv",
        rnn_folder / "weights.npz", rnn_folder / "scalers.joblib",
        rnn_folder / "experiment.json", rnn_folder / "validation_comparison.csv",
        ROOT / "simple_rnn.py", ROOT / "train_rnn.py",
        ROOT / "train_classifiers.py", Path(__file__).resolve(),
        ROOT / "ml_data" / "metadata.json", ROOT / "sequence_data" / "metadata.json",
    ]
    frozen = {
        "selected_regression": selected_reg,
        "selected_sequence_model": selected_sequence,
        "selection_rule": "Lowest validation RMSE, then MAE, then alphabetical name.",
        "sequence_evaluation": "One-step prediction using observed past values; not recursive forecasting.",
        "training_scikit_learn": version,
        "artifact_hashes": {p.relative_to(ROOT).as_posix(): sha256(p) for p in files},
        "data_hashes": {
            folder: {name: meta["files"][name]["sha256"]
                     for name in ("train", "validation", "test")}
            for folder, meta in [("ml_data", ml_metadata), ("sequence_data", sequence_metadata)]
        },
    }
    folder = ROOT / "models" / "final_numeric"
    folder.mkdir(parents=True, exist_ok=True)
    freeze_path = folder / "selection_frozen.json"
    if freeze_path.exists():
        if read_json(freeze_path) != frozen:
            raise ValueError("Frozen experiment changed. Keep existing results for review.")
    else:
        # Test labels/targets have not been parsed yet.
        with freeze_path.open("x", encoding="utf-8") as handle:
            json.dump(frozen, handle, indent=2)

    result_path = folder / "test_results.json"
    if result_path.exists():
        result = read_json(result_path)
        if result["frozen_experiment"] != frozen:
            raise ValueError("Saved results do not match this experiment.")
        print("Existing final results loaded; models were not retrained.")
    else:
        test = load_split("test", ml_metadata)
        reg_predictions = test[["scenario_id", "observation_id", reg["target"]]].copy()
        reg_rows = []
        for name in reg_names:
            saved = joblib.load(reg_folder / f"{name}.joblib")
            for field in ("features", "target", "prediction_bounds"):
                if saved[field] != reg[field]:
                    raise ValueError(f"Saved regression schema mismatch: {name}.")
            prediction = np.clip(
                saved["model"].predict(test[reg["features"]]), *reg["prediction_bounds"]
            )
            reg_rows.append(metrics(name, test[reg["target"]], prediction))
            reg_predictions[name] = prediction

        X, y, events, steps = load_windows("test", sequence_metadata)
        baseline = X[:, -1, 1].copy()
        scalers = joblib.load(rnn_folder / "scalers.joblib")
        scaled = scalers["input"].transform(X.reshape(-1, len(SEQUENCE_FEATURES))).reshape(X.shape)
        model = SimpleRNN(inputs=len(SEQUENCE_FEATURES), hidden=sequence["hidden_units"])
        with np.load(rnn_folder / "weights.npz", allow_pickle=False) as saved:
            for name, expected in model.params.items():
                value = saved[name]
                if value.shape != expected.shape or not np.isfinite(value).all():
                    raise ValueError("Invalid RNN weights.")
                model.params[name] = value.copy()
        prediction = scalers["target"].inverse_transform(model.predict(scaled)[:, None]).ravel()
        sequence_rows = [metrics("persistence_baseline", y, baseline), metrics("rnn", y, prediction)]
        sequence_predictions = pd.DataFrame({
            "event_id": events, "target_step": steps, "actual_depth_m": y,
            "persistence_baseline": baseline, "rnn": prediction,
        })
        reg_predictions.to_csv(folder / "regression_predictions.csv", index=False)
        sequence_predictions.to_csv(folder / "sequence_predictions.csv", index=False)
        result = {
            "source": "SYNTHETIC simulation; not real flood forecasting",
            "evaluation_split": "test",
            "frozen_experiment": frozen,
            "regression": {"rows": len(test), "scenarios": int(test["scenario_id"].nunique()), "metrics": reg_rows},
            "sequence": {"windows": len(y), "events": len(set(events)), "metrics": sequence_rows},
        }
        result_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")

    print("Source: SYNTHETIC held-out test sets")
    print("Regression selected BEFORE test:", selected_reg)
    print("Regression test rows:", result["regression"]["rows"], "| Scenarios:", result["regression"]["scenarios"])
    reg_table = pd.DataFrame(result["regression"]["metrics"])
    reg_table.to_csv(folder / "regression_test_metrics.csv", index=False)
    print(reg_table.round(4).to_string(index=False))
    print("\nSequence model selected BEFORE test:", selected_sequence)
    print("Sequence test windows:", result["sequence"]["windows"], "| Events:", result["sequence"]["events"])
    sequence_table = pd.DataFrame(result["sequence"]["metrics"])
    sequence_table.to_csv(folder / "sequence_test_metrics.csv", index=False)
    print(sequence_table.round(4).to_string(index=False))
    print("Sequence evaluation: one step ahead using observed past values.")
    print("No training or model reselection on test data.")
    print("Saved in:", folder)


if __name__ == "__main__":
    main()
