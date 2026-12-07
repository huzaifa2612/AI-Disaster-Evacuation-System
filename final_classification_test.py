import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import classification_report, confusion_matrix

from generate_ml_data import FEATURES, LABELS
from simple_ann import SimpleANN
from train_classifiers import load_split

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    metadata = read_json(ROOT / "ml_data" / "metadata.json")
    classical = read_json(ROOT / "models" / "selection.json")
    ann_folder = ROOT / "models" / "ann"
    custom = read_json(ann_folder / "validation_results.json")
    library = read_json(ann_folder / "library_validation_results.json")

    trained_version = classical["versions"]["scikit-learn"]
    if sklearn.__version__ != trained_version:
        raise ValueError(
            f"Use training scikit-learn version {trained_version}; "
            f"current version is {sklearn.__version__}."
        )

    splits = metadata["split_scenarios"]
    for a, b in [("train", "validation"), ("train", "test"),
                 ("validation", "test")]:
        if not set(splits[a]).isdisjoint(splits[b]):
            raise ValueError("Scenario overlap between dataset splits.")

    for record in (classical, custom, library):
        if record["features"] != FEATURES or record["labels"] != LABELS:
            raise ValueError("Model schema mismatch.")
        for split in ("train", "validation"):
            if record["data_hashes"][split] != metadata["files"][split]["sha256"]:
                raise ValueError("Validation results belong to different data.")

    data_hashes = {}
    for split in ("train", "validation", "test"):
        actual = digest(ROOT / "ml_data" / f"{split}.csv")
        if actual != metadata["files"][split]["sha256"]:
            raise ValueError(f"Dataset changed: {split}.")
        data_hashes[split] = actual

    reports = {
        name: details["report"]
        for name, details in classical["validation_details"].items()
    }
    reports["custom_ann"] = custom["validation_report"]
    reports["library_ann"] = library["validation_report"]

    def validation_score(name):
        report = reports[name]
        return (report["macro avg"]["f1-score"],
                report["High"]["recall"], report["accuracy"])

    selected = max(sorted(reports), key=validation_score)
    model_files = {
        name: ROOT / "models" / f"{name}.joblib"
        for name in classical["validation_details"]
    }
    model_files["library_ann"] = ann_folder / "library_ann.joblib"
    artifacts = list(model_files.values()) + [
        ann_folder / "weights.npz", ann_folder / "scaler.joblib"
    ]
    frozen = {
        "selected_model": selected,
        "selection_rule": "Validation MacroF1, then HighRecall, then accuracy; alphabetical tie-break.",
        "validation_scores": {
            name: list(validation_score(name)) for name in sorted(reports)
        },
        "data_hashes": data_hashes,
        "artifact_hashes": {
            path.relative_to(ROOT).as_posix(): digest(path)
            for path in artifacts
        },
        "features": FEATURES,
        "labels": LABELS,
        "architecture": custom["architecture"],
        "training_scikit_learn": trained_version,
    }

    folder = ROOT / "models" / "final_classification"
    folder.mkdir(parents=True, exist_ok=True)
    freeze_path = folder / "selection_frozen.json"
    if freeze_path.exists():
        if read_json(freeze_path) != frozen:
            raise ValueError("Frozen experiment changed. Keep existing final results for review.")
    else:
        # Test labels abhi read nahi hue. Selection yahan freeze hoti hai.
        with freeze_path.open("x", encoding="utf-8") as handle:
            json.dump(frozen, handle, indent=2)

    result_path = folder / "test_results.json"
    if result_path.exists():
        result = read_json(result_path)
        if result["frozen_experiment"] != frozen:
            raise ValueError("Saved test results do not match this experiment.")
        print("Existing final results loaded; models were not retrained.")
    else:
        test = load_split("test", metadata)
        X, y = test[FEATURES], test["risk_class"]
        predictions = {
            name: joblib.load(path).predict(X)
            for name, path in model_files.items()
        }

        inputs, hidden, outputs = custom["architecture"]
        ann = SimpleANN(inputs=inputs, hidden=hidden, outputs=outputs)
        with np.load(ann_folder / "weights.npz", allow_pickle=False) as saved:
            for name, expected in ann.params.items():
                values = saved[name]
                if values.shape != expected.shape or not np.isfinite(values).all():
                    raise ValueError("Invalid ANN weights.")
                ann.params[name] = values.copy()
        scaler = joblib.load(ann_folder / "scaler.joblib")
        predictions["custom_ann"] = np.asarray(LABELS)[ann.predict(scaler.transform(X))]

        rows, details = [], {}
        for name in sorted(predictions):
            prediction = predictions[name]
            if len(prediction) != len(y) or not set(prediction).issubset(LABELS):
                raise ValueError(f"Invalid predictions: {name}.")
            report = classification_report(
                y, prediction, labels=LABELS, output_dict=True, zero_division=0
            )
            rows.append({
                "Model": name,
                "TestAcc": report["accuracy"],
                "MacroF1": report["macro avg"]["f1-score"],
                "HighRecall": report["High"]["recall"],
            })
            details[name] = {
                "report": report,
                "confusion_matrix": confusion_matrix(y, prediction, labels=LABELS).tolist(),
            }

        result = {
            "source": "SYNTHETIC simulation; not real disaster reliability",
            "evaluation_split": "test",
            "test_rows": len(test),
            "test_scenarios": int(test["scenario_id"].nunique()),
            "frozen_experiment": frozen,
            "metrics": rows,
            "details": details,
        }
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    table = pd.DataFrame(result["metrics"])
    table.to_csv(folder / "test_metrics.csv", index=False)
    print("Source: SYNTHETIC held-out test set")
    print("Selected BEFORE test:", selected)
    print("Test rows:", result["test_rows"], "| Scenarios:", result["test_scenarios"])
    print(table.round(4).to_string(index=False))
    print("Saved in:", folder)
    print("No fitting or model reselection on test data.")


if __name__ == "__main__":
    main()
