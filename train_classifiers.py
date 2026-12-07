import hashlib
import json
import platform
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from generate_ml_data import FEATURES, LABELS

ROOT = Path(__file__).resolve().parent


def load_split(name, metadata):
    path = ROOT / "ml_data" / f"{name}.csv"
    actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_hash != metadata["files"][name]["sha256"]:
        raise ValueError(f"{name}.csv changed after dataset generation.")

    frame = pd.read_csv(path)
    if set(frame["scenario_id"]) != set(metadata["split_scenarios"][name]):
        raise ValueError(f"{name}: scenario IDs do not match metadata.")
    if set(frame["risk_class"]) != set(LABELS):
        raise ValueError(f"{name}: risk classes are invalid.")
    if not np.isfinite(frame[FEATURES].to_numpy()).all():
        raise ValueError(f"{name}: missing or invalid feature values.")
    return frame


def train_models():
    metadata = json.loads(
        (ROOT / "ml_data" / "metadata.json").read_text(encoding="utf-8")
    )
    if metadata["features"] != FEATURES or metadata["target"] != "risk_class":
        raise ValueError("Dataset schema does not match this training code.")

    train = load_split("train", metadata)
    validation = load_split("validation", metadata)
    assert set(train["scenario_id"]).isdisjoint(validation["scenario_id"])

    X_train, y_train = train[FEATURES], train["risk_class"]
    X_validation = validation[FEATURES]
    y_validation = validation["risk_class"]

    # Scalers learn their parameters only during model.fit(X_train, y_train).
    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=5, random_state=42
        ),
        "naive_bayes": make_pipeline(StandardScaler(), GaussianNB()),
        "knn": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=7)
        ),
    }

    folder = ROOT / "models"
    folder.mkdir(exist_ok=True)
    rows, details = [], {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        train_prediction = model.predict(X_train)
        prediction = model.predict(X_validation)

        report = classification_report(
            y_validation, prediction, labels=LABELS,
            output_dict=True, zero_division=0
        )
        rows.append({
            "Model": name,
            "TrainAcc": float(accuracy_score(y_train, train_prediction)),
            "ValAcc": float(accuracy_score(y_validation, prediction)),
            "MacroF1": float(report["macro avg"]["f1-score"]),
            "HighRecall": float(report["High"]["recall"]),
        })
        details[name] = {
            "report": report,
            "confusion_matrix": confusion_matrix(
                y_validation, prediction, labels=LABELS
            ).tolist(),
        }
        joblib.dump(model, folder / f"{name}.joblib")

    best = max(
        rows, key=lambda row: (row["MacroF1"], row["HighRecall"], row["ValAcc"])
    )["Model"]

    table = pd.DataFrame(rows)
    table.to_csv(folder / "validation_metrics.csv", index=False)

    results = {
        "source": metadata["source"],
        "evaluation_split": "validation",
        "test_evaluated": False,
        "features": FEATURES,
        "labels": LABELS,
        "selected_model": best,
        "model_file": f"{best}.joblib",
        "selection_rule": "Highest MacroF1, then HighRecall, then ValAcc.",
        "data_hashes": {
            name: metadata["files"][name]["sha256"]
            for name in ("train", "validation")
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "validation_details": details,
    }
    (folder / "selection.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    print(table.round(3).to_string(index=False))
    print("Selected:", best)
    print("Models and validation results saved in:", folder)
    print("Test set reserved for final evaluation.")
    return models, table, results


if __name__ == "__main__":
    train_models()