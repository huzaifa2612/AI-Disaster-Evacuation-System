import json
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix

from generate_ml_data import FEATURES, LABELS
from train_classifiers import load_split

ROOT = Path(__file__).resolve().parent


def compare_ann():
    def read_json(path):
        return json.loads(path.read_text(encoding="utf-8"))

    folder = ROOT / "models" / "ann"
    metadata = read_json(ROOT / "ml_data" / "metadata.json")
    classical = read_json(ROOT / "models" / "selection.json")
    custom = read_json(folder / "validation_results.json")

    # Purane results aur current dataset match hone chahiye.
    for record in (classical, custom):
        if record["features"] != FEATURES or record["labels"] != LABELS:
            raise ValueError("Model features or labels do not match.")

        for split in ("train", "validation"):
            if record["data_hashes"][split] != metadata["files"][split]["sha256"]:
                raise ValueError(
                    "Dataset changed. Existing results do not match."
                )

    train = load_split("train", metadata)
    validation = load_split("validation", metadata)

    assert set(train["scenario_id"]).isdisjoint(
        validation["scenario_id"]
    )

    # Apni ANN jaisa 5-input, 4-hidden, 3-output structure.
    # Library ka training method different hai.
    library_ann = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(4,),
            activation="tanh",
            solver="lbfgs",
            alpha=0.01,
            max_iter=1000,
            random_state=42,
            early_stopping=False,
        ),
    )

    # Scaling aur training sirf training split par.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        library_ann.fit(
            train[FEATURES],
            train["risk_class"],
        )

    messages = [str(item.message) for item in caught]

    for message in messages:
        print("Training warning:", message)

    prediction = library_ann.predict(validation[FEATURES])

    report = classification_report(
        validation["risk_class"],
        prediction,
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        validation["risk_class"],
        prediction,
        labels=LABELS,
    )

    # Pehle actual runs ke saved results bhi comparison mein lao.
    chosen = classical["selected_model"]

    reports = {
        chosen: classical["validation_details"][chosen]["report"],
        "custom_ann": custom["validation_report"],
        "library_ann": report,
    }

    rows = []

    for name, result in reports.items():
        rows.append({
            "Model": name,
            "ValAcc": result["accuracy"],
            "MacroF1": result["macro avg"]["f1-score"],
            "HighRecall": result["High"]["recall"],
        })

    table = pd.DataFrame(rows)

    table.to_csv(
        folder / "classifier_ann_comparison.csv",
        index=False,
    )
    joblib.dump(
        library_ann,
        folder / "library_ann.joblib",
    )

    details = {
        "source": "SYNTHETIC simulation",
        "features": FEATURES,
        "labels": LABELS,
        "evaluation_split": "validation",
        "test_evaluated": False,
        "library_optimizer": "lbfgs",
        "library_alpha": 0.01,
        "library_max_iter": 1000,
        "library_seed": 42,
        "library_iterations": int(library_ann[-1].n_iter_),
        "note": (
            "Same architecture; different optimizers and "
            "regularization. Not an equivalence test."
        ),
        "training_warnings": messages,
        "validation_report": report,
        "confusion_matrix": matrix.tolist(),
        "data_hashes": custom["data_hashes"],
    }

    (folder / "library_validation_results.json").write_text(
        json.dumps(details, indent=2),
        encoding="utf-8",
    )

    print("Source: SYNTHETIC validation comparison")
    print(table.round(3).to_string(index=False))
    print("Same ANN architecture; different training methods.")
    print("Saved in:", folder)
    print("Test set remains reserved for final evaluation.")


if __name__ == "__main__":
    compare_ann()