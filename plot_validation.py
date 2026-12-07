import json
from pathlib import Path

import joblib
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from generate_ml_data import FEATURES, LABELS
from train_classifiers import load_split

ROOT = Path(__file__).resolve().parent


def analyse_validation():
    folder = ROOT / "models"

    metadata = json.loads(
        (ROOT / "ml_data" / "metadata.json").read_text(encoding="utf-8")
    )
    selection = json.loads(
        (folder / "selection.json").read_text(encoding="utf-8")
    )

    # Models aur dataset aik hi training run ke hone chahiye.
    for name in ("train", "validation"):
        if selection["data_hashes"][name] != metadata["files"][name]["sha256"]:
            raise ValueError(
                "Dataset changed. Models must match their training data."
            )

    train = load_split("train", metadata)
    validation = load_split("validation", metadata)

    assert set(train["scenario_id"]).isdisjoint(
        validation["scenario_id"]
    )

    X_train = train[FEATURES]
    y_train = train["risk_class"]

    X_validation = validation[FEATURES]
    y_validation = validation["risk_class"]

    # Selected trained model ko load karo.
    model = joblib.load(folder / selection["model_file"])
    prediction = model.predict(X_validation)

    matrix = confusion_matrix(
        y_validation, prediction, labels=LABELS
    )

    print("Selected model:", selection["selected_model"])
    print("Synthetic validation results:")
    print(
        classification_report(
            y_validation,
            prediction,
            labels=LABELS,
            digits=3,
            zero_division=0,
        )
    )

    # Har tree sirf training data par seekhta hai.
    rows = []

    for depth in (1, 2, 3, 4, 5, 8, 12, None):
        tree = DecisionTreeClassifier(
            max_depth=depth,
            min_samples_leaf=5,
            random_state=42,
        )
        tree.fit(X_train, y_train)

        rows.append({
            "Depth": str(depth) if depth is not None else "Full",
            "TrainAcc": float(tree.score(X_train, y_train)),
            "ValAcc": float(tree.score(X_validation, y_validation)),
        })

    table = pd.DataFrame(rows)
    table.to_csv(folder / "tree_depth_experiment.csv", index=False)

    print(table.round(3).to_string(index=False))

    # Ghalat predictions alag save karo.
    wrong = y_validation.to_numpy() != prediction

    errors = validation.loc[
        wrong,
        ["scenario_id", "observation_id", *FEATURES, "risk_class"],
    ].copy()

    errors["predicted_class"] = prediction[wrong]
    errors.to_csv(folder / "validation_errors.csv", index=False)

    # Dono charts aik image mein.
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 4.5), constrained_layout=True
    )

    ConfusionMatrixDisplay(
        matrix, display_labels=LABELS
    ).plot(
        ax=axes[0],
        cmap="Blues",
        colorbar=False,
        values_format="d",
    )

    axes[0].set_title("Selected model: synthetic validation")
    axes[0].set_xlabel("Predicted class")
    axes[0].set_ylabel("Actual class")

    axes[1].plot(
        table["Depth"], table["TrainAcc"], "o-", label="Train"
    )
    axes[1].plot(
        table["Depth"], table["ValAcc"], "s-", label="Validation"
    )
    axes[1].set_title("Decision Tree depth comparison")
    axes[1].set_xlabel("Maximum depth (Full = unrestricted depth)")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    path = folder / "validation_analysis.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)

    print("Validation mistakes:", len(errors))
    print("Chart saved:", path)
    print("Test set remains reserved for final evaluation.")


if __name__ == "__main__":
    analyse_validation()