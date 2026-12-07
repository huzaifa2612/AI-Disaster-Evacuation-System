import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

from simple_ann import SimpleANN
from generate_ml_data import FEATURES, LABELS
from train_classifiers import load_split

ROOT = Path(__file__).resolve().parent


def train_ann():
    metadata = json.loads(
        (ROOT / "ml_data" / "metadata.json").read_text(encoding="utf-8")
    )

    train = load_split("train", metadata)
    validation = load_split("validation", metadata)

    assert set(train["scenario_id"]).isdisjoint(
        validation["scenario_id"]
    )

    # Scaling sirf training data se seekho.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[FEATURES])
    X_val = scaler.transform(validation[FEATURES])

    class_ids = {
        label: index for index, label in enumerate(LABELS)
    }
    y_train = train["risk_class"].map(class_ids).to_numpy(dtype=int)
    y_val = validation["risk_class"].map(class_ids).to_numpy(dtype=int)

    model = SimpleANN(
        inputs=len(FEATURES),
        outputs=len(LABELS),
    )

    history = []
    best_loss = float("inf")
    best_epoch = 0
    best_params = None

    # Har epoch mein sari training rows aik martaba use hoti hain.
    for epoch in range(1, 1501):
        model.train_step(
            X_train,
            y_train,
            learning_rate=0.1,
        )

        if epoch == 1 or epoch % 25 == 0:
            train_loss = model.loss_and_gradients(
                X_train, y_train
            )[0]
            val_loss = model.loss_and_gradients(
                X_val, y_val
            )[0]

            if not np.isfinite(train_loss + val_loss):
                raise ValueError("Training produced a non-finite loss.")

            history.append({
                "Epoch": epoch,
                "TrainLoss": train_loss,
                "ValLoss": val_loss,
            })

            # Validation par weights update nahi hote.
            # Sirf lowest validation loss wala checkpoint save hota hai.
            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch
                best_params = {
                    name: value.copy()
                    for name, value in model.params.items()
                }

    # Selected checkpoint restore karo.
    model.params = best_params
    prediction = model.predict(X_val)

    report = classification_report(
        y_val,
        prediction,
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_val,
        prediction,
        labels=list(range(len(LABELS))),
    )

    folder = ROOT / "models" / "ann"
    folder.mkdir(parents=True, exist_ok=True)

    np.savez(folder / "weights.npz", **model.params)
    joblib.dump(scaler, folder / "scaler.joblib")

    pd.DataFrame(history).to_csv(
        folder / "history.csv",
        index=False,
    )

    details = {
        "source": "SYNTHETIC simulation; not real disaster reliability",
        "features": FEATURES,
        "labels": LABELS,
        "architecture": [len(FEATURES), 4, len(LABELS)],
        "hidden_activation": "tanh",
        "output_activation": "softmax",
        "seed": 42,
        "epochs_run": 1500,
        "learning_rate": 0.1,
        "checkpoint_rule": (
            "Lowest validation cross-entropy; "
            "checked every 25 epochs and epoch 1"
        ),
        "selected_epoch": best_epoch,
        "validation_loss": best_loss,
        "train_accuracy": float(
            (model.predict(X_train) == y_train).mean()
        ),
        "validation_report": report,
        "confusion_matrix": matrix.tolist(),
        "evaluation_split": "validation",
        "test_evaluated": False,
        "data_hashes": {
            name: metadata["files"][name]["sha256"]
            for name in ("train", "validation")
        },
    }

    (folder / "validation_results.json").write_text(
        json.dumps(details, indent=2),
        encoding="utf-8",
    )

    print("Source: SYNTHETIC simulation")
    print("Selected epoch:", best_epoch)
    print(f"Train accuracy: {details['train_accuracy']:.3f}")
    print(f"Validation accuracy: {report['accuracy']:.3f}")
    print(f"Validation Macro F1: {report['macro avg']['f1-score']:.3f}")
    print(f"Validation High recall: {report['High']['recall']:.3f}")
    print("Confusion matrix: rows=actual, columns=predicted")
    print("Class order:", LABELS)
    print(matrix)
    print("Saved in:", folder)
    print("Test set remains reserved for final evaluation.")


if __name__ == "__main__":
    train_ann()