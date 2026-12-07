import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)

from simple_rnn import SimpleRNN

ROOT = Path(__file__).resolve().parent
FEATURES = ["rainfall_mm", "water_depth_m"]
WINDOW = 5


def load_windows(split, metadata):
    path = ROOT / "sequence_data" / f"{split}.csv"

    actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_hash != metadata["files"][split]["sha256"]:
        raise ValueError("Sequence dataset changed.")

    data = pd.read_csv(path)

    if set(data["event_id"]) != set(metadata["split_events"][split]):
        raise ValueError("Unexpected events in split.")

    X, y, events, steps = [], [], [], []

    for event_id, group in data.groupby("event_id", sort=True):
        group = group.sort_values("step")

        if not np.array_equal(group["step"], np.arange(40)):
            raise ValueError("Each event needs steps 0 to 39.")

        values = group[FEATURES].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError("Non-finite sequence data.")

        # Inputs mein sirf target se pehlay ki observations.
        for step in range(WINDOW, len(values)):
            X.append(values[step - WINDOW:step])
            y.append(values[step, 1])
            events.append(event_id)
            steps.append(step)

    return np.array(X), np.array(y), events, steps


def train_rnn():
    metadata = json.loads(
        (ROOT / "sequence_data" / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    train_ids = set(metadata["split_events"]["train"])
    val_ids = set(metadata["split_events"]["validation"])
    assert train_ids.isdisjoint(val_ids)

    X_train, y_train, _, _ = load_windows("train", metadata)
    X_val, y_val, events, steps = load_windows("validation", metadata)

    # Baseline: agli depth = aakhri observed depth.
    baseline = X_val[:, -1, 1].copy()

    # Dono scalers sirf training data se seekhte hain.
    input_scaler = StandardScaler()
    input_scaler.fit(X_train.reshape(-1, 2))

    target_scaler = StandardScaler()
    target_scaler.fit(y_train[:, None])

    def scale_inputs(X):
        return input_scaler.transform(
            X.reshape(-1, 2)
        ).reshape(X.shape)

    X_train = scale_inputs(X_train)
    X_val = scale_inputs(X_val)

    target_train = target_scaler.transform(
        y_train[:, None]
    ).ravel()
    target_val = target_scaler.transform(
        y_val[:, None]
    ).ravel()

    model = SimpleRNN()
    best_loss = float("inf")
    best_epoch = 0
    best_params = None
    history = []

    for epoch in range(1, 501):
        model.train_step(
            X_train, target_train, learning_rate=0.03
        )

        if epoch == 1 or epoch % 10 == 0:
            train_loss = model.loss_and_gradients(
                X_train, target_train
            )[0]
            val_loss = model.loss_and_gradients(
                X_val, target_val
            )[0]

            if not np.isfinite(train_loss + val_loss):
                raise ValueError("Non-finite training loss.")

            history.append({
                "Epoch": epoch,
                "TrainMSE": train_loss,
                "ValMSE": val_loss,
            })

            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch
                best_params = {
                    k: v.copy()
                    for k, v in model.params.items()
                }

        if epoch % 100 == 0:
            print(f"Completed epochs: {epoch}/500")

    model.params = best_params

    # Scaled output ko metres mein wapas lao.
    prediction = target_scaler.inverse_transform(
        model.predict(X_val)[:, None]
    ).ravel()

    rows = []

    for name, estimate in [
        ("persistence_baseline", baseline),
        ("rnn", prediction),
    ]:
        rows.append({
            "Model": name,
            "MAE_m": float(mean_absolute_error(y_val, estimate)),
            "RMSE_m": float(root_mean_squared_error(y_val, estimate)),
            "R2": float(r2_score(y_val, estimate)),
        })

    folder = ROOT / "models" / "rnn"
    folder.mkdir(parents=True, exist_ok=True)

    table = pd.DataFrame(rows)
    table.to_csv(
        folder / "validation_comparison.csv", index=False
    )
    pd.DataFrame(history).to_csv(
        folder / "history.csv", index=False
    )
    pd.DataFrame({
        "event_id": events,
        "target_step": steps,
        "actual_depth_m": y_val,
        "baseline_depth_m": baseline,
        "rnn_depth_m": prediction,
    }).to_csv(
        folder / "validation_predictions.csv", index=False
    )

    np.savez(folder / "weights.npz", **model.params)
    joblib.dump(
        {"input": input_scaler, "target": target_scaler},
        folder / "scalers.joblib",
    )

    details = {
        "source": "SYNTHETIC simulation; not real flood forecasting",
        "features": FEATURES,
        "window": WINDOW,
        "hidden_units": 4,
        "seed": 42,
        "epochs_run": 500,
        "learning_rate": 0.03,
        "selected_epoch": best_epoch,
        "checkpoint_rule": (
            "Lowest validation MSE; epoch 1 and every 10 epochs"
        ),
        "evaluation": "One-step prediction using observed past values",
        "train_windows": len(X_train),
        "validation_windows": len(X_val),
        "test_evaluated": False,
        "data_hashes": {
            name: metadata["files"][name]["sha256"]
            for name in ("train", "validation")
        },
    }

    (folder / "experiment.json").write_text(
        json.dumps(details, indent=2), encoding="utf-8"
    )

    print("Source: SYNTHETIC one-step forecasting")
    print(
        "Train windows:", len(X_train),
        "| Validation windows:", len(X_val)
    )
    print("Selected epoch:", best_epoch)
    print(table.round(4).to_string(index=False))
    print("Saved in:", folder)
    print("Test set remains reserved.")
    print("RNN is not guaranteed to beat baseline.")


if __name__ == "__main__":
    train_rnn()