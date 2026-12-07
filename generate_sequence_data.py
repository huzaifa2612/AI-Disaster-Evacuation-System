import hashlib
import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def generate_sequence_data():
    rng = random.Random(42)

    event_ids = [f"EV{i:03d}" for i in range(200)]
    rng.shuffle(event_ids)

    # Aik event ka data sirf aik split mein jayega.
    splits = {
        "train": event_ids[:140],
        "validation": event_ids[140:170],
        "test": event_ids[170:],
    }

    assert set(splits["train"]).isdisjoint(splits["validation"])
    assert set(splits["train"]).isdisjoint(splits["test"])
    assert set(splits["validation"]).isdisjoint(splits["test"])

    rows = []

    for event_id in sorted(event_ids):
        base_rain = rng.uniform(10, 100)
        rainfall = base_rain
        depth = rng.uniform(0.05, 0.5)

        # Har event ki 40 consecutive observations.
        for step in range(40):
            rows.append({
                "event_id": event_id,
                "step": step,
                "rainfall_mm": round(rainfall, 4),
                "water_depth_m": round(depth, 4),
            })

            # Teaching simulation; real hydrology formula nahi.
            rainfall = max(
                0,
                min(
                    200,
                    0.75 * rainfall
                    + 0.25 * base_rain
                    + rng.gauss(0, 12),
                ),
            )

            depth = max(
                0,
                min(
                    3,
                    0.88 * depth
                    + 0.002 * rainfall
                    + rng.gauss(0, 0.025),
                ),
            )

    data = pd.DataFrame(rows)

    folder = ROOT / "sequence_data"
    folder.mkdir(parents=True, exist_ok=True)

    metadata = {
        "source": "SYNTHETIC time-series simulation",
        "seed": 42,
        "input_features": ["rainfall_mm", "water_depth_m"],
        "target": "water_depth_m at the next step",
        "planned_window": 5,
        "steps_per_event": 40,
        "step_meaning": "Simulation index; no real time interval assumed",
        "split_rule": "Whole events separated before training",
        "limitation": "Not real flood forecasting or hydrological evidence",
        "split_events": splits,
        "files": {},
    }

    print("Source: SYNTHETIC time-series simulation")

    for name, ids in splits.items():
        part = data[data["event_id"].isin(ids)].copy()
        path = folder / f"{name}.csv"

        part.to_csv(
            path,
            index=False,
            float_format="%.4f",
            lineterminator="\n",
        )

        metadata["files"][name] = {
            "rows": len(part),
            "events": len(ids),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

        print(f"{name}: {len(part)} rows | {len(ids)} events")

    (folder / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("Event overlap: 0")
    print("Saved in:", folder)
    print("Existing classification data remains separate.")


if __name__ == "__main__":
    generate_sequence_data()