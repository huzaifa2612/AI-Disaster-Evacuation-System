import hashlib
import json
import platform
import random
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

FEATURES = [
    "water_depth_m", "rainfall_mm", "building_vulnerability",
    "vulnerable_fraction", "route_access_ratio"
]
LABELS = ["Low", "Medium", "High"]


def clamp(value, lower=0, upper=1):
    return max(lower, min(upper, value))


def generate_dataset(seed=42):
    rng = random.Random(seed)
    scenarios = []

    for index in range(200):
        hazard = rng.random()
        fragility = rng.random()
        vulnerable = rng.random()
        access = clamp(1 - 0.75 * hazard + rng.uniform(-0.1, 0.1))

        # Synthetic label policy using hidden scenario values and noise.
        score = (
            0.55 * hazard + 0.20 * fragility + 0.15 * vulnerable
            + 0.10 * (1 - access) + rng.gauss(0, 0.05)
        )
        label = "Low" if score < 0.35 else "High" if score >= 0.65 else "Medium"
        scenarios.append({
            "scenario_id": f"SC{index:03d}", "hazard": hazard,
            "fragility": fragility, "vulnerable": vulnerable,
            "access": access, "risk_class": label,
        })

    # Split whole scenarios, stratified by their simulated labels.
    train, remaining = train_test_split(
        scenarios, test_size=0.30, random_state=seed,
        stratify=[s["risk_class"] for s in scenarios]
    )
    validation, test = train_test_split(
        remaining, test_size=0.50, random_state=seed + 1,
        stratify=[s["risk_class"] for s in remaining]
    )
    splits = {
        name: [s["scenario_id"] for s in items]
        for name, items in [
            ("train", train), ("validation", validation), ("test", test)
        ]
    }

    rows = []
    for scenario in scenarios:
        hazard = scenario["hazard"]
        fragility = scenario["fragility"]
        vulnerable = scenario["vulnerable"]
        access = scenario["access"]
        scenario_id = scenario["scenario_id"]

        # Correlated observations always stay in the same split.
        for observation in range(5):
            rows.append({
                "scenario_id": scenario_id,
                "observation_id": f"{scenario_id}-{observation}",
                "water_depth_m": round(clamp(3 * hazard + rng.gauss(0, 0.25), 0, 3), 4),
                "rainfall_mm": round(clamp(200 * hazard + rng.gauss(0, 20), 0, 250), 4),
                "building_vulnerability": round(clamp(fragility + rng.gauss(0, 0.08)), 4),
                "vulnerable_fraction": round(clamp(vulnerable + rng.gauss(0, 0.05)), 4),
                "route_access_ratio": round(clamp(access + rng.gauss(0, 0.08)), 4),
                "risk_class": scenario["risk_class"],
            })

    return pd.DataFrame(rows), splits


if __name__ == "__main__":
    frame, splits = generate_dataset(seed=42)
    folder = Path(__file__).resolve().parent / "ml_data"
    folder.mkdir(exist_ok=True)

    train_ids = set(splits["train"])
    validation_ids = set(splits["validation"])
    test_ids = set(splits["test"])

    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)

    metadata = {
        "source": "SYNTHETIC simulation, not real disaster observations",
        "seed": 42,
        "generator_version": 1,
        "split_strategy": "70/15/15, stratified by scenario label; disjoint scenarios",
        "features": FEATURES,
        "target": "risk_class",
        "labels": LABELS,
        "label_policy": (
            "score = 0.55*hazard + 0.20*fragility + 0.15*vulnerable "
            "+ 0.10*(1-access) + Gaussian noise(std=0.05); "
            "Low if score<0.35, High if score>=0.65, otherwise Medium."
        ),
        "limitations": "Synthetic evaluation cannot establish real disaster reliability.",
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "split_scenarios": splits,
        "files": {},
    }

    print("Source: SYNTHETIC simulation")
    for name, ids in splits.items():
        part = frame[frame["scenario_id"].isin(ids)].copy()
        assert set(part["risk_class"]) == set(LABELS)
        path = folder / f"{name}.csv"
        part.to_csv(path, index=False, float_format="%.4f", lineterminator="\n")

        metadata["files"][name] = {
            "rows": len(part),
            "scenarios": len(ids),
            "class_counts": {
                str(label): int(count)
                for label, count in part["risk_class"].value_counts().items()
            },
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        print(f"{name}: {len(part)} rows | {len(ids)} scenarios")

    (folder / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print("Scenario overlap: 0")
    print("Saved in:", folder)