import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

from generate_ml_data import FEATURES
from train_classifiers import load_split

ROOT = Path(__file__).resolve().parent


def cluster_scenarios():
    metadata = json.loads(
        (ROOT / "ml_data" / "metadata.json").read_text(encoding="utf-8")
    )
    train = load_split("train", metadata)

    # Har scenario ki 5 observations ka average lo.
    samples = train.groupby(
        "scenario_id", sort=True
    )[FEATURES].mean()

    # Rainfall aur depth jaisi different units ko comparable banao.
    scaler = StandardScaler()
    X = scaler.fit_transform(samples)

    # Fair comparison ke liye dono algorithms mein 3 clusters.
    models = {
        "kmeans": KMeans(
            n_clusters=3,
            n_init=10,
            random_state=42,
        ),
        "hierarchical": AgglomerativeClustering(
            n_clusters=3,
            linkage="ward",
        ),
    }

    folder = ROOT / "models" / "clustering"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []

    for name, model in models.items():
        # Risk labels diye baghair groups banao.
        labels = model.fit_predict(X)
        assert len(set(labels)) == 3

        result = samples.copy()
        result["cluster"] = labels
        result.to_csv(folder / f"{name}_assignments.csv")

        # Har cluster ki average conditions aur size.
        grouped = result.groupby("cluster")
        profiles = grouped[FEATURES].mean()
        profiles.insert(0, "Scenarios", grouped.size())
        profiles.to_csv(folder / f"{name}_profiles.csv")

        rows.append({
            "Model": name,
            "Scenarios": len(samples),
            "Clusters": len(set(labels)),
            "Silhouette": float(silhouette_score(X, labels)),
        })

        joblib.dump(
            {
                "model": model,
                "scaler": scaler,
                "features": FEATURES,
                "unit": "Mean feature values per scenario",
            },
            folder / f"{name}.joblib",
        )

        print(
            name,
            "cluster sizes:",
            grouped.size().to_dict(),
        )

    table = pd.DataFrame(rows)
    table.to_csv(folder / "comparison.csv", index=False)

    details = {
        "source": "SYNTHETIC simulation",
        "fit_split": "train",
        "features": FEATURES,
        "aggregation": "Mean of observations per scenario",
        "n_clusters": 3,
        "cluster_count_reason": "Fixed comparison; not claimed optimal",
        "train_sha256": metadata["files"]["train"]["sha256"],
        "score_scope": "Descriptive silhouette on fitted training scenarios",
        "risk_labels_used_for_clustering": False,
        "test_evaluated": False,
    }

    (folder / "experiment.json").write_text(
        json.dumps(details, indent=2),
        encoding="utf-8",
    )

    print(table.round(3).to_string(index=False))
    print("Cluster IDs are NOT risk priorities.")
    print("Validation/test data not used.")
    print("Saved in:", folder)


if __name__ == "__main__":
    cluster_scenarios()