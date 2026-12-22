from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    silhouette_score
)

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "ml-pipeline" / "data"
    / "bluefin_environmental_preprocessed.csv"
)

OUTPUT_FILE = (
    ROOT / "ml-pipeline" / "data"
    / "bluefin_cluster_stability.csv"
)

df = pd.read_csv(INPUT_FILE)

features = ["sst_scaled", "chlorophyll_scaled"]
X = df[features].to_numpy()

print("\n========== BLUEFIN CLUSTER STABILITY ==========\n")

# ==========================================
# BASELINE MODEL
# ==========================================

baseline_model = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=20
)

baseline_labels = baseline_model.fit_predict(X)

baseline_silhouette = silhouette_score(
    X,
    baseline_labels
)

print("Baseline silhouette score:", round(baseline_silhouette, 4))

# ==========================================
# REPEATED SUBSAMPLE TEST
# ==========================================

rng = np.random.default_rng(42)

results = []

for run in range(1, 51):

    # Randomly select 80% of observations
    sample_indices = rng.choice(
        len(X),
        size=int(len(X) * 0.8),
        replace=False
    )

    X_sample = X[sample_indices]

    model = KMeans(
        n_clusters=2,
        random_state=run,
        n_init=20
    )

    model.fit(X_sample)

    # Predict cluster assignments for all observations
    predicted_labels = model.predict(X)

    ari = adjusted_rand_score(
        baseline_labels,
        predicted_labels
    )

    results.append({
        "run": run,
        "adjusted_rand_score": ari
    })

    print(f"Run {run:02d}: ARI = {ari:.4f}")

# ==========================================
# SUMMARY
# ==========================================

results_df = pd.DataFrame(results)

print("\nSTABILITY SUMMARY")

print(
    "Average ARI:",
    round(results_df["adjusted_rand_score"].mean(), 4)
)

print(
    "Minimum ARI:",
    round(results_df["adjusted_rand_score"].min(), 4)
)

print(
    "Maximum ARI:",
    round(results_df["adjusted_rand_score"].max(), 4)
)

print(
    "Standard deviation:",
    round(results_df["adjusted_rand_score"].std(), 4)
)

results_df.to_csv(OUTPUT_FILE, index=False)

print("\nSaved:", OUTPUT_FILE)

print("\n==============================================")