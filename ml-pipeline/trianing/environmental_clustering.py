from pathlib import Path
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "ml-pipeline" / "data"
    / "bluefin_environmental_preprocessed.csv"
)

OUTPUT_FILE = (
    ROOT / "ml-pipeline" / "data"
    / "bluefin_environmental_clusters.csv"
)

print("\n========== ENVIRONMENTAL CLUSTERING ==========\n")

df = pd.read_csv(INPUT_FILE)

features = ["sst_scaled", "chlorophyll_scaled"]
X = df[features]

results = []

# Test different cluster counts
for k in range(2, 6):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20
    )

    labels = model.fit_predict(X)

    score = silhouette_score(X, labels)

    results.append({
        "clusters": k,
        "silhouette_score": score
    })

    print(f"K = {k}")
    print(f"Silhouette Score: {score:.4f}")

    print("Cluster sizes:")
    print(pd.Series(labels).value_counts().sort_index())
    print("-----------------------------------")

# Select the configuration with the highest silhouette score
best = max(results, key=lambda x: x["silhouette_score"])

print("\nBest exploratory configuration:")
print(best)

# Train final exploratory clustering model
final_model = KMeans(
    n_clusters=best["clusters"],
    random_state=42,
    n_init=20
)

df["environmental_cluster"] = final_model.fit_predict(X)

# Save cluster results
df.to_csv(OUTPUT_FILE, index=False)

print("\nCluster distribution:")
print(df["environmental_cluster"].value_counts().sort_index())

print("\nSpecies distribution across clusters:")
print(
    pd.crosstab(
        df["environmental_cluster"],
        df["scientific_name"]
    )
)

print("\nSaved:", OUTPUT_FILE)

print("\n==============================================")