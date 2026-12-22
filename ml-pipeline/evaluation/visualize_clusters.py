from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "ml-pipeline" / "data"
    / "bluefin_environmental_clusters.csv"
)

OUTPUT_DIR = ROOT / "ml-pipeline" / "data" / "visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

print("\n========== BLUEFIN ML VISUALIZATION ==========\n")

# ==========================================
# 2. ENVIRONMENTAL SCATTER PLOT
# ==========================================

plt.figure(figsize=(10, 7))

for cluster in sorted(df["environmental_cluster"].unique()):

    subset = df[df["environmental_cluster"] == cluster]

    plt.scatter(
        subset["sea_surface_temperature"],
        subset["chlorophyll_a"],
        label=f"Cluster {cluster}",
        alpha=0.75,
        s=55
    )

plt.yscale("log")
plt.xlabel("Sea Surface Temperature (°C)")
plt.ylabel("Chlorophyll-a (mg/m³)")
plt.title("Bluefin: Environmental Clusters")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "environmental_scatter.png", dpi=300)
plt.close()

print("1. Environmental scatter plot saved.")

# ==========================================
# 3. CLUSTER DISTRIBUTION
# ==========================================

cluster_counts = df["environmental_cluster"].value_counts().sort_index()

plt.figure(figsize=(8, 6))

plt.bar(
    cluster_counts.index.astype(str),
    cluster_counts.values
)

plt.xlabel("Environmental Cluster")
plt.ylabel("Number of Observations")
plt.title("Bluefin: Cluster Distribution")

for i, value in enumerate(cluster_counts.values):
    plt.text(i, value + 2, str(value), ha="center")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "cluster_distribution.png", dpi=300)
plt.close()

print("2. Cluster distribution chart saved.")

# ==========================================
# 4. SPECIES DISTRIBUTION
# ==========================================

species_counts = pd.crosstab(
    df["environmental_cluster"],
    df["scientific_name"]
)

species_counts.plot(
    kind="bar",
    figsize=(11, 7)
)

plt.xlabel("Environmental Cluster")
plt.ylabel("Number of Observations")
plt.title("Bluefin: Species Distribution Across Clusters")
plt.xticks(rotation=0)
plt.legend(title="Scientific Name")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "species_distribution.png", dpi=300)
plt.close()

print("3. Species distribution chart saved.")

# ==========================================
# 5. ENVIRONMENTAL COMPARISON
# ==========================================

environmental_means = df.groupby(
    "environmental_cluster"
)[
    ["sea_surface_temperature", "chlorophyll_a"]
].mean()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# SST comparison
axes[0].bar(
    environmental_means.index.astype(str),
    environmental_means["sea_surface_temperature"]
)

axes[0].set_title("Average Sea Surface Temperature")
axes[0].set_xlabel("Cluster")
axes[0].set_ylabel("Temperature (°C)")

# Chlorophyll comparison
axes[1].bar(
    environmental_means.index.astype(str),
    environmental_means["chlorophyll_a"]
)

axes[1].set_title("Average Chlorophyll-a")
axes[1].set_xlabel("Cluster")
axes[1].set_ylabel("Chlorophyll-a (mg/m³)")

fig.suptitle("Bluefin: Environmental Cluster Comparison")

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "environmental_comparison.png",
    dpi=300
)

plt.close()

print("4. Environmental comparison chart saved.")

# ==========================================
# COMPLETE
# ==========================================

print("\nAll visualizations generated successfully!")

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\n============================================")