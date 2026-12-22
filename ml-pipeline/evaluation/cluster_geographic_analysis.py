
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "bluefin_environmental_clusters.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "visualizations"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_COLUMN = "environmental_cluster"

print("\n========== CLUSTER GEOGRAPHIC ANALYSIS ==========\n")

# ==========================================
# 2. LOAD DATA
# ==========================================

if not DATA_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

df = pd.read_csv(DATA_FILE)

required_columns = [
    "latitude",
    "longitude",
    CLUSTER_COLUMN
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# Convert geographic columns to numeric
df["latitude"] = pd.to_numeric(
    df["latitude"], errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"], errors="coerce"
)

df = df.dropna(
    subset=["latitude", "longitude", CLUSTER_COLUMN]
).copy()

# Validate geographic coordinates
df = df[
    df["latitude"].between(-90, 90)
    & df["longitude"].between(-180, 180)
].copy()

print("Total valid geographic observations:", len(df))

print("\nCluster counts:")
print(
    df[CLUSTER_COLUMN]
    .value_counts()
    .sort_index()
)

# ==========================================
# 3. GEOGRAPHIC SUMMARY
# ==========================================

print("\n========== GEOGRAPHIC SUMMARY ==========")

summary = df.groupby(CLUSTER_COLUMN).agg(
    observations=(CLUSTER_COLUMN, "count"),
    average_latitude=("latitude", "mean"),
    average_longitude=("longitude", "mean"),
    minimum_latitude=("latitude", "min"),
    maximum_latitude=("latitude", "max"),
    minimum_longitude=("longitude", "min"),
    maximum_longitude=("longitude", "max")
).round(4)

print(summary)

summary.to_csv(
    OUTPUT_DIR / "cluster_geographic_summary.csv"
)

# ==========================================
# 4. SPECIES DISTRIBUTION
# ==========================================

if "scientific_name" in df.columns:

    print("\n========== SPECIES DISTRIBUTION ==========")

    species_summary = pd.crosstab(
        df[CLUSTER_COLUMN],
        df["scientific_name"]
    )

    print(species_summary)

    species_summary.to_csv(
        OUTPUT_DIR / "cluster_geographic_species.csv"
    )

# ==========================================
# 5. GEOGRAPHIC SCATTER PLOT
# ==========================================

plt.figure(figsize=(12, 7))

for cluster in sorted(df[CLUSTER_COLUMN].unique()):

    cluster_data = df[
        df[CLUSTER_COLUMN] == cluster
    ]

    plt.scatter(
        cluster_data["longitude"],
        cluster_data["latitude"],
        label=f"Cluster {cluster}",
        alpha=0.75,
        s=55
    )

plt.title(
    "Bluefin Environmental Clusters: Geographic Distribution"
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.xlim(-180, 180)
plt.ylim(-90, 90)

plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "cluster_geographic_distribution.png",
    dpi=300
)

plt.close()

# ==========================================
# 6. LATITUDE DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 6))

latitude_data = [
    df.loc[
        df[CLUSTER_COLUMN] == cluster,
        "latitude"
    ].values
    for cluster in sorted(df[CLUSTER_COLUMN].unique())
]

plt.boxplot(
    latitude_data,
    tick_labels=[
        f"Cluster {cluster}"
        for cluster in sorted(df[CLUSTER_COLUMN].unique())
    ]
)

plt.title("Latitude Distribution by Environmental Cluster")
plt.xlabel("Environmental Cluster")
plt.ylabel("Latitude")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "cluster_latitude_distribution.png",
    dpi=300
)

plt.close()

# ==========================================
# 7. LONGITUDE DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 6))

longitude_data = [
    df.loc[
        df[CLUSTER_COLUMN] == cluster,
        "longitude"
    ].values
    for cluster in sorted(df[CLUSTER_COLUMN].unique())
]

plt.boxplot(
    longitude_data,
    tick_labels=[
        f"Cluster {cluster}"
        for cluster in sorted(df[CLUSTER_COLUMN].unique())
    ]
)

plt.title("Longitude Distribution by Environmental Cluster")
plt.xlabel("Environmental Cluster")
plt.ylabel("Longitude")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "cluster_longitude_distribution.png",
    dpi=300
)

plt.close()

# ==========================================
# 8. FINAL SUMMARY
# ==========================================

print("\n========== ANALYSIS COMPLETED ==========")

print("\nGenerated files:")

generated_files = [
    "cluster_geographic_summary.csv",
    "cluster_geographic_species.csv",
    "cluster_geographic_distribution.png",
    "cluster_latitude_distribution.png",
    "cluster_longitude_distribution.png"
]

for filename in generated_files:

    file_path = OUTPUT_DIR / filename

    if file_path.exists():
        print(f"[SUCCESS] {filename}")
    else:
        print(f"[MISSING] {filename}")

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\n========================================")
