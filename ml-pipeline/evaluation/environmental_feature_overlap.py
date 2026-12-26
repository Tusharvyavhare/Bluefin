from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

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
    / "model_evaluation"
    / "environmental_feature_overlap"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "sea_surface_temperature",
    "chlorophyll_a"
]

TARGET = "scientific_name"


# ==========================================================
# 2. LOAD DATA
# ==========================================================

print("\n========== ENVIRONMENTAL FEATURE OVERLAP ANALYSIS ==========\n")

if not DATA_FILE.exists():
    raise FileNotFoundError(DATA_FILE)

df = pd.read_csv(DATA_FILE)

required_columns = FEATURES + [TARGET]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=required_columns).copy()

df[TARGET] = df[TARGET].astype(str)

print("Valid observations:", len(df))

print("\nSpecies distribution:")
print(df[TARGET].value_counts())


# ==========================================================
# 3. SPECIES-WISE DESCRIPTIVE STATISTICS
# ==========================================================

print("\n========== SPECIES ENVIRONMENTAL STATISTICS ==========\n")

statistics = (
    df.groupby(TARGET)[FEATURES]
    .agg(["count", "mean", "median", "std", "min", "max"])
)

print(statistics.to_string())

statistics.to_csv(
    OUTPUT_DIR / "species_environmental_statistics.csv"
)


# ==========================================================
# 4. SPECIES FEATURE DISTRIBUTIONS
# ==========================================================

for feature in FEATURES:

    plt.figure(figsize=(10, 6))

    species_list = sorted(df[TARGET].unique())

    values = [
        df.loc[df[TARGET] == species, feature].values
        for species in species_list
    ]

    plt.boxplot(
        values,
        tick_labels=species_list,
        showmeans=True
    )

    plt.title(f"{feature} Distribution Across Species")
    plt.xlabel("Species")
    plt.ylabel(feature)

    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    filename = feature.replace(" ", "_")

    plt.savefig(
        OUTPUT_DIR / f"{filename}_boxplot.png",
        dpi=300
    )

    plt.close()


# ==========================================================
# 5. SCATTER PLOT
# ==========================================================

plt.figure(figsize=(10, 7))

for species, group in df.groupby(TARGET):

    plt.scatter(
        group["sea_surface_temperature"],
        group["chlorophyll_a"],
        label=species,
        alpha=0.7
    )

plt.xlabel("Sea Surface Temperature (°C)")
plt.ylabel("Chlorophyll-a (mg m-3)")

plt.title("Environmental Feature Overlap Across Fish Species")

plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "environmental_species_overlap.png",
    dpi=300
)

plt.close()


# ==========================================================
# 6. FEATURE CORRELATION
# ==========================================================

print("\n========== FEATURE CORRELATION ==========\n")

correlation = df[FEATURES].corr()

print(correlation)

correlation.to_csv(
    OUTPUT_DIR / "environmental_feature_correlation.csv"
)

plt.figure(figsize=(7, 5))

plt.imshow(
    correlation,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Correlation")

plt.xticks(range(len(FEATURES)), FEATURES, rotation=20)
plt.yticks(range(len(FEATURES)), FEATURES)

plt.title("Environmental Feature Correlation")

for i in range(len(FEATURES)):
    for j in range(len(FEATURES)):

        plt.text(
            j,
            i,
            f"{correlation.iloc[i, j]:.2f}",
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "feature_correlation_heatmap.png",
    dpi=300
)

plt.close()


# ==========================================================
# 7. SPECIES FEATURE OVERLAP
# ==========================================================

print("\n========== SPECIES FEATURE OVERLAP ==========\n")

species_list = sorted(df[TARGET].unique())

overlap_results = []

for i in range(len(species_list)):

    for j in range(i + 1, len(species_list)):

        species_a = species_list[i]
        species_b = species_list[j]

        group_a = df[df[TARGET] == species_a]
        group_b = df[df[TARGET] == species_b]

        print(f"\nComparing: {species_a} vs {species_b}")

        for feature in FEATURES:

            min_a = group_a[feature].min()
            max_a = group_a[feature].max()

            min_b = group_b[feature].min()
            max_b = group_b[feature].max()

            overlap_min = max(min_a, min_b)
            overlap_max = min(max_a, max_b)

            overlap_exists = overlap_min <= overlap_max

            if overlap_exists:

                overlap_width = overlap_max - overlap_min

            else:

                overlap_width = 0

            overlap_results.append({
                "species_a": species_a,
                "species_b": species_b,
                "feature": feature,
                "species_a_min": min_a,
                "species_a_max": max_a,
                "species_b_min": min_b,
                "species_b_max": max_b,
                "overlap_exists": overlap_exists,
                "overlap_width": overlap_width
            })

            print(
                f"{feature}: "
                f"Overlap = {overlap_exists}, "
                f"Width = {overlap_width:.4f}"
            )

overlap_df = pd.DataFrame(overlap_results)

overlap_df.to_csv(
    OUTPUT_DIR / "species_feature_range_overlap.csv",
    index=False
)


# ==========================================================
# 8. STANDARDIZED SPECIES CENTROID DISTANCES
# ==========================================================

print("\n========== STANDARDIZED CENTROID DISTANCES ==========\n")

scaler = StandardScaler()

scaled_features = scaler.fit_transform(df[FEATURES])

scaled_df = pd.DataFrame(
    scaled_features,
    columns=FEATURES,
    index=df.index
)

scaled_df[TARGET] = df[TARGET]

centroids = (
    scaled_df.groupby(TARGET)[FEATURES]
    .mean()
)

distance_matrix = pairwise_distances(
    centroids,
    metric="euclidean"
)

distance_df = pd.DataFrame(
    distance_matrix,
    index=centroids.index,
    columns=centroids.index
)

print(distance_df.to_string())

distance_df.to_csv(
    OUTPUT_DIR / "species_centroid_distance.csv"
)


# ==========================================================
# 9. FEATURE AVAILABILITY
# ==========================================================

print("\n========== FEATURE AVAILABILITY ==========\n")

availability = (
    df.groupby(TARGET)[FEATURES]
    .agg(lambda x: x.notna().sum())
)

availability.to_csv(
    OUTPUT_DIR / "species_feature_availability.csv"
)

print(availability)


# ==========================================================
# 10. FINAL SUMMARY
# ==========================================================

summary = []

summary.append("BLUEFIN ENVIRONMENTAL FEATURE OVERLAP ANALYSIS")
summary.append("=" * 65)

summary.append(f"\nTotal observations: {len(df)}")

summary.append("\nSpecies distribution:")
summary.append(df[TARGET].value_counts().to_string())

summary.append("\nEnvironmental statistics:")
summary.append(statistics.to_string())

summary.append("\nFeature correlation:")
summary.append(correlation.to_string())

summary.append("\nSpecies feature range overlap:")
summary.append(overlap_df.to_string(index=False))

summary.append("\nStandardized centroid distances:")
summary.append(distance_df.to_string())

summary_file = OUTPUT_DIR / "environmental_overlap_summary.txt"

summary_file.write_text(
    "\n".join(summary),
    encoding="utf-8"
)


# ==========================================================
# 11. COMPLETION
# ==========================================================

print("\n========== ANALYSIS COMPLETED ==========")

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.iterdir()):
    print(file.name)

print("\n========== BLUEFIN FEATURE ANALYSIS COMPLETE ==========")