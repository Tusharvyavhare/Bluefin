
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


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

FEATURES = [
    "sea_surface_temperature",
    "chlorophyll_a"
]

FEATURE_LABELS = {
    "sea_surface_temperature": "Sea Surface Temperature",
    "chlorophyll_a": "Chlorophyll-a"
}

print("\n========== BLUEFIN STATISTICAL VALIDATION ==========\n")


# ==========================================
# 2. LOAD DATA
# ==========================================

if not DATA_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

df = pd.read_csv(DATA_FILE)

required_columns = [
    CLUSTER_COLUMN,
    *FEATURES
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

for feature in FEATURES:
    df[feature] = pd.to_numeric(
        df[feature],
        errors="coerce"
    )

df = df.dropna(
    subset=[CLUSTER_COLUMN, *FEATURES]
).copy()

clusters = sorted(df[CLUSTER_COLUMN].unique())

if len(clusters) != 2:
    raise ValueError(
        f"Expected exactly 2 clusters, found {len(clusters)}"
    )

cluster_0 = df[
    df[CLUSTER_COLUMN] == clusters[0]
]

cluster_1 = df[
    df[CLUSTER_COLUMN] == clusters[1]
]

print("Total observations:", len(df))
print("Cluster 0 observations:", len(cluster_0))
print("Cluster 1 observations:", len(cluster_1))


# ==========================================
# 3. DESCRIPTIVE STATISTICS
# ==========================================

print("\n========== DESCRIPTIVE STATISTICS ==========\n")

summary = df.groupby(CLUSTER_COLUMN)[FEATURES].agg(
    ["count", "mean", "median", "std", "min", "max"]
)

print(summary.round(4))

summary.to_csv(
    OUTPUT_DIR / "cluster_statistical_summary.csv"
)


# ==========================================
# 4. MANN-WHITNEY U TEST
# ==========================================

print("\n========== MANN-WHITNEY U TEST ==========\n")

results = []

for feature in FEATURES:

    group_0 = cluster_0[feature].values
    group_1 = cluster_1[feature].values

    test = mannwhitneyu(
        group_0,
        group_1,
        alternative="two-sided"
    )

    # Rank-biserial correlation
    n0 = len(group_0)
    n1 = len(group_1)

    rank_biserial = (
        (2 * test.statistic) / (n0 * n1)
    ) - 1

    result = {
        "feature": feature,
        "cluster_0_median": np.median(group_0),
        "cluster_1_median": np.median(group_1),
        "cluster_0_mean": np.mean(group_0),
        "cluster_1_mean": np.mean(group_1),
        "mann_whitney_u": test.statistic,
        "p_value": test.pvalue,
        "rank_biserial_correlation": rank_biserial
    }

    results.append(result)

    print(f"\nFeature: {FEATURE_LABELS[feature]}")

    print(
        f"Cluster 0 median: {np.median(group_0):.4f}"
    )

    print(
        f"Cluster 1 median: {np.median(group_1):.4f}"
    )

    print(
        f"Mann-Whitney U: {test.statistic:.4f}"
    )

    print(
        f"P-value: {test.pvalue:.8f}"
    )

    print(
        f"Rank-biserial correlation: {rank_biserial:.4f}"
    )


# ==========================================
# 5. MULTIPLE TEST CORRECTION
# ==========================================

print("\n========== MULTIPLE TEST CORRECTION ==========\n")

results_df = pd.DataFrame(results)

# Bonferroni correction for two comparisons
number_of_tests = len(results_df)

results_df["adjusted_p_value"] = np.minimum(
    results_df["p_value"] * number_of_tests,
    1.0
)

results_df["significant"] = (
    results_df["adjusted_p_value"] < 0.05
)

print(
    results_df[
        [
            "feature",
            "p_value",
            "adjusted_p_value",
            "significant"
        ]
    ].to_string(index=False)
)


# ==========================================
# 6. SAVE RESULTS
# ==========================================

RESULT_FILE = (
    OUTPUT_DIR / "cluster_statistical_validation.csv"
)

results_df.to_csv(
    RESULT_FILE,
    index=False
)


# ==========================================
# 7. FINAL INTERPRETATION
# ==========================================

print("\n========== FINAL INTERPRETATION ==========\n")

for _, row in results_df.iterrows():

    feature_name = FEATURE_LABELS[row["feature"]]

    print(f"\n{feature_name}:")

    if row["adjusted_p_value"] < 0.05:
        print(
            "Statistically significant difference "
            "between the two clusters."
        )
    else:
        print(
            "No statistically significant difference "
            "detected after correction."
        )

    print(
        f"Effect size (rank-biserial): "
        f"{row['rank_biserial_correlation']:.4f}"
    )


print("\n========== VALIDATION COMPLETED ==========")

print("\nSaved files:")

print(
    OUTPUT_DIR / "cluster_statistical_summary.csv"
)

print(RESULT_FILE)

print("\n==========================================")
