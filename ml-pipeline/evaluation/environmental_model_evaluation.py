
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.metrics import silhouette_score


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "ml-pipeline" / "data"

VISUALIZATION_DIR = DATA_DIR / "visualizations"

VISUALIZATION_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_FILE = (
    DATA_DIR / "bluefin_environmental_clusters.csv"
)

STABILITY_FILE = (
    DATA_DIR / "bluefin_cluster_stability.csv"
)

STATISTICAL_FILE = (
    VISUALIZATION_DIR / "cluster_statistical_validation.csv"
)

GEOGRAPHIC_FILE = (
    VISUALIZATION_DIR / "cluster_geographic_summary.csv"
)

SPECIES_FILE = (
    VISUALIZATION_DIR / "cluster_geographic_species.csv"
)

REPORT_CSV = (
    VISUALIZATION_DIR / "bluefin_environmental_model_evaluation.csv"
)

REPORT_TXT = (
    VISUALIZATION_DIR / "bluefin_environmental_model_evaluation.txt"
)

CLUSTER_COLUMN = "environmental_cluster"

FEATURES = [
    "sst_scaled",
    "chlorophyll_scaled"
]

print("\n========== BLUEFIN ENVIRONMENTAL MODEL EVALUATION ==========\n")


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================

def load_csv(file_path, required=True):

    if not file_path.exists():

        if required:
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

        print(f"[WARNING] Optional file missing: {file_path.name}")

        return None

    return pd.read_csv(file_path)


def add_result(results, category, metric, value, interpretation):

    results.append({
        "category": category,
        "metric": metric,
        "value": value,
        "interpretation": interpretation
    })


# ==================================================
# 3. LOAD DATA
# ==================================================

print("[1/7] Loading datasets...")

df = load_csv(CLUSTER_FILE)

stability_df = load_csv(
    STABILITY_FILE,
    required=False
)

statistical_df = load_csv(
    STATISTICAL_FILE,
    required=False
)

geographic_df = load_csv(
    GEOGRAPHIC_FILE,
    required=False
)

species_df = load_csv(
    SPECIES_FILE,
    required=False
)

required_columns = [
    CLUSTER_COLUMN,
    "latitude",
    "longitude",
    "sea_surface_temperature",
    "chlorophyll_a",
    *FEATURES
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing dataset columns: {missing_columns}"
    )

df = df.dropna(
    subset=required_columns
).copy()

cluster_values = sorted(
    df[CLUSTER_COLUMN].unique()
)

if len(cluster_values) != 2:
    raise ValueError(
        f"Expected 2 clusters, found {len(cluster_values)}"
    )

cluster_0 = df[
    df[CLUSTER_COLUMN] == cluster_values[0]
]

cluster_1 = df[
    df[CLUSTER_COLUMN] == cluster_values[1]
]

results = []

print("Dataset loaded successfully.")
print("Valid observations:", len(df))
print("Number of clusters:", len(cluster_values))


# ==================================================
# 4. CLUSTERING PERFORMANCE
# ==================================================

print("\n[2/7] Evaluating clustering performance...")

silhouette = silhouette_score(
    df[FEATURES],
    df[CLUSTER_COLUMN]
)

cluster_counts = df[CLUSTER_COLUMN].value_counts()

add_result(
    results,
    "Clustering",
    "Silhouette Score",
    round(silhouette, 4),
    "Measures separation between the two environmental clusters."
)

for cluster, count in cluster_counts.items():

    percentage = (count / len(df)) * 100

    add_result(
        results,
        "Clustering",
        f"Cluster {cluster} observations",
        int(count),
        f"{percentage:.2f}% of complete observations."
    )

print("Silhouette score:", round(silhouette, 4))


# ==================================================
# 5. ENVIRONMENTAL FEATURE ANALYSIS
# ==================================================

print("\n[3/7] Evaluating environmental features...")

for feature in [
    "sea_surface_temperature",
    "chlorophyll_a"
]:

    cluster0_mean = cluster_0[feature].mean()
    cluster1_mean = cluster_1[feature].mean()

    cluster0_median = cluster_0[feature].median()
    cluster1_median = cluster_1[feature].median()

    add_result(
        results,
        "Environmental Analysis",
        f"{feature} Cluster 0 mean",
        round(cluster0_mean, 4),
        f"Cluster 0 median: {cluster0_median:.4f}"
    )

    add_result(
        results,
        "Environmental Analysis",
        f"{feature} Cluster 1 mean",
        round(cluster1_mean, 4),
        f"Cluster 1 median: {cluster1_median:.4f}"
    )

    print(
        f"{feature}: "
        f"Cluster 0 = {cluster0_mean:.4f}, "
        f"Cluster 1 = {cluster1_mean:.4f}"
    )


# ==================================================
# 6. CLUSTER STABILITY
# ==================================================

print("\n[4/7] Evaluating cluster stability...")

if stability_df is not None:

    if "ari" in stability_df.columns:

        ari_column = "ari"

    elif "adjusted_rand_score" in stability_df.columns:

        ari_column = "adjusted_rand_score"

    else:

        ari_column = None

    if ari_column is not None:

        ari_values = pd.to_numeric(
            stability_df[ari_column],
            errors="coerce"
        ).dropna()

        if not ari_values.empty:

            add_result(
                results,
                "Stability",
                "Stability test runs",
                len(ari_values),
                "Number of valid resampling experiments."
            )

            add_result(
                results,
                "Stability",
                "Average ARI",
                round(ari_values.mean(), 4),
                "Average agreement with baseline clustering."
            )

            add_result(
                results,
                "Stability",
                "Minimum ARI",
                round(ari_values.min(), 4),
                "Lowest agreement across resampling experiments."
            )

            add_result(
                results,
                "Stability",
                "Maximum ARI",
                round(ari_values.max(), 4),
                "Highest agreement across resampling experiments."
            )

            add_result(
                results,
                "Stability",
                "ARI standard deviation",
                round(ari_values.std(ddof=0), 4),
                "Variation in agreement across experiments."
            )

            print(
                "Average ARI:",
                round(ari_values.mean(), 4)
            )

        else:

            print("[WARNING] No valid ARI values found.")

    else:

        print(
            "[WARNING] Could not identify ARI column. "
            "Check the stability CSV."
        )

else:

    print("[WARNING] Stability results unavailable.")


# ==================================================
# 7. STATISTICAL VALIDATION
# ==================================================

print("\n[5/7] Evaluating statistical validation...")

if statistical_df is not None:

    required_stat_columns = [
        "feature",
        "p_value",
        "adjusted_p_value",
        "rank_biserial_correlation"
    ]

    if all(
        column in statistical_df.columns
        for column in required_stat_columns
    ):

        for _, row in statistical_df.iterrows():

            feature = row["feature"]

            adjusted_p = float(
                row["adjusted_p_value"]
            )

            effect = float(
                row["rank_biserial_correlation"]
            )

            significant = adjusted_p < 0.05

            add_result(
                results,
                "Statistical Validation",
                f"{feature} adjusted p-value",
                adjusted_p,
                (
                    "Significant difference detected."
                    if significant
                    else "No significant difference detected."
                )
            )

            add_result(
                results,
                "Statistical Validation",
                f"{feature} rank-biserial correlation",
                round(effect, 4),
                "Measures direction and magnitude of distribution difference."
            )

            print(
                f"{feature}: "
                f"Adjusted p-value = {adjusted_p:.8e}"
            )

    else:

        print(
            "[WARNING] Statistical CSV has unexpected columns."
        )

else:

    print("[WARNING] Statistical results unavailable.")


# ==================================================
# 8. GEOGRAPHIC ANALYSIS
# ==================================================

print("\n[6/7] Evaluating geographic coverage...")

if geographic_df is not None:

    if CLUSTER_COLUMN in geographic_df.columns:

        for _, row in geographic_df.iterrows():

            cluster = row[CLUSTER_COLUMN]

            add_result(
                results,
                "Geographic Analysis",
                f"Cluster {cluster} average latitude",
                round(row["average_latitude"], 4),
                "Mean latitude of observations."
            )

            add_result(
                results,
                "Geographic Analysis",
                f"Cluster {cluster} average longitude",
                round(row["average_longitude"], 4),
                "Arithmetic mean longitude; interpret cautiously across the date line."
            )

            add_result(
                results,
                "Geographic Analysis",
                f"Cluster {cluster} observations",
                int(row["observations"]),
                "Number of geographic observations."
            )

    else:

        print(
            "[WARNING] Geographic summary has unexpected columns."
        )

else:

    print("[WARNING] Geographic results unavailable.")


# ==================================================
# 9. SPECIES DISTRIBUTION
# ==================================================

if species_df is not None:

    print("\nSpecies distribution:")

    print(species_df.to_string(index=False))

    for _, row in species_df.iterrows():

        cluster = row[CLUSTER_COLUMN]

        for species in species_df.columns:

            if species == CLUSTER_COLUMN:
                continue

            add_result(
                results,
                "Species Distribution",
                f"Cluster {cluster}: {species}",
                int(row[species]),
                "Number of observations for this species."
            )


# ==================================================
# 10. COMPILE FINAL REPORT
# ==================================================

print("\n[7/7] Compiling final evaluation report...")

report = pd.DataFrame(results)

report.to_csv(
    REPORT_CSV,
    index=False
)

# Create readable text report

lines = []

lines.append("=" * 65)
lines.append("BLUEFIN ENVIRONMENTAL MODEL EVALUATION REPORT")
lines.append("=" * 65)

lines.append("")
lines.append(f"Total observations: {len(df)}")
lines.append(f"Number of clusters: {len(cluster_values)}")
lines.append(f"Cluster sizes: {cluster_counts.to_dict()}")

lines.append("")
lines.append("EVALUATION RESULTS")
lines.append("-" * 65)

for category in report["category"].unique():

    lines.append("")
    lines.append(category.upper())
    lines.append("-" * 40)

    category_data = report[
        report["category"] == category
    ]

    for _, row in category_data.iterrows():

        lines.append(
            f"{row['metric']}: {row['value']}"
        )

        lines.append(
            f"Interpretation: {row['interpretation']}"
        )

lines.append("")
lines.append("SCIENTIFIC LIMITATIONS")
lines.append("-" * 65)

lines.append(
    "1. Only 171 observations have complete environmental features."
)

lines.append(
    "2. The dataset represents only three fish species."
)

lines.append(
    "3. Environmental measurements are sparse relative to "
    "the complete fish observation dataset."
)

lines.append(
    "4. KMeans clustering is exploratory and does not prove "
    "ecological habitat preferences."
)

lines.append(
    "5. Stability testing measures agreement with the baseline "
    "under the chosen resampling procedure."
)

lines.append(
    "6. Statistical tests compare features used to construct "
    "the clusters, so they are not independent validation."
)

lines.append(
    "7. Geographic observations may be affected by sampling bias "
    "and spatial autocorrelation."
)

lines.append("")
lines.append("=" * 65)
lines.append("END OF REPORT")
lines.append("=" * 65)

with open(
    REPORT_TXT,
    "w",
    encoding="utf-8"
) as file:

    file.write("\n".join(lines))


# ==================================================
# 11. FINAL OUTPUT
# ==================================================

print("\n========== EVALUATION COMPLETED ==========\n")

print("Total observations:", len(df))
print("Clusters:", len(cluster_values))
print("Silhouette score:", round(silhouette, 4))

print("\nGenerated reports:")

print("[SUCCESS]", REPORT_CSV)
print("[SUCCESS]", REPORT_TXT)

print("\n==========================================")
