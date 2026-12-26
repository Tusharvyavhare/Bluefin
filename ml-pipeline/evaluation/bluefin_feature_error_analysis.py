import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# BLUEFIN FEATURE ERROR ANALYSIS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "ml-pipeline" / "data"
EVAL_DIR = DATA_DIR / "model_evaluation"

PREDICTIONS_FILE = (
    EVAL_DIR / "bluefin_species_spatial_predictions.csv"
)

DATASET_FILE = DATA_DIR / "bluefin_ml_dataset.csv"

OUTPUT_DIR = EVAL_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


print("=" * 75)
print("BLUEFIN FEATURE ERROR ANALYSIS")
print("=" * 75)


# ============================================================
# 1. LOAD DATA
# ============================================================

print("\n[1] LOADING DATA")

predictions = pd.read_csv(PREDICTIONS_FILE)
dataset = pd.read_csv(DATASET_FILE)

df = predictions[
    (predictions["resolution"] == 4)
    & (predictions["model"] == "RandomForest")
].copy()

df = df.merge(
    dataset,
    on="observation_id",
    how="left",
    validate="one_to_one"
)

print("Total observations:", len(df))


# ============================================================
# 2. PREPARE FEATURES
# ============================================================

print("\n[2] PREPARING FEATURES")

df["observation_date"] = pd.to_datetime(
    df["observation_date"],
    errors="coerce"
)

df["observation_year"] = (
    df["observation_date"].dt.year
)

df["observation_month"] = (
    df["observation_date"].dt.month
)

numeric_features = [
    "latitude",
    "longitude",
    "depth_m",
    "sea_surface_temperature",
    "chlorophyll_a"
]

for column in numeric_features:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

df["prediction_correct"] = (
    df["actual_species"] == df["predicted_species"]
)

correct = df[df["prediction_correct"]].copy()
incorrect = df[~df["prediction_correct"]].copy()

print("Correct predictions:", len(correct))
print("Incorrect predictions:", len(incorrect))


# ============================================================
# 3. OVERALL FEATURE COMPARISON
# ============================================================

print("\n[3] CORRECT VS INCORRECT FEATURE COMPARISON")

comparison = []

features = numeric_features + [
    "observation_year",
    "observation_month"
]

for feature in features:

    comparison.append({
        "feature": feature,

        "correct_count": correct[feature].count(),
        "incorrect_count": incorrect[feature].count(),

        "correct_mean": correct[feature].mean(),
        "incorrect_mean": incorrect[feature].mean(),

        "correct_median": correct[feature].median(),
        "incorrect_median": incorrect[feature].median(),

        "correct_missing_pct": (
            correct[feature].isna().mean() * 100
        ),

        "incorrect_missing_pct": (
            incorrect[feature].isna().mean() * 100
        )
    })

comparison_df = pd.DataFrame(comparison)

print(
    comparison_df.round(3).to_string(index=False)
)

comparison_df.to_csv(
    OUTPUT_DIR / "bluefin_correct_incorrect_feature_comparison.csv",
    index=False
)


# ============================================================
# 4. SPECIES-WISE ERROR RATE
# ============================================================

print("\n[4] SPECIES-WISE ERROR RATE")

species_errors = (
    df.groupby("actual_species")
    .agg(
        total_records=("prediction_correct", "size"),
        correct_records=("prediction_correct", "sum")
    )
    .reset_index()
)

species_errors["incorrect_records"] = (
    species_errors["total_records"]
    - species_errors["correct_records"]
)

species_errors["accuracy_pct"] = (
    species_errors["correct_records"]
    / species_errors["total_records"]
    * 100
).round(2)

species_errors["error_pct"] = (
    100 - species_errors["accuracy_pct"]
).round(2)

species_errors = species_errors.sort_values(
    "error_pct",
    ascending=False
)

print("\n10 species with highest error rate:")

print(
    species_errors.head(10).to_string(index=False)
)

species_errors.to_csv(
    OUTPUT_DIR / "bluefin_species_error_rates.csv",
    index=False
)


# ============================================================
# 5. ENVIRONMENTAL DATA COVERAGE
# ============================================================

print("\n[5] ENVIRONMENTAL DATA COVERAGE")

environmental_features = [
    "sea_surface_temperature",
    "chlorophyll_a"
]

coverage_results = []

for feature in environmental_features:

    coverage_results.append({
        "feature": feature,

        "correct_available": correct[feature].notna().sum(),

        "incorrect_available": incorrect[feature].notna().sum(),

        "correct_missing_pct": round(
            correct[feature].isna().mean() * 100, 2
        ),

        "incorrect_missing_pct": round(
            incorrect[feature].isna().mean() * 100, 2
        )
    })

coverage_df = pd.DataFrame(coverage_results)

print(coverage_df.to_string(index=False))

coverage_df.to_csv(
    OUTPUT_DIR / "bluefin_environmental_error_coverage.csv",
    index=False
)


# ============================================================
# 6. ANALYZE TOP CONFUSION PAIRS
# ============================================================

print("\n[6] TOP CONFUSION PAIR FEATURE ANALYSIS")

errors = incorrect.copy()

top_pairs = (
    errors.groupby(
        ["actual_species", "predicted_species"]
    )
    .size()
    .reset_index(name="error_count")
    .sort_values("error_count", ascending=False)
    .head(20)
)

pair_results = []

for _, pair in top_pairs.iterrows():

    actual = pair["actual_species"]
    predicted = pair["predicted_species"]

    actual_data = df[
        df["actual_species"] == actual
    ]

    predicted_class_data = df[
        df["actual_species"] == predicted
    ]

    row = {
        "actual_species": actual,
        "predicted_species": predicted,
        "error_count": pair["error_count"]
    }

    for feature in features:

        row[f"actual_{feature}_median"] = (
            actual_data[feature].median()
        )

        row[f"predicted_class_{feature}_median"] = (
            predicted_class_data[feature].median()
        )

    pair_results.append(row)

pair_df = pd.DataFrame(pair_results)

print(pair_df.round(3).to_string(index=False))

pair_df.to_csv(
    OUTPUT_DIR / "bluefin_confusion_pair_feature_analysis.csv",
    index=False
)


# ============================================================
# 7. YEAR-WISE ERROR ANALYSIS
# ============================================================

print("\n[7] YEAR-WISE ERROR ANALYSIS")

year_analysis = (
    df.dropna(subset=["observation_year"])
    .groupby("observation_year")
    .agg(
        total_records=("prediction_correct", "size"),
        correct_records=("prediction_correct", "sum")
    )
    .reset_index()
)

year_analysis["error_records"] = (
    year_analysis["total_records"]
    - year_analysis["correct_records"]
)

year_analysis["accuracy_pct"] = (
    year_analysis["correct_records"]
    / year_analysis["total_records"]
    * 100
).round(2)

print(
    year_analysis.sort_values(
        "observation_year"
    ).to_string(index=False)
)

year_analysis.to_csv(
    OUTPUT_DIR / "bluefin_year_wise_error_analysis.csv",
    index=False
)


# ============================================================
# 8. DEPTH-WISE ERROR ANALYSIS
# ============================================================

print("\n[8] DEPTH-WISE ERROR ANALYSIS")

depth_bins = [
    -0.001,
    50,
    200,
    500,
    1000,
    float("inf")
]

depth_labels = [
    "0-50m",
    "50-200m",
    "200-500m",
    "500-1000m",
    "1000m+"
]

df["depth_category"] = pd.cut(
    df["depth_m"],
    bins=depth_bins,
    labels=depth_labels
)

depth_analysis = (
    df.groupby(
        "depth_category",
        observed=False
    )
    .agg(
        total_records=("prediction_correct", "size"),
        correct_records=("prediction_correct", "sum")
    )
    .reset_index()
)

depth_analysis["accuracy_pct"] = (
    depth_analysis["correct_records"]
    / depth_analysis["total_records"].replace(0, np.nan)
    * 100
).round(2)

print(depth_analysis.to_string(index=False))

depth_analysis.to_csv(
    OUTPUT_DIR / "bluefin_depth_wise_error_analysis.csv",
    index=False
)


# ============================================================
# 9. SAVE MISCLASSIFIED RECORDS WITH FEATURES
# ============================================================

print("\n[9] EXPORTING MISCLASSIFIED RECORDS")

error_columns = [
    "observation_id",
    "actual_species",
    "predicted_species",
    "latitude",
    "longitude",
    "observation_date",
    "observation_year",
    "observation_month",
    "depth_m",
    "sea_surface_temperature",
    "chlorophyll_a"
]

errors[
    [c for c in error_columns if c in errors.columns]
].to_csv(
    OUTPUT_DIR / "bluefin_feature_level_misclassifications.csv",
    index=False
)


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("FEATURE ERROR ANALYSIS COMPLETED")
print("=" * 75)

print("\nGenerated files:")

for file in sorted(
    OUTPUT_DIR.glob("bluefin_*feature*.csv")
):
    print(file.name)

print("bluefin_species_error_rates.csv")
print("bluefin_environmental_error_coverage.csv")
print("bluefin_year_wise_error_analysis.csv")
print("bluefin_depth_wise_error_analysis.csv")

print("\nOutput directory:")
print(OUTPUT_DIR)