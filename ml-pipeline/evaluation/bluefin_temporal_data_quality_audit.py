import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# BLUEFIN TEMPORAL DATA QUALITY AUDIT
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "ml-pipeline" / "data"
EVAL_DIR = DATA_DIR / "model_evaluation"

DATASET_FILE = DATA_DIR / "bluefin_ml_dataset.csv"

PREDICTIONS_FILE = (
    EVAL_DIR / "bluefin_species_spatial_predictions.csv"
)

OUTPUT_DIR = EVAL_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


print("=" * 75)
print("BLUEFIN TEMPORAL DATA QUALITY AUDIT")
print("=" * 75)


# ============================================================
# 1. LOAD DATA
# ============================================================

print("\n[1] LOADING DATA")

data = pd.read_csv(DATASET_FILE)
predictions = pd.read_csv(PREDICTIONS_FILE)

predictions = predictions[
    (predictions["resolution"] == 4)
    & (predictions["model"] == "RandomForest")
].copy()

df = predictions.merge(
    data,
    on="observation_id",
    how="left",
    validate="one_to_one"
)

df["observation_date"] = pd.to_datetime(
    df["observation_date"],
    errors="coerce"
)

df["observation_year"] = (
    df["observation_date"].dt.year
)

df["prediction_correct"] = (
    df["actual_species"] == df["predicted_species"]
)

print("Dataset records:", len(data))
print("Prediction records:", len(predictions))
print("Merged records:", len(df))


# ============================================================
# 2. DATASET INTEGRITY
# ============================================================

print("\n[2] DATASET INTEGRITY")

print("Duplicate observation IDs:", data["observation_id"].duplicated().sum())

print(
    "Duplicate complete rows:",
    data.duplicated().sum()
)

print(
    "Missing observation dates:",
    data["observation_date"].isna().sum()
)

print(
    "Missing scientific names:",
    data["scientific_name"].isna().sum()
)

print(
    "Unique species:",
    data["scientific_name"].nunique()
)

integrity = pd.DataFrame({
    "check": [
        "Total records",
        "Duplicate observation IDs",
        "Duplicate complete rows",
        "Missing dates",
        "Missing scientific names",
        "Unique species"
    ],
    "value": [
        len(data),
        data["observation_id"].duplicated().sum(),
        data.duplicated().sum(),
        data["observation_date"].isna().sum(),
        data["scientific_name"].isna().sum(),
        data["scientific_name"].nunique()
    ]
})

integrity.to_csv(
    OUTPUT_DIR / "bluefin_data_integrity_audit.csv",
    index=False
)


# ============================================================
# 3. YEAR-WISE DATA DISTRIBUTION
# ============================================================

print("\n[3] YEAR-WISE DATA DISTRIBUTION")

year_distribution = (
    df.dropna(subset=["observation_year"])
    .groupby("observation_year")
    .agg(
        total_records=("observation_id", "size"),
        correct_predictions=("prediction_correct", "sum")
    )
    .reset_index()
)

year_distribution["incorrect_predictions"] = (
    year_distribution["total_records"]
    - year_distribution["correct_predictions"]
)

year_distribution["dataset_percentage"] = (
    year_distribution["total_records"]
    / len(df) * 100
).round(2)

year_distribution["accuracy_pct"] = (
    year_distribution["correct_predictions"]
    / year_distribution["total_records"]
    * 100
).round(2)

print(
    year_distribution.tail(20).to_string(index=False)
)

year_distribution.to_csv(
    OUTPUT_DIR / "bluefin_temporal_distribution.csv",
    index=False
)


# ============================================================
# 4. SPECIES-WISE YEAR DISTRIBUTION
# ============================================================

print("\n[4] SPECIES-WISE YEAR DISTRIBUTION")

species_year = (
    df.dropna(subset=["observation_year"])
    .groupby(
        ["actual_species", "observation_year"]
    )
    .agg(
        records=("observation_id", "size"),
        correct=("prediction_correct", "sum")
    )
    .reset_index()
)

species_year["accuracy_pct"] = (
    species_year["correct"]
    / species_year["records"]
    * 100
).round(2)

species_year.to_csv(
    OUTPUT_DIR / "bluefin_species_year_distribution.csv",
    index=False
)

recent_species = (
    species_year[
        species_year["observation_year"] >= 2024
    ]
    .sort_values(
        ["observation_year", "records"],
        ascending=[False, False]
    )
)

print("\nTop species records from recent years:")

print(
    recent_species.head(30).to_string(index=False)
)


# ============================================================
# 5. FOLD-WISE TEMPORAL DISTRIBUTION
# ============================================================

print("\n[5] FOLD-WISE TEMPORAL DISTRIBUTION")

fold_year = (
    df.dropna(subset=["observation_year"])
    .groupby(
        ["fold", "observation_year"]
    )
    .agg(
        records=("observation_id", "size"),
        correct=("prediction_correct", "sum")
    )
    .reset_index()
)

fold_year["accuracy_pct"] = (
    fold_year["correct"]
    / fold_year["records"]
    * 100
).round(2)

print(
    fold_year[
        fold_year["observation_year"] >= 2022
    ].to_string(index=False)
)

fold_year.to_csv(
    OUTPUT_DIR / "bluefin_fold_year_distribution.csv",
    index=False
)


# ============================================================
# 6. SPECIES RECORD COUNT DISTRIBUTION
# ============================================================

print("\n[6] SPECIES RECORD COUNTS")

species_counts = (
    data.groupby("scientific_name")
    .size()
    .reset_index(name="record_count")
    .sort_values("record_count", ascending=False)
)

print("\nSpecies count statistics:")

print(species_counts["record_count"].describe())

print("\nLowest 15 species counts:")

print(species_counts.tail(15).to_string(index=False))

print("\nHighest 15 species counts:")

print(species_counts.head(15).to_string(index=False))

species_counts.to_csv(
    OUTPUT_DIR / "bluefin_species_record_counts_audit.csv",
    index=False
)


# ============================================================
# 7. FEATURE AVAILABILITY BY YEAR
# ============================================================

print("\n[7] FEATURE AVAILABILITY BY YEAR")

features = [
    "depth_m",
    "sea_surface_temperature",
    "chlorophyll_a"
]

for feature in features:
    df[feature] = pd.to_numeric(
        df[feature],
        errors="coerce"
    )

availability = (
    df.dropna(subset=["observation_year"])
    .groupby("observation_year")
    .agg(
        total_records=("observation_id", "size"),
        depth_available=("depth_m", "count"),
        sst_available=("sea_surface_temperature", "count"),
        chlorophyll_available=("chlorophyll_a", "count")
    )
    .reset_index()
)

for column in [
    "depth_available",
    "sst_available",
    "chlorophyll_available"
]:
    availability[column + "_pct"] = (
        availability[column]
        / availability["total_records"]
        * 100
    ).round(2)

print(
    availability.tail(20).to_string(index=False)
)

availability.to_csv(
    OUTPUT_DIR / "bluefin_feature_availability_by_year.csv",
    index=False
)


# ============================================================
# 8. YEAR-WISE SPECIES DIVERSITY
# ============================================================

print("\n[8] YEAR-WISE SPECIES DIVERSITY")

diversity = (
    df.dropna(subset=["observation_year"])
    .groupby("observation_year")
    .agg(
        records=("observation_id", "size"),
        unique_species=("actual_species", "nunique")
    )
    .reset_index()
)

print(diversity.tail(20).to_string(index=False))

diversity.to_csv(
    OUTPUT_DIR / "bluefin_year_wise_species_diversity.csv",
    index=False
)


# ============================================================
# 9. COORDINATE DUPLICATE AUDIT
# ============================================================

print("\n[9] COORDINATE DUPLICATE AUDIT")

coordinate_data = data.copy()

coordinate_data["latitude"] = pd.to_numeric(
    coordinate_data["latitude"],
    errors="coerce"
)

coordinate_data["longitude"] = pd.to_numeric(
    coordinate_data["longitude"],
    errors="coerce"
)

coordinate_data["observation_date"] = pd.to_datetime(
    coordinate_data["observation_date"],
    errors="coerce"
)

coordinate_duplicates = (
    coordinate_data.groupby(
        [
            "scientific_name",
            "latitude",
            "longitude",
            "observation_date"
        ],
        dropna=False
    )
    .size()
    .reset_index(name="duplicate_count")
)

coordinate_duplicates = coordinate_duplicates[
    coordinate_duplicates["duplicate_count"] > 1
].sort_values(
    "duplicate_count",
    ascending=False
)

print(
    "Repeated species-coordinate-date groups:",
    len(coordinate_duplicates)
)

print("\nTop repeated groups:")

print(
    coordinate_duplicates.head(20).to_string(index=False)
)

coordinate_duplicates.to_csv(
    OUTPUT_DIR / "bluefin_coordinate_duplicate_audit.csv",
    index=False
)


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("TEMPORAL DATA QUALITY AUDIT COMPLETED")
print("=" * 75)

print("\nGenerated files:")

for file in sorted(
    OUTPUT_DIR.glob("bluefin_*audit.csv")
):
    print(file.name)

print("\nAdditional temporal reports:")

for file in sorted(
    OUTPUT_DIR.glob("bluefin_*year*.csv")
):
    print(file.name)

print("\nOutput directory:")
print(OUTPUT_DIR)