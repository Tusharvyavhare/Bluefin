from pathlib import Path

import pandas as pd
import numpy as np


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

EVALUATION_DIR = ROOT / "ml-pipeline" / "data" / "model_evaluation"

PREDICTIONS_FILE = (
    EVALUATION_DIR / "bluefin_buffered_spatial_predictions.csv"
)

OUTPUT_DIR = EVALUATION_DIR

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 75)
print("BLUEFIN BUFFERED SPATIAL ERROR ANALYSIS")
print("=" * 75)

df = pd.read_csv(PREDICTIONS_FILE)

print("\n[1] DATASET SUMMARY")

print("Total predictions:", len(df))
print("Columns:", df.columns.tolist())


# ============================================================
# IDENTIFY REQUIRED COLUMNS
# ============================================================

required_columns = [
    "actual_species",
    "predicted_species",
    "correct",
    "fold"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# PREPARE DATA
# ============================================================

df["correct"] = (
    df["correct"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"true": True, "false": False})
)

if df["correct"].isna().any():
    raise ValueError("Invalid values found in correct column.")

df["fold"] = pd.to_numeric(df["fold"], errors="coerce")

df = df.dropna(
    subset=[
        "actual_species",
        "predicted_species",
        "fold",
        "correct"
    ]
).copy()

df["fold"] = df["fold"].astype(int)

correct = df[df["correct"]]
incorrect = df[~df["correct"]]


# ============================================================
# 1. OVERALL PERFORMANCE
# ============================================================

print("\n[2] OVERALL PERFORMANCE")

accuracy = df["correct"].mean() * 100

print("Total records:", len(df))
print("Correct predictions:", len(correct))
print("Incorrect predictions:", len(incorrect))
print("Accuracy:", round(accuracy, 2), "%")
print("Error rate:", round(100 - accuracy, 2), "%")


# ============================================================
# 2. SPECIES-WISE PERFORMANCE
# ============================================================

print("\n[3] SPECIES-WISE PERFORMANCE")

species_results = (
    df.groupby("actual_species")
    .agg(
        records=("correct", "size"),
        correct=("correct", "sum"),
        accuracy=("correct", "mean")
    )
    .reset_index()
)

species_results["accuracy"] *= 100

species_results["error_rate"] = (
    100 - species_results["accuracy"]
)

species_results = species_results.sort_values(
    "accuracy"
)

species_file = (
    OUTPUT_DIR / "bluefin_buffered_species_performance.csv"
)

species_results.to_csv(species_file, index=False)

print("\n20 WORST PERFORMING SPECIES:")

print(
    species_results.head(20).to_string(index=False)
)

print("\n20 BEST PERFORMING SPECIES:")

print(
    species_results.tail(20)
    .sort_values("accuracy", ascending=False)
    .to_string(index=False)
)


# ============================================================
# 3. SPECIES CONFUSION ANALYSIS
# ============================================================

print("\n[4] SPECIES CONFUSION ANALYSIS")

confusion = (
    incorrect.groupby(
        ["actual_species", "predicted_species"]
    )
    .size()
    .reset_index(name="errors")
    .sort_values("errors", ascending=False)
)

confusion_file = (
    OUTPUT_DIR / "bluefin_buffered_species_confusions.csv"
)

confusion.to_csv(confusion_file, index=False)

print("\nTOP 25 SPECIES CONFUSIONS:")

print(
    confusion.head(25).to_string(index=False)
)


# ============================================================
# 4. FOLD-WISE PERFORMANCE
# ============================================================

print("\n[5] FOLD-WISE PERFORMANCE")

fold_results = (
    df.groupby("fold")
    .agg(
        records=("correct", "size"),
        correct=("correct", "sum"),
        accuracy=("correct", "mean")
    )
    .reset_index()
)

fold_results["accuracy"] *= 100

print(fold_results.to_string(index=False))

fold_file = (
    OUTPUT_DIR / "bluefin_buffered_fold_performance.csv"
)

fold_results.to_csv(fold_file, index=False)


# ============================================================
# 5. GEOGRAPHIC ERROR ANALYSIS
# ============================================================

print("\n[6] GEOGRAPHIC ERROR ANALYSIS")

if {"latitude", "longitude"}.issubset(df.columns):

    df["latitude"] = pd.to_numeric(
        df["latitude"], errors="coerce"
    )

    df["longitude"] = pd.to_numeric(
        df["longitude"], errors="coerce"
    )

    geo_df = df.dropna(
        subset=["latitude", "longitude"]
    ).copy()

    geo_df["latitude_band"] = (
        np.floor(geo_df["latitude"] / 10) * 10
    )

    geo_df["longitude_band"] = (
        np.floor(geo_df["longitude"] / 10) * 10
    )

    geographic_results = (
        geo_df.groupby(
            ["latitude_band", "longitude_band"]
        )
        .agg(
            records=("correct", "size"),
            correct=("correct", "sum"),
            accuracy=("correct", "mean")
        )
        .reset_index()
    )

    geographic_results["accuracy"] *= 100

    geographic_results = geographic_results.sort_values(
        ["records", "accuracy"],
        ascending=[False, True]
    )

    geo_file = (
        OUTPUT_DIR / "bluefin_buffered_geographic_performance.csv"
    )

    geographic_results.to_csv(
        geo_file, index=False
    )

    print("\nGEOGRAPHIC PERFORMANCE:")

    print(
        geographic_results.head(30)
        .to_string(index=False)
    )

else:

    print(
        "Latitude and longitude are unavailable "
        "in the prediction file."
    )


# ============================================================
# 6. SAVE ERROR RECORDS
# ============================================================

error_file = (
    OUTPUT_DIR / "bluefin_buffered_incorrect_predictions.csv"
)

incorrect.to_csv(error_file, index=False)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("ANALYSIS COMPLETED")
print("=" * 75)

print("\nGenerated files:")

for file in [
    species_file,
    confusion_file,
    fold_file,
    error_file
]:

    print(file)

if "geo_file" in locals():
    print(geo_file)

print("\nOverall accuracy:", round(accuracy, 2), "%")

print("Total species:", df["actual_species"].nunique())

print("Total errors:", len(incorrect))