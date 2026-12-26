from pathlib import Path

import pandas as pd
import numpy as np


# ============================================================
# BLUEFIN SPECIES GEOGRAPHIC CONFUSION ANALYSIS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    ROOT / "ml-pipeline" / "data" /
    "bluefin_ml_dataset.csv"
)

PREDICTION_PATH = (
    ROOT / "ml-pipeline" / "data" /
    "model_evaluation" /
    "bluefin_buffered_spatial_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "ml-pipeline" / "data" /
    "model_evaluation" /
    "geographic_confusion"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. LOAD DATA
# ============================================================

print("=" * 75)
print("BLUEFIN SPECIES GEOGRAPHIC CONFUSION ANALYSIS")
print("=" * 75)

dataset = pd.read_csv(DATASET_PATH)

predictions = pd.read_csv(PREDICTION_PATH)

print("\nDataset records:", len(dataset))
print("Prediction records:", len(predictions))


# ============================================================
# 2. MERGE DATA
# ============================================================

df = predictions.merge(
    dataset[
        [
            "observation_id",
            "latitude",
            "longitude",
            "depth_m",
            "observation_date"
        ]
    ],
    on="observation_id",
    how="left",
    validate="one_to_one"
)

df["latitude"] = pd.to_numeric(
    df["latitude"], errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"], errors="coerce"
)

df["depth_m"] = pd.to_numeric(
    df["depth_m"], errors="coerce"
)

df["observation_date"] = pd.to_datetime(
    df["observation_date"], errors="coerce"
)

df = df.dropna(
    subset=["latitude", "longitude"]
).copy()

print("\nMerged valid-coordinate records:", len(df))


# ============================================================
# 3. SELECT IMPORTANT SPECIES
# ============================================================

TARGET_SPECIES = [
    "Sebastes atrovirens",
    "Sebastes miniatus",
    "Sebastes auriculatus",
    "Cebidichthys violaceus",
    "Merlangius merlangus",
    "Hippoglossoides platessoides",
    "Melanogrammus aeglefinus",
    "Clupea harengus",
    "Salmo trutta",
    "Nemadactylus macropterus",
    "Trachipterus trachypterus",
    "Gadus morhua"
]


# ============================================================
# 4. CREATE GEOGRAPHIC GRID
# ============================================================

GRID_SIZE = 5

df["latitude_band"] = (
    np.floor(df["latitude"] / GRID_SIZE) * GRID_SIZE
).astype(int)

df["longitude_band"] = (
    np.floor(df["longitude"] / GRID_SIZE) * GRID_SIZE
).astype(int)

df["geographic_cell"] = (
    df["latitude_band"].astype(str)
    + "_"
    + df["longitude_band"].astype(str)
)


# ============================================================
# 5. ACTUAL SPECIES DISTRIBUTION
# ============================================================

actual_distribution = (
    df[
        df["actual_species"].isin(TARGET_SPECIES)
    ]
    .groupby(
        [
            "actual_species",
            "latitude_band",
            "longitude_band",
            "geographic_cell"
        ]
    )
    .size()
    .reset_index(name="actual_records")
)

actual_distribution.to_csv(
    OUTPUT_DIR / "actual_species_geographic_distribution.csv",
    index=False
)


# ============================================================
# 6. PREDICTED SPECIES DISTRIBUTION
# ============================================================

predicted_distribution = (
    df[
        df["predicted_species"].isin(TARGET_SPECIES)
    ]
    .groupby(
        [
            "predicted_species",
            "latitude_band",
            "longitude_band",
            "geographic_cell"
        ]
    )
    .size()
    .reset_index(name="predicted_records")
)

predicted_distribution.to_csv(
    OUTPUT_DIR / "predicted_species_geographic_distribution.csv",
    index=False
)


# ============================================================
# 7. GEOGRAPHIC CONFUSION PAIRS
# ============================================================

confused = df[
    (df["actual_species"] != df["predicted_species"])
    & df["actual_species"].isin(TARGET_SPECIES)
].copy()

confusion_distribution = (
    confused.groupby(
        [
            "actual_species",
            "predicted_species",
            "latitude_band",
            "longitude_band",
            "geographic_cell"
        ]
    )
    .size()
    .reset_index(name="errors")
    .sort_values("errors", ascending=False)
)

confusion_distribution.to_csv(
    OUTPUT_DIR / "geographic_confusion_pairs.csv",
    index=False
)


# ============================================================
# 8. SPECIES PERFORMANCE BY GEOGRAPHIC CELL
# ============================================================

regional_performance = (
    df[
        df["actual_species"].isin(TARGET_SPECIES)
    ]
    .groupby(
        [
            "actual_species",
            "latitude_band",
            "longitude_band",
            "geographic_cell"
        ]
    )
    .agg(
        records=("correct", "size"),
        correct=("correct", "sum")
    )
    .reset_index()
)

regional_performance["incorrect"] = (
    regional_performance["records"]
    - regional_performance["correct"]
)

regional_performance["accuracy"] = (
    regional_performance["correct"]
    / regional_performance["records"]
    * 100
)

regional_performance.to_csv(
    OUTPUT_DIR / "species_regional_performance.csv",
    index=False
)


# ============================================================
# 9. TOP CONFUSION PAIRS
# ============================================================

print("\n========== TOP GEOGRAPHIC CONFUSIONS ==========")

print(
    confusion_distribution.head(25).to_string(index=False)
)


# ============================================================
# 10. WORST SPECIES REGIONS
# ============================================================

print("\n========== WORST SPECIES REGIONS ==========")

worst_regions = (
    regional_performance[
        regional_performance["records"] >= 10
    ]
    .sort_values("accuracy")
)

print(
    worst_regions.head(30).to_string(index=False)
)


# ============================================================
# 11. COMPLETION
# ============================================================

print("\n" + "=" * 75)
print("ANALYSIS COMPLETED")
print("=" * 75)

print("\nOutput directory:")
print(OUTPUT_DIR)