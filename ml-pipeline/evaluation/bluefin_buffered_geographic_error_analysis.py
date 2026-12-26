from pathlib import Path

import pandas as pd
import numpy as np


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATASET_FILE = (
    ROOT / "ml-pipeline" / "data" / "bluefin_ml_dataset.csv"
)

PREDICTIONS_FILE = (
    ROOT / "ml-pipeline" / "data" / "model_evaluation"
    / "bluefin_buffered_spatial_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "ml-pipeline" / "data" / "model_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 75)
print("BLUEFIN BUFFERED GEOGRAPHIC ERROR ANALYSIS")
print("=" * 75)

dataset = pd.read_csv(DATASET_FILE)
predictions = pd.read_csv(PREDICTIONS_FILE)

print("\n[1] DATA LOADING")

print("Dataset records:", len(dataset))
print("Prediction records:", len(predictions))


# ============================================================
# VALIDATE OBSERVATION IDS
# ============================================================

required_dataset = [
    "observation_id",
    "scientific_name",
    "latitude",
    "longitude"
]

required_predictions = [
    "observation_id",
    "actual_species",
    "predicted_species",
    "correct",
    "fold"
]

for col in required_dataset:
    if col not in dataset.columns:
        raise ValueError(f"Dataset missing column: {col}")

for col in required_predictions:
    if col not in predictions.columns:
        raise ValueError(f"Predictions missing column: {col}")


if dataset["observation_id"].duplicated().any():
    raise ValueError("Duplicate observation IDs in dataset.")

if predictions["observation_id"].duplicated().any():
    raise ValueError("Duplicate observation IDs in predictions.")


# ============================================================
# MERGE
# ============================================================

print("\n[2] MERGING DATA")

df = predictions.merge(
    dataset,
    on="observation_id",
    how="left",
    validate="one_to_one",
    suffixes=("_prediction", "_dataset")
)

print("Merged records:", len(df))

if df["latitude"].isna().any() or df["longitude"].isna().any():
    raise ValueError("Missing geographic coordinates after merge.")

if not (
    df["actual_species"] == df["scientific_name"]
).all():
    raise ValueError(
        "Species mismatch between predictions and original dataset."
    )

df["correct"] = (
    df["correct"]
    .astype(str)
    .str.lower()
    .map({"true": True, "false": False})
)

if df["correct"].isna().any():
    raise ValueError("Invalid correctness values.")

errors = df[~df["correct"]].copy()
correct = df[df["correct"]].copy()

print("Correct predictions:", len(correct))
print("Incorrect predictions:", len(errors))


# ============================================================
# 1. GEOGRAPHIC PERFORMANCE BY 10-DEGREE GRID
# ============================================================

print("\n[3] GEOGRAPHIC GRID ANALYSIS")

df["latitude_band"] = (
    np.floor(df["latitude"] / 10) * 10
)

df["longitude_band"] = (
    np.floor(df["longitude"] / 10) * 10
)
# Refresh filtered datasets after creating geographic columns
errors = df[~df["correct"]].copy()
correct = df[df["correct"]].copy()
geo = (
    df.groupby(["latitude_band", "longitude_band"])
    .agg(
        records=("correct", "size"),
        correct=("correct", "sum"),
        accuracy=("correct", "mean")
    )
    .reset_index()
)

geo["accuracy"] *= 100

geo = geo.sort_values(
    ["records", "accuracy"],
    ascending=[False, True]
)

geo_file = (
    OUTPUT_DIR / "bluefin_buffered_geographic_grid.csv"
)

geo.to_csv(geo_file, index=False)

print("\nGEOGRAPHIC GRID PERFORMANCE:")

print(geo.head(30).to_string(index=False))


# ============================================================
# 2. ERROR HOTSPOTS
# ============================================================

print("\n[4] ERROR HOTSPOTS")

hotspots = (
    errors.groupby(["latitude_band", "longitude_band"])
    .size()
    .reset_index(name="incorrect_predictions")
    .sort_values("incorrect_predictions", ascending=False)
)

hotspot_file = (
    OUTPUT_DIR / "bluefin_buffered_error_hotspots.csv"
)

hotspots.to_csv(hotspot_file, index=False)

print("\nTOP 20 ERROR HOTSPOTS:")

print(hotspots.head(20).to_string(index=False))


# ============================================================
# 3. DEPTH ANALYSIS
# ============================================================

print("\n[5] DEPTH ANALYSIS")

if "depth_m" in df.columns:

    df["depth_m"] = pd.to_numeric(
        df["depth_m"], errors="coerce"
    )

    bins = [
        -np.inf, 50, 200, 500, 1000, np.inf
    ]

    labels = [
        "0-50m",
        "50-200m",
        "200-500m",
        "500-1000m",
        "1000m+"
    ]

    df["depth_group"] = pd.cut(
        df["depth_m"],
        bins=bins,
        labels=labels
    )

    depth_results = (
        df.groupby("depth_group", observed=False)
        .agg(
            records=("correct", "size"),
            correct=("correct", "sum"),
            accuracy=("correct", "mean")
        )
        .reset_index()
    )

    depth_results["accuracy"] *= 100

    depth_file = (
        OUTPUT_DIR / "bluefin_buffered_depth_performance.csv"
    )

    depth_results.to_csv(depth_file, index=False)

    print(depth_results.to_string(index=False))

    print(
        "Missing depth records:",
        df["depth_m"].isna().sum()
    )


# ============================================================
# 4. ENVIRONMENTAL FEATURE AVAILABILITY
# ============================================================

print("\n[6] ENVIRONMENTAL FEATURE ANALYSIS")

environmental_features = [
    "sea_surface_temperature",
    "chlorophyll_a"
]

for feature in environmental_features:

    if feature not in df.columns:
        continue

    df[feature] = pd.to_numeric(
        df[feature], errors="coerce"
    )

    print("\nFeature:", feature)

    for status, subset in [
        ("Correct", correct),
        ("Incorrect", errors)
    ]:

        available = subset[feature].notna().sum()

        total = len(subset)

        percentage = available / total * 100

        print(
            status,
            "available:",
            available,
            "/",
            total,
            f"({percentage:.2f}%)"
        )


# ============================================================
# 5. SPECIES-SPECIFIC GEOGRAPHIC ERRORS
# ============================================================

print("\n[7] SPECIES-SPECIFIC ERROR ANALYSIS")

species_geo = (
    df.groupby("actual_species")
    .agg(
        records=("correct", "size"),
        accuracy=("correct", "mean"),
        mean_latitude=("latitude", "mean"),
        mean_longitude=("longitude", "mean")
    )
    .reset_index()
)

species_geo["accuracy"] *= 100

species_geo = species_geo.sort_values("accuracy")

species_geo_file = (
    OUTPUT_DIR / "bluefin_buffered_species_geography.csv"
)

species_geo.to_csv(species_geo_file, index=False)

print("\n20 WORST SPECIES WITH GEOGRAPHIC CENTROIDS:")

print(
    species_geo.head(20).to_string(index=False)
)


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 75)
print("GEOGRAPHIC ERROR ANALYSIS COMPLETED")
print("=" * 75)

for file in [
    geo_file,
    hotspot_file,
    species_geo_file
]:
    print(file)

if "depth_file" in locals():
    print(depth_file)

print("\nAnalysis records:", len(df))
print("Geographic error records:", len(errors))