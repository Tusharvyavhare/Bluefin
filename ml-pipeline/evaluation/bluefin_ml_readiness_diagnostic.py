from pathlib import Path

import numpy as np
import pandas as pd


# =====================================================
# CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "bluefin_ml_dataset.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "model_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# LOAD DATA
# =====================================================

print("\n" + "=" * 65)
print("BLUEFIN ML DATASET READINESS DIAGNOSTICS")
print("=" * 65)

df = pd.read_csv(INPUT_FILE)

df["observation_date"] = pd.to_datetime(
    df["observation_date"],
    errors="coerce",
    utc=True
)

print("\nTOTAL OBSERVATIONS:", len(df))
print("TOTAL SPECIES:", df["scientific_name"].nunique())


# =====================================================
# 1. FEATURE AVAILABILITY
# =====================================================

print("\n\n1. FEATURE AVAILABILITY")
print("-" * 65)

features = [
    "latitude",
    "longitude",
    "observation_date",
    "depth_m",
    "sea_surface_temperature",
    "chlorophyll_a"
]

availability = []

for feature in features:

    valid = df[feature].notna().sum()

    availability.append({
        "feature": feature,
        "valid": valid,
        "missing": len(df) - valid,
        "availability_percent": round(
            valid / len(df) * 100, 2
        )
    })

availability_df = pd.DataFrame(availability)

print(availability_df.to_string(index=False))


# =====================================================
# 2. SPECIES DISTRIBUTION
# =====================================================

print("\n\n2. SPECIES DISTRIBUTION")
print("-" * 65)

species_counts = (
    df["scientific_name"]
    .value_counts()
    .rename_axis("scientific_name")
    .reset_index(name="observations")
)

species_counts["percentage"] = (
    species_counts["observations"] / len(df) * 100
).round(3)

print("\nSpecies count summary:")

print(species_counts["observations"].describe())

print("\nLowest 15 species counts:")

print(
    species_counts.tail(15).to_string(index=False)
)

print("\nHighest 15 species counts:")

print(
    species_counts.head(15).to_string(index=False)
)


# =====================================================
# 3. SPECIES FEATURE COVERAGE
# =====================================================

print("\n\n3. SPECIES FEATURE COVERAGE")
print("-" * 65)

coverage = (
    df.groupby("scientific_name")
    .agg(
        observations=("observation_id", "count"),
        valid_dates=("observation_date", "count"),
        valid_depth=("depth_m", "count"),
        valid_sst=("sea_surface_temperature", "count"),
        valid_chlorophyll=("chlorophyll_a", "count"),
        unique_latitudes=("latitude", "nunique"),
        unique_longitudes=("longitude", "nunique")
    )
    .reset_index()
)

coverage.to_csv(
    OUTPUT_DIR / "species_feature_coverage.csv",
    index=False
)

print(coverage.to_string(index=False))


# =====================================================
# 4. GEOGRAPHIC DUPLICATES
# =====================================================

print("\n\n4. GEOGRAPHIC DUPLICATE ANALYSIS")
print("-" * 65)

df["coordinate_key"] = (
    df["latitude"].round(3).astype(str)
    + "_"
    + df["longitude"].round(3).astype(str)
)

print(
    "Unique geographic cells at 0.001 degree precision:",
    df["coordinate_key"].nunique()
)

print(
    "Observations sharing geographic cells:",
    len(df) - df["coordinate_key"].nunique()
)

duplicate_locations = (
    df.groupby("coordinate_key")
    .agg(
        observations=("observation_id", "count"),
        species=("scientific_name", "nunique"),
        latitude=("latitude", "first"),
        longitude=("longitude", "first")
    )
    .query("observations > 1")
    .sort_values("observations", ascending=False)
)

print("\nTop repeated geographic locations:")

print(duplicate_locations.head(20).to_string())


# =====================================================
# 5. TEMPORAL COVERAGE
# =====================================================

print("\n\n5. TEMPORAL COVERAGE")
print("-" * 65)

print(
    "Earliest date:",
    df["observation_date"].min()
)

print(
    "Latest date:",
    df["observation_date"].max()
)

df["observation_year"] = (
    df["observation_date"].dt.year
)

print("\nObservations by year:")

print(
    df["observation_year"]
    .value_counts()
    .sort_index()
    .to_string()
)


# =====================================================
# 6. GEOGRAPHIC COVERAGE
# =====================================================

print("\n\n6. GEOGRAPHIC COVERAGE")
print("-" * 65)

print(
    "Latitude range:",
    df["latitude"].min(),
    "to",
    df["latitude"].max()
)

print(
    "Longitude range:",
    df["longitude"].min(),
    "to",
    df["longitude"].max()
)


# =====================================================
# 7. ENVIRONMENTAL FEATURE COUNTS
# =====================================================

print("\n\n7. ENVIRONMENTAL FEATURE AVAILABILITY")
print("-" * 65)

both = (
    df["sea_surface_temperature"].notna()
    & df["chlorophyll_a"].notna()
).sum()

sst_only = (
    df["sea_surface_temperature"].notna()
    & df["chlorophyll_a"].isna()
).sum()

chl_only = (
    df["sea_surface_temperature"].isna()
    & df["chlorophyll_a"].notna()
).sum()

neither = (
    df["sea_surface_temperature"].isna()
    & df["chlorophyll_a"].isna()
).sum()

print("Both SST and chlorophyll:", both)
print("Only SST:", sst_only)
print("Only chlorophyll:", chl_only)
print("Neither:", neither)


# =====================================================
# 8. SAVE REPORTS
# =====================================================

species_counts.to_csv(
    OUTPUT_DIR / "species_distribution.csv",
    index=False
)

availability_df.to_csv(
    OUTPUT_DIR / "feature_availability.csv",
    index=False
)

duplicate_locations.to_csv(
    OUTPUT_DIR / "repeated_geographic_locations.csv"
)

print("\n\n" + "=" * 65)
print("DIAGNOSTICS COMPLETED")
print("=" * 65)

print("\nGenerated reports:")

print(OUTPUT_DIR)