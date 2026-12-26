import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "ml-pipeline"
    / "data"
    / "bluefin_environmental_enrichment_targets.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "ml-pipeline"
    / "data"
    / "environmental_enrichment"
    / "copernicus_regional_batch_plan.csv"
)

print("\n" + "=" * 65)
print("BLUEFIN COPERNICUS REGIONAL BATCH PLANNER")
print("=" * 65)

# Load observations
df = pd.read_csv(INPUT_FILE)

df["observation_date"] = pd.to_datetime(
    df["observation_date"],
    errors="coerce",
    utc=True
).dt.tz_convert(None)

df["latitude"] = pd.to_numeric(
    df["latitude"],
    errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"],
    errors="coerce"
)

df = df.dropna(
    subset=["observation_date", "latitude", "longitude"]
).copy()

# Temporal filtering
df = df[
    (df["observation_date"] >= "1997-09-06") &
    (df["observation_date"] <= "2026-12-15")
].copy()

# Normalize longitude
df["longitude"] = (
    (df["longitude"] + 180) % 360
) - 180

print("\nEligible observations:", len(df))

# Remove duplicate date-coordinate combinations
df["date_key"] = df["observation_date"].dt.strftime("%Y-%m-%d")

df["location_key"] = (
    df["latitude"].round(6).astype(str)
    + "_"
    + df["longitude"].round(6).astype(str)
)

unique_df = df.drop_duplicates(
    subset=["date_key", "location_key"]
).copy()

print("Unique date-location combinations:", len(unique_df))

# Test multiple spatial tile sizes
for tile_size in [1, 2, 3, 5]:

    unique_df["lat_tile"] = np.floor(
        unique_df["latitude"] / tile_size
    ).astype(int)

    unique_df["lon_tile"] = np.floor(
        unique_df["longitude"] / tile_size
    ).astype(int)

    unique_df["month"] = (
        unique_df["observation_date"]
        .dt.to_period("M")
        .astype(str)
    )

    groups = (
        unique_df.groupby(
            ["lat_tile", "lon_tile", "month"]
        )
        .agg(
            unique_points=("location_key", "count"),
            first_date=("observation_date", "min"),
            last_date=("observation_date", "max"),
            min_lat=("latitude", "min"),
            max_lat=("latitude", "max"),
            min_lon=("longitude", "min"),
            max_lon=("longitude", "max")
        )
        .reset_index()
    )

    print("\n" + "=" * 55)
    print(f"SPATIAL TILE SIZE: {tile_size} DEGREE")
    print("=" * 55)

    print("Total regional batches:", len(groups))
    print("Maximum points in one batch:", groups["unique_points"].max())
    print("Average points per batch:", round(groups["unique_points"].mean(), 2))
    print("Median points per batch:", round(groups["unique_points"].median(), 2))

    print("\nLargest batches:")

    print(
        groups.nlargest(5, "unique_points")[
            [
                "month",
                "unique_points",
                "min_lat",
                "max_lat",
                "min_lon",
                "max_lon"
            ]
        ].to_string(index=False)
    )

    if tile_size == 1:
        groups["tile_size"] = tile_size
        groups.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 65)
print("BATCH PLANNING COMPLETED")
print("=" * 65)

print("\nOutput file:")
print(OUTPUT_FILE)