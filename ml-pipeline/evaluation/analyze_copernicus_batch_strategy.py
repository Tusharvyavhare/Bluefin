import pandas as pd
import numpy as np
from pathlib import Path

print("\n" + "=" * 70)
print("BLUEFIN COPERNICUS OPTIMAL BATCH STRATEGY ANALYSIS")
print("=" * 70)

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "ml-pipeline"
    / "data"
    / "bluefin_environmental_enrichment_targets.csv"
)

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

print("\n[1] Loading environmental targets...")

df = pd.read_csv(INPUT_FILE)

df["observation_date"] = pd.to_datetime(
    df["observation_date"],
    errors="coerce"
)

df = df.dropna(
    subset=["latitude", "longitude", "observation_date"]
).copy()

print("Valid observations:", len(df))

# --------------------------------------------------
# 2. CREATE SPATIAL TILES
# --------------------------------------------------

print("\n[2] Creating 5-degree spatial tiles...")

df["tile_lat"] = (
    np.floor(df["latitude"] / 5) * 5
).astype(int)

df["tile_lon"] = (
    np.floor(df["longitude"] / 5) * 5
).astype(int)

df["year"] = df["observation_date"].dt.year

df["month"] = df["observation_date"].dt.month

df["year_month"] = (
    df["observation_date"].dt.to_period("M").astype(str)
)

# --------------------------------------------------
# 3. MONTHLY GROUP ANALYSIS
# --------------------------------------------------

print("\n[3] MONTHLY BATCH ANALYSIS")

monthly = df.groupby(
    ["tile_lat", "tile_lon", "year", "month"]
).size()

print("Total monthly batches:", len(monthly))

print("Average observations per batch:", round(monthly.mean(), 2))

print("Largest batch:", int(monthly.max()))

print("Smallest batch:", int(monthly.min()))

# --------------------------------------------------
# 4. ANNUAL GROUP ANALYSIS
# --------------------------------------------------

print("\n[4] ANNUAL BATCH ANALYSIS")

annual = df.groupby(
    ["tile_lat", "tile_lon", "year"]
).size()

print("Total annual batches:", len(annual))

print("Average observations per batch:", round(annual.mean(), 2))

print("Largest batch:", int(annual.max()))

print("Smallest batch:", int(annual.min()))

# --------------------------------------------------
# 5. MONTHS PER REGION/YEAR
# --------------------------------------------------

print("\n[5] TEMPORAL DISTRIBUTION")

region_year = df.groupby(
    ["tile_lat", "tile_lon", "year"]
).agg(
    observations=("observation_date", "size"),
    active_months=("month", "nunique")
).reset_index()

print("\nActive months per region/year:")

print(
    region_year["active_months"].value_counts().sort_index()
)

print("\nAverage active months per region/year:",
      round(region_year["active_months"].mean(), 2))

# --------------------------------------------------
# 6. UNIQUE TARGETS
# --------------------------------------------------

print("\n[6] UNIQUE OBSERVATION ANALYSIS")

unique_targets = df.drop_duplicates(
    subset=[
        "latitude",
        "longitude",
        "observation_date"
    ]
)

print("Original valid records:", len(df))

print("Unique date-location targets:", len(unique_targets))

print("Duplicate records:", len(df) - len(unique_targets))

# --------------------------------------------------
# 7. DOWNLOAD STRATEGY COMPARISON
# --------------------------------------------------

print("\n[7] STRATEGY COMPARISON")

print("5-degree monthly requests:", len(monthly))

print("5-degree annual requests:", len(annual))

reduction = (
    1 - len(annual) / len(monthly)
) * 100 if len(monthly) else 0

print(
    "Potential request reduction with annual grouping:",
    round(reduction, 2),
    "%"
)

# --------------------------------------------------
# 8. LARGEST REGIONS
# --------------------------------------------------

print("\n[8] TOP 15 BUSIEST REGIONS")

top_regions = (
    df.groupby(["tile_lat", "tile_lon"])
    .agg(
        observations=("observation_date", "size"),
        years=("year", "nunique"),
        months=("year_month", "nunique")
    )
    .sort_values("observations", ascending=False)
    .head(15)
)

print(top_regions.to_string())

# --------------------------------------------------
# 9. SAVE REPORT
# --------------------------------------------------

OUTPUT_FILE = (
    BASE_DIR
    / "ml-pipeline"
    / "evaluation"
    / "copernicus_batch_strategy_analysis.csv"
)

region_year.to_csv(OUTPUT_FILE, index=False)

print("\nAnalysis saved:")
print(OUTPUT_FILE)

print("\n" + "=" * 70)
print("BATCH STRATEGY ANALYSIS COMPLETED")
print("=" * 70)