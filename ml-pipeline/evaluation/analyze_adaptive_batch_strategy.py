import pandas as pd
import numpy as np
from pathlib import Path

print("\n" + "=" * 70)
print("BLUEFIN ADAPTIVE COPERNICUS BATCH ANALYSIS")
print("=" * 70)

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "ml-pipeline"
    / "data"
    / "bluefin_environmental_enrichment_targets.csv"
)

df = pd.read_csv(INPUT_FILE)

df["observation_date"] = pd.to_datetime(
    df["observation_date"],
    errors="coerce"
)

df = df.dropna(
    subset=["latitude", "longitude", "observation_date"]
).copy()

# --------------------------------------------------
# 1. UNIQUE TARGETS
# --------------------------------------------------

print("\n[1] DUPLICATE ANALYSIS")

unique = df.drop_duplicates(
    subset=["latitude", "longitude", "observation_date"]
).copy()

print("Original records:", len(df))
print("Unique targets:", len(unique))
print("Duplicate records:", len(df) - len(unique))

# --------------------------------------------------
# 2. SPATIAL AND TEMPORAL GROUPING
# --------------------------------------------------

unique["tile_lat"] = (
    np.floor(unique["latitude"] / 5) * 5
).astype(int)

unique["tile_lon"] = (
    np.floor(unique["longitude"] / 5) * 5
).astype(int)

unique["month_period"] = (
    unique["observation_date"]
    .dt.tz_localize(None)
    .dt.to_period("M")
)

unique["year"] = unique["month_period"].dt.year

monthly = unique.groupby(
    ["tile_lat", "tile_lon", "year", "month_period"]
).size().reset_index(name="observations")

# --------------------------------------------------
# 3. CONSECUTIVE MONTH GROUPING
# --------------------------------------------------

print("\n[2] ADAPTIVE BATCH ANALYSIS")

groups = []

for (lat, lon, year), group in monthly.groupby(
    ["tile_lat", "tile_lon", "year"]
):

    group = group.sort_values("month_period")

    current = []

    for _, row in group.iterrows():

        month = row["month_period"]

        if not current:
            current = [row]
            continue

        previous = current[-1]["month_period"]

        month_gap = (
            month.year * 12 + month.month
            - previous.year * 12 - previous.month
        )

        if month_gap == 1:
            current.append(row)

        else:
            groups.append(current)
            current = [row]

    if current:
        groups.append(current)

# --------------------------------------------------
# 4. REPORT
# --------------------------------------------------

adaptive_rows = []

for batch in groups:

    first = batch[0]["month_period"]
    last = batch[-1]["month_period"]

    active_months = len(batch)

    span_months = (
        (last.year - first.year) * 12
        + last.month - first.month + 1
    )

    observations = sum(
        int(row["observations"])
        for row in batch
    )

    adaptive_rows.append({
        "start_month": str(first),
        "end_month": str(last),
        "active_months": active_months,
        "span_months": span_months,
        "observations": observations
    })

adaptive = pd.DataFrame(adaptive_rows)

print("\nMonthly requests:", len(monthly))

print("Annual requests:", monthly.groupby(
    ["tile_lat", "tile_lon", "year"]
).ngroups)

print("Adaptive consecutive-month requests:", len(adaptive))

print(
    "Potential reduction vs monthly:",
    round(
        (1 - len(adaptive) / len(monthly)) * 100,
        2
    ),
    "%"
)

print("\nAverage active months per adaptive batch:",
      round(adaptive["active_months"].mean(), 2))

print("Average date span per adaptive batch:",
      round(adaptive["span_months"].mean(), 2))

print("\nLargest adaptive batches:")
print(
    adaptive.sort_values(
        "observations",
        ascending=False
    ).head(15).to_string(index=False)
)

# --------------------------------------------------
# 5. SAVE
# --------------------------------------------------

OUTPUT_FILE = (
    BASE_DIR
    / "ml-pipeline"
    / "evaluation"
    / "copernicus_adaptive_batch_analysis.csv"
)

adaptive.to_csv(OUTPUT_FILE, index=False)

print("\nSaved:", OUTPUT_FILE)

print("\n" + "=" * 70)
print("ADAPTIVE ANALYSIS COMPLETED")
print("=" * 70)