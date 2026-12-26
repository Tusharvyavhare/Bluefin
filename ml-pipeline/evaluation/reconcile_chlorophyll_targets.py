import pandas as pd

FILE = "ml-pipeline/data/bluefin_environmental_enrichment_targets.csv"

print("=" * 70)
print("BLUEFIN CHLOROPHYLL TARGET RECONCILIATION")
print("=" * 70)

df = pd.read_csv(FILE)

# Convert coordinates and dates
df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

df["observation_date"] = pd.to_datetime(
    df["observation_date"],
    errors="coerce",
    utc=True
)

# Keep only eligible records
valid = df[
    df["latitude"].notna()
    & df["longitude"].notna()
    & df["observation_date"].notna()
].copy()

print("\n1. BASIC COUNTS")
print("-" * 50)
print("Original records:", len(df))
print("Eligible records:", len(valid))
print("Missing coordinates:", df["latitude"].isna().sum()
      + df["longitude"].isna().sum())
print("Missing dates:", df["observation_date"].isna().sum())

# Exact timestamp
print("\n2. UNIQUE TARGETS BY PRECISION")
print("-" * 50)

for precision in [6, 5, 4, 3, 2]:
    temp = valid.copy()

    temp["lat_key"] = temp["latitude"].round(precision)
    temp["lon_key"] = temp["longitude"].round(precision)

    unique_count = temp.drop_duplicates(
        subset=["lat_key", "lon_key", "observation_date"]
    ).shape[0]

    print(
        f"Coordinate precision {precision}: "
        f"{unique_count:,} unique targets"
    )

# Calendar-day comparison
print("\n3. CALENDAR-DAY TARGET COUNTS")
print("-" * 50)

valid["observation_day"] = valid["observation_date"].dt.strftime("%Y-%m-%d")

for precision in [6, 5, 4, 3, 2]:
    temp = valid.copy()

    temp["lat_key"] = temp["latitude"].round(precision)
    temp["lon_key"] = temp["longitude"].round(precision)

    unique_count = temp.drop_duplicates(
        subset=["lat_key", "lon_key", "observation_day"]
    ).shape[0]

    print(
        f"Precision {precision}, calendar day: "
        f"{unique_count:,} unique targets"
    )

# Observation ID check
print("\n4. OBSERVATION ID VALIDATION")
print("-" * 50)

print("Unique observation IDs:", valid["observation_id"].nunique())
print("Duplicate observation IDs:", valid["observation_id"].duplicated().sum())

# Exact duplicate target analysis
print("\n5. EXACT DUPLICATE TARGET ANALYSIS")
print("-" * 50)

exact_targets = valid.drop_duplicates(
    subset=["latitude", "longitude", "observation_date"]
)

print("Exact unique targets:", len(exact_targets))
print("Exact duplicate records:", len(valid) - len(exact_targets))

# Save diagnostic output
summary = pd.DataFrame({
    "metric": [
        "original_records",
        "eligible_records",
        "exact_unique_targets",
        "exact_duplicate_records",
        "unique_observation_ids"
    ],
    "value": [
        len(df),
        len(valid),
        len(exact_targets),
        len(valid) - len(exact_targets),
        valid["observation_id"].nunique()
    ]
})

output = "ml-pipeline/evaluation/chlorophyll_target_reconciliation.csv"
summary.to_csv(output, index=False)

print("\nSaved:", output)

print("\n" + "=" * 70)
print("RECONCILIATION COMPLETED")
print("=" * 70)