from pathlib import Path

import pandas as pd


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
    "coordinate_temporal_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


print("=" * 75)
print("BLUEFIN COORDINATE TEMPORAL CONSISTENCY AUDIT")
print("=" * 75)


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

dataset = pd.read_csv(DATASET_PATH)
predictions = pd.read_csv(PREDICTION_PATH)

df = dataset.merge(
    predictions[
        [
            "observation_id",
            "fold",
            "actual_species",
            "predicted_species",
            "correct"
        ]
    ],
    on="observation_id",
    how="inner",
    validate="one_to_one"
)

df["observation_date"] = pd.to_datetime(
    df["observation_date"],
    errors="coerce"
)

df["latitude"] = pd.to_numeric(
    df["latitude"], errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"], errors="coerce"
)

df = df.dropna(
    subset=["latitude", "longitude"]
).copy()

print("\nTotal observations:", len(df))


# --------------------------------------------------
# 2. GROUP COORDINATES
# --------------------------------------------------

groups = (
    df.groupby(["latitude", "longitude"])
    .agg(
        total_records=("observation_id", "count"),
        unique_species=("actual_species", "nunique"),
        unique_dates=("observation_date", "nunique"),
        unique_years=("observation_date",
                      lambda x: x.dt.year.nunique()),
        unique_folds=("fold", "nunique"),
        first_date=("observation_date", "min"),
        last_date=("observation_date", "max"),
        correct_predictions=("correct",
                             lambda x: x.astype(bool).sum()),
        incorrect_predictions=("correct",
                               lambda x: (~x.astype(bool)).sum()),
        species=("actual_species",
                 lambda x: " | ".join(sorted(set(x)))),
    )
    .reset_index()
)

groups["accuracy"] = (
    groups["correct_predictions"] /
    groups["total_records"] * 100
)


# --------------------------------------------------
# 3. FILTER SHARED SPECIES LOCATIONS
# --------------------------------------------------

shared = groups[
    groups["unique_species"] > 1
].copy()

print("\nShared-species locations:", len(shared))

print(
    "Locations with multiple observation dates:",
    (shared["unique_dates"] > 1).sum()
)

print(
    "Locations with multiple observation years:",
    (shared["unique_years"] > 1).sum()
)

print(
    "Locations with only one observation date:",
    (shared["unique_dates"] == 1).sum()
)


# --------------------------------------------------
# 4. SAME-DATE MULTI-SPECIES ANALYSIS
# --------------------------------------------------

same_date = (
    df.groupby(
        ["latitude", "longitude", "observation_date"]
    )
    .agg(
        records=("observation_id", "count"),
        species_count=("actual_species", "nunique"),
        species=("actual_species",
                 lambda x: " | ".join(sorted(set(x)))),
        correct_predictions=("correct",
                             lambda x: x.astype(bool).sum()),
        incorrect_predictions=("correct",
                               lambda x: (~x.astype(bool)).sum())
    )
    .reset_index()
)

same_date_shared = same_date[
    same_date["species_count"] > 1
].copy()

print(
    "\nSame-coordinate, same-date multi-species groups:",
    len(same_date_shared)
)


# --------------------------------------------------
# 5. ACCURACY COMPARISON
# --------------------------------------------------

shared_records = df.merge(
    shared[["latitude", "longitude"]],
    on=["latitude", "longitude"],
    how="inner"
)

non_shared_records = df.merge(
    shared[["latitude", "longitude"]],
    on=["latitude", "longitude"],
    how="left",
    indicator=True
)

non_shared_records = non_shared_records[
    non_shared_records["_merge"] == "left_only"
]

print("\n========== ACCURACY COMPARISON ==========")

for name, data in [
    ("Shared coordinate records", shared_records),
    ("Non-shared coordinate records", non_shared_records)
]:
    accuracy = data["correct"].astype(bool).mean() * 100

    print(
        f"{name}: "
        f"Records={len(data)}, "
        f"Accuracy={accuracy:.2f}%"
    )


# --------------------------------------------------
# 6. SAVE RESULTS
# --------------------------------------------------

shared.to_csv(
    OUTPUT_DIR / "shared_coordinate_temporal_summary.csv",
    index=False
)

same_date_shared.to_csv(
    OUTPUT_DIR / "same_date_multi_species_groups.csv",
    index=False
)

shared_records.to_csv(
    OUTPUT_DIR / "shared_coordinate_observations.csv",
    index=False
)


# --------------------------------------------------
# 7. DISPLAY RESULTS
# --------------------------------------------------

print("\n========== TOP SHARED COORDINATES ==========")

print(
    shared.sort_values(
        ["unique_species", "total_records"],
        ascending=False
    ).head(20).to_string(index=False)
)

print("\n========== SAME-DATE MULTI-SPECIES GROUPS ==========")

print(
    same_date_shared.head(20).to_string(index=False)
)


print("\n" + "=" * 75)
print("TEMPORAL CONSISTENCY AUDIT COMPLETED")
print("=" * 75)

print("\nOutput directory:")
print(OUTPUT_DIR)