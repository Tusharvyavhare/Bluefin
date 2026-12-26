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
    "coordinate_collision_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


print("=" * 75)
print("BLUEFIN EXACT COORDINATE COLLISION AUDIT")
print("=" * 75)


# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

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

print("\nMerged records:", len(df))


# ------------------------------------------------------------
# 2. PREPARE COORDINATES
# ------------------------------------------------------------

df["latitude"] = pd.to_numeric(
    df["latitude"], errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"], errors="coerce"
)

df = df.dropna(
    subset=["latitude", "longitude"]
).copy()


# ------------------------------------------------------------
# 3. GROUP EXACT COORDINATES
# ------------------------------------------------------------

coordinate_groups = (
    df.groupby(
        ["latitude", "longitude"]
    )
    .agg(
        total_records=("observation_id", "count"),
        unique_species=("actual_species", "nunique"),
        unique_folds=("fold", "nunique"),
        species=("actual_species",
                 lambda x: " | ".join(sorted(set(x)))),
        folds=("fold",
               lambda x: " | ".join(
                   sorted(set(map(str, x)))
               )),
        incorrect_predictions=("correct",
                               lambda x: (~x.astype(bool)).sum())
    )
    .reset_index()
)


# ------------------------------------------------------------
# 4. IDENTIFY COLLISIONS
# ------------------------------------------------------------

shared_coordinates = coordinate_groups[
    coordinate_groups["unique_species"] > 1
].copy()

same_species_repeated = coordinate_groups[
    coordinate_groups["total_records"] > 1
].copy()

cross_fold_coordinates = coordinate_groups[
    coordinate_groups["unique_folds"] > 1
].copy()

print("\nTotal unique coordinate locations:",
      len(coordinate_groups))

print("\nLocations shared by multiple species:",
      len(shared_coordinates))

print("\nLocations containing repeated records:",
      len(same_species_repeated))

print("\nLocations appearing in multiple folds:",
      len(cross_fold_coordinates))


# ------------------------------------------------------------
# 5. MULTI-SPECIES AND CROSS-FOLD COLLISIONS
# ------------------------------------------------------------

critical_coordinates = shared_coordinates[
    shared_coordinates["unique_folds"] > 1
].copy()

print(
    "\nMulti-species coordinates appearing across folds:",
    len(critical_coordinates)
)


# ------------------------------------------------------------
# 6. SAVE OUTPUTS
# ------------------------------------------------------------

coordinate_groups.to_csv(
    OUTPUT_DIR / "all_coordinate_groups.csv",
    index=False
)

shared_coordinates.to_csv(
    OUTPUT_DIR / "shared_species_coordinates.csv",
    index=False
)

same_species_repeated.to_csv(
    OUTPUT_DIR / "repeated_coordinate_locations.csv",
    index=False
)

cross_fold_coordinates.to_csv(
    OUTPUT_DIR / "cross_fold_coordinates.csv",
    index=False
)

critical_coordinates.to_csv(
    OUTPUT_DIR / "critical_cross_fold_collisions.csv",
    index=False
)


# ------------------------------------------------------------
# 7. DISPLAY TOP COLLISIONS
# ------------------------------------------------------------

print("\n========== TOP MULTI-SPECIES COORDINATES ==========")

print(
    shared_coordinates
    .sort_values(
        ["unique_species", "total_records"],
        ascending=False
    )
    .head(20)
    .to_string(index=False)
)


print("\n========== CROSS-FOLD COORDINATE COLLISIONS ==========")

print(
    cross_fold_coordinates
    .sort_values("unique_folds", ascending=False)
    .head(20)
    .to_string(index=False)
)


print("\n" + "=" * 75)
print("AUDIT COMPLETED")
print("=" * 75)

print("\nOutput directory:")
print(OUTPUT_DIR)