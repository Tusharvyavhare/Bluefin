from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

# ============================================================
# BLUEFIN NEAR-COORDINATE SPATIAL LEAKAGE AUDIT
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATASET_FILE = (
    ROOT / "ml-pipeline" / "data" / "bluefin_ml_dataset.csv"
)

PREDICTION_FILE = (
    ROOT / "ml-pipeline" / "data" / "model_evaluation"
    / "bluefin_randomforest_res4_predictions.csv"
)

OUTPUT_DIR = ROOT / "ml-pipeline" / "data" / "model_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EARTH_RADIUS_KM = 6371.0088

DISTANCE_THRESHOLDS = [1, 5, 10, 25]

print("=" * 75)
print("BLUEFIN NEAR-COORDINATE SPATIAL LEAKAGE AUDIT")
print("=" * 75)


# ============================================================
# 1. LOAD DATA
# ============================================================

print("\n[1] LOADING DATA")

if not DATASET_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {DATASET_FILE}")

if not PREDICTION_FILE.exists():
    raise FileNotFoundError(
        f"Prediction file not found: {PREDICTION_FILE}"
    )

dataset = pd.read_csv(DATASET_FILE)
predictions = pd.read_csv(PREDICTION_FILE)

print("Dataset records:", len(dataset))
print("Prediction records:", len(predictions))


# ============================================================
# 2. VALIDATE REQUIRED COLUMNS
# ============================================================

required_dataset = {
    "observation_id",
    "scientific_name",
    "latitude",
    "longitude",
    "observation_date"
}

required_predictions = {
    "observation_id",
    "fold",
    "actual_species",
    "predicted_species"
}

missing_dataset = required_dataset - set(dataset.columns)
missing_predictions = required_predictions - set(predictions.columns)

if missing_dataset:
    raise ValueError(
        f"Missing dataset columns: {sorted(missing_dataset)}"
    )

if missing_predictions:
    raise ValueError(
        f"Missing prediction columns: {sorted(missing_predictions)}"
    )


# ============================================================
# 3. MERGE DATASET AND PREDICTIONS
# ============================================================

print("\n[2] MERGING DATASET AND PREDICTIONS")

dataset["observation_id"] = dataset["observation_id"].astype(str)
predictions["observation_id"] = (
    predictions["observation_id"].astype(str)
)

data = dataset.merge(
    predictions[
        [
            "observation_id",
            "fold",
            "actual_species",
            "predicted_species"
        ]
    ],
    on="observation_id",
    how="inner",
    validate="one_to_one"
)

data["latitude"] = pd.to_numeric(
    data["latitude"], errors="coerce"
)

data["longitude"] = pd.to_numeric(
    data["longitude"], errors="coerce"
)

data["fold"] = pd.to_numeric(
    data["fold"], errors="coerce"
)

data["observation_date"] = pd.to_datetime(
    data["observation_date"],
    errors="coerce"
)

data = data.dropna(
    subset=[
        "scientific_name",
        "latitude",
        "longitude",
        "fold"
    ]
).copy()

data = data[
    data["latitude"].between(-90, 90)
    & data["longitude"].between(-180, 180)
].copy()

print("Merged records:", len(data))
print("Unique species:", data["scientific_name"].nunique())
print("Unique folds:", data["fold"].nunique())


# ============================================================
# 4. GENERATE NEARBY OBSERVATION PAIRS
# ============================================================

print("\n[3] SEARCHING FOR NEARBY OBSERVATION PAIRS")

max_distance_km = max(DISTANCE_THRESHOLDS)

all_pairs = []

species_groups = data.groupby("scientific_name")

for species, group in species_groups:

    group = group.reset_index(drop=True)

    if len(group) < 2:
        continue

    coordinates = np.radians(
        group[["latitude", "longitude"]].to_numpy()
    )

    tree = BallTree(
        coordinates,
        metric="haversine"
    )

    radius = max_distance_km / EARTH_RADIUS_KM

    neighborhoods = tree.query_radius(
        coordinates,
        r=radius
    )

    # Generate each pair only once.
    pair_indices = []

    for i, neighbors in enumerate(neighborhoods):
        for j in neighbors:
            if j > i:
                pair_indices.append((i, j))

    if not pair_indices:
        continue

    pair_indices = np.array(pair_indices, dtype=int)

    i_indices = pair_indices[:, 0]
    j_indices = pair_indices[:, 1]

    # Calculate accurate Haversine distance.
    lat1 = coordinates[i_indices, 0]
    lon1 = coordinates[i_indices, 1]

    lat2 = coordinates[j_indices, 0]
    lon2 = coordinates[j_indices, 1]

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    distance_km = (
        2
        * EARTH_RADIUS_KM
        * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    )

    first = group.iloc[i_indices].reset_index(drop=True)
    second = group.iloc[j_indices].reset_index(drop=True)

    pair_df = pd.DataFrame({
        "scientific_name": species,

        "observation_id_1": first["observation_id"],
        "observation_id_2": second["observation_id"],

        "latitude_1": first["latitude"],
        "longitude_1": first["longitude"],

        "latitude_2": second["latitude"],
        "longitude_2": second["longitude"],

        "date_1": first["observation_date"],
        "date_2": second["observation_date"],

        "fold_1": first["fold"],
        "fold_2": second["fold"],

        "actual_species_1": first["actual_species"],
        "actual_species_2": second["actual_species"],

        "predicted_species_1": first["predicted_species"],
        "predicted_species_2": second["predicted_species"],

        "distance_km": distance_km
    })

    pair_df["cross_fold"] = (
        pair_df["fold_1"] != pair_df["fold_2"]
    )

    pair_df["same_date"] = (
        pair_df["date_1"].notna()
        & pair_df["date_2"].notna()
        & (
            pair_df["date_1"].dt.date
            == pair_df["date_2"].dt.date
        )
    )

    all_pairs.append(pair_df)

    print(
        f"Processed {species}: "
        f"{len(group)} observations, "
        f"{len(pair_df)} nearby pairs"
    )


# ============================================================
# 5. COMBINE PAIRS
# ============================================================

print("\n[4] COMBINING RESULTS")

if all_pairs:
    pairs = pd.concat(
        all_pairs,
        ignore_index=True
    )
else:
    pairs = pd.DataFrame()

print("Total pairs within 25 km:", len(pairs))


# ============================================================
# 6. DISTANCE-WISE LEAKAGE SUMMARY
# ============================================================

print("\n[5] DISTANCE-WISE ANALYSIS")

summary_rows = []

for threshold in DISTANCE_THRESHOLDS:

    if pairs.empty:
        selected = pairs
    else:
        selected = pairs[
            pairs["distance_km"] <= threshold
        ]

    total_pairs = len(selected)

    cross_fold_pairs = (
        int(selected["cross_fold"].sum())
        if total_pairs else 0
    )

    same_fold_pairs = total_pairs - cross_fold_pairs

    cross_fold_percentage = (
        cross_fold_pairs / total_pairs * 100
        if total_pairs else 0
    )

    unique_observations = (
        pd.unique(
            selected[
                ["observation_id_1", "observation_id_2"]
            ].values.ravel()
        ).size
        if total_pairs else 0
    )

    summary_rows.append({
        "distance_threshold_km": threshold,
        "total_nearby_pairs": total_pairs,
        "same_fold_pairs": same_fold_pairs,
        "cross_fold_pairs": cross_fold_pairs,
        "cross_fold_percentage": round(
            cross_fold_percentage, 2
        ),
        "unique_observations_involved": unique_observations
    })

    print(f"\nDistance threshold: {threshold} km")
    print("Total nearby pairs:", total_pairs)
    print("Same-fold pairs:", same_fold_pairs)
    print("Cross-fold pairs:", cross_fold_pairs)
    print(
        "Cross-fold percentage:",
        f"{cross_fold_percentage:.2f}%"
    )
    print(
        "Unique observations involved:",
        unique_observations
    )


summary = pd.DataFrame(summary_rows)


# ============================================================
# 7. SPECIES-WISE CROSS-FOLD ANALYSIS
# ============================================================

print("\n[6] SPECIES-WISE CROSS-FOLD ANALYSIS")

species_summary = []

if not pairs.empty:

    for threshold in DISTANCE_THRESHOLDS:

        selected = pairs[
            pairs["distance_km"] <= threshold
        ]

        if selected.empty:
            continue

        grouped = selected.groupby("scientific_name")

        for species, group in grouped:

            species_summary.append({
                "distance_threshold_km": threshold,
                "scientific_name": species,
                "nearby_pairs": len(group),
                "cross_fold_pairs": int(
                    group["cross_fold"].sum()
                ),
                "cross_fold_percentage": round(
                    group["cross_fold"].mean() * 100,
                    2
                )
            })

species_summary_df = pd.DataFrame(species_summary)


# ============================================================
# 8. SAVE CROSS-FOLD NEARBY PAIRS
# ============================================================

print("\n[7] SAVING CROSS-FOLD NEARBY PAIRS")

if not pairs.empty:

    cross_fold_pairs = pairs[
        pairs["cross_fold"]
    ].copy()

    cross_fold_pairs = cross_fold_pairs.sort_values(
        "distance_km"
    )

else:
    cross_fold_pairs = pd.DataFrame()

pair_output = (
    OUTPUT_DIR / "bluefin_near_coordinate_cross_fold_pairs.csv"
)

cross_fold_pairs.to_csv(
    pair_output,
    index=False
)


# ============================================================
# 9. SAVE SUMMARIES
# ============================================================

summary_output = (
    OUTPUT_DIR / "bluefin_near_coordinate_leakage_summary.csv"
)

species_output = (
    OUTPUT_DIR / "bluefin_near_coordinate_species_summary.csv"
)

summary.to_csv(
    summary_output,
    index=False
)

species_summary_df.to_csv(
    species_output,
    index=False
)


# ============================================================
# 10. FINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("FINAL AUDIT RESULTS")
print("=" * 75)

print("\nDISTANCE-WISE SUMMARY")
print(summary.to_string(index=False))

print("\nTotal cross-fold nearby pairs:", len(cross_fold_pairs))

if not cross_fold_pairs.empty:

    print("\nCLOSEST CROSS-FOLD PAIRS")

    print(
        cross_fold_pairs[
            [
                "scientific_name",
                "distance_km",
                "fold_1",
                "fold_2",
                "observation_id_1",
                "observation_id_2"
            ]
        ].head(20).to_string(index=False)
    )

print("\nOUTPUT FILES")
print(summary_output)
print(species_output)
print(pair_output)

print("\nAUDIT COMPLETED")
print("=" * 75)