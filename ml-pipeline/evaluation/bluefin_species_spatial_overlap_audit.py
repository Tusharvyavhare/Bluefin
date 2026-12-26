from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    ROOT / "ml-pipeline" / "data" /
    "bluefin_ml_dataset.csv"
)

OUTPUT_DIR = (
    ROOT / "ml-pipeline" / "data" /
    "model_evaluation" / "spatial_overlap"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


GROUPS = {
    "NORTHEAST_PACIFIC": [
        "Sebastes atrovirens",
        "Sebastes miniatus",
        "Sebastes auriculatus",
        "Cebidichthys violaceus"
    ],

    "NORTHEAST_ATLANTIC": [
        "Gadus morhua",
        "Merlangius merlangus",
        "Clupea harengus",
        "Hippoglossoides platessoides"
    ],

    "AUSTRALIA_NEW_ZEALAND": [
        "Nemadactylus macropterus",
        "Trachipterus trachypterus",
        "Forsterygion varium"
    ]
}

EARTH_RADIUS_KM = 6371.0088


print("=" * 75)
print("BLUEFIN SPECIES SPATIAL OVERLAP AUDIT")
print("=" * 75)


# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------

df = pd.read_csv(DATASET_PATH)

df["latitude"] = pd.to_numeric(
    df["latitude"], errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"], errors="coerce"
)

df = df.dropna(
    subset=["latitude", "longitude", "scientific_name"]
).copy()

print("\nValid records:", len(df))


# ------------------------------------------------------------
# ANALYZE EACH GROUP
# ------------------------------------------------------------

all_results = []

for group_name, species_list in GROUPS.items():

    print("\n" + "=" * 75)
    print("GROUP:", group_name)
    print("=" * 75)

    subset = df[
        df["scientific_name"].isin(species_list)
    ].copy()

    # Exact coordinate duplicates

    duplicates = (
        subset.groupby(
            ["latitude", "longitude", "scientific_name"]
        )
        .size()
        .reset_index(name="records")
    )

    duplicate_coordinates = (
        duplicates.groupby(
            ["latitude", "longitude"]
        )
        .filter(lambda x: x["scientific_name"].nunique() > 1)
    )

    print(
        "\nCoordinates shared by multiple species:",
        duplicate_coordinates[
            ["latitude", "longitude"]
        ].drop_duplicates().shape[0]
    )

    # Pairwise species comparisons

    pair_results = []

    for i, species_a in enumerate(species_list):

        a = subset[
            subset["scientific_name"] == species_a
        ].copy()

        if a.empty:
            continue

        coords_a = np.radians(
            a[["latitude", "longitude"]].to_numpy()
        )

        tree_a = BallTree(
            coords_a,
            metric="haversine"
        )

        for species_b in species_list[i + 1:]:

            b = subset[
                subset["scientific_name"] == species_b
            ].copy()

            if b.empty:
                continue

            coords_b = np.radians(
                b[["latitude", "longitude"]].to_numpy()
            )

            distances, _ = tree_a.query(
                coords_b,
                k=1
            )

            distances_km = (
                distances.flatten() * EARTH_RADIUS_KM
            )

            result = {
                "group": group_name,
                "species_a": species_a,
                "species_b": species_b,
                "records_a": len(a),
                "records_b": len(b),
                "median_nearest_distance_km": np.median(
                    distances_km
                ),
                "mean_nearest_distance_km": np.mean(
                    distances_km
                ),
                "within_1km": np.sum(distances_km <= 1),
                "within_5km": np.sum(distances_km <= 5),
                "within_10km": np.sum(distances_km <= 10),
                "within_25km": np.sum(distances_km <= 25)
            }

            pair_results.append(result)
            all_results.append(result)

    result_df = pd.DataFrame(pair_results)

    if not result_df.empty:

        result_df = result_df.sort_values(
            "median_nearest_distance_km"
        )

        print("\nSPECIES PAIR SPATIAL DISTANCES:")
        print(result_df.to_string(index=False))

    result_df.to_csv(
        OUTPUT_DIR / f"{group_name.lower()}_spatial_overlap.csv",
        index=False
    )


# ------------------------------------------------------------
# SAVE COMBINED RESULTS
# ------------------------------------------------------------

combined = pd.DataFrame(all_results)

combined.to_csv(
    OUTPUT_DIR / "combined_spatial_overlap.csv",
    index=False
)


print("\n" + "=" * 75)
print("SPATIAL OVERLAP AUDIT COMPLETED")
print("=" * 75)

print("\nOutput directory:")
print(OUTPUT_DIR)