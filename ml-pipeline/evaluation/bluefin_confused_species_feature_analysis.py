from pathlib import Path

import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    ROOT / "ml-pipeline" / "data" /
    "bluefin_ml_dataset.csv"
)

OUTPUT_DIR = (
    ROOT / "ml-pipeline" / "data" /
    "model_evaluation" /
    "feature_separation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


print("=" * 75)
print("BLUEFIN CONFUSED SPECIES FEATURE ANALYSIS")
print("=" * 75)


# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------

df = pd.read_csv(DATASET_PATH)

print("\nTotal observations:", len(df))


# ------------------------------------------------------------
# PREPARE FEATURES
# ------------------------------------------------------------

df["observation_date"] = pd.to_datetime(
    df["observation_date"],
    errors="coerce"
)

df["observation_month"] = (
    df["observation_date"].dt.month
)

features = [
    "latitude",
    "longitude",
    "depth_m",
    "observation_month",
    "sea_surface_temperature",
    "chlorophyll_a"
]

for column in features:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


# ------------------------------------------------------------
# SPECIES GROUPS
# ------------------------------------------------------------

groups = {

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
    ],

    "TROPICAL_SPECIES": [
        "Katsuwonus pelamis",
        "Thunnus albacares",
        "Chlorurus microrhinos"
    ]
}


# ------------------------------------------------------------
# FEATURE SEPARATION ANALYSIS
# ------------------------------------------------------------

all_results = []

for group_name, species_list in groups.items():

    print("\n" + "=" * 75)
    print("GROUP:", group_name)
    print("=" * 75)

    subset = df[
        df["scientific_name"].isin(species_list)
    ].copy()

    print("Total records:", len(subset))

    summary = (
        subset.groupby("scientific_name")[features]
        .agg(["count", "mean", "median", "std"])
        .round(3)
    )

    print("\nFEATURE STATISTICS:")
    print(summary.to_string())

    summary.to_csv(
        OUTPUT_DIR / f"{group_name.lower()}_feature_statistics.csv"
    )

    # Missing-value percentage

    missing = (
        subset.groupby("scientific_name")[features]
        .apply(lambda x: x.isna().mean() * 100)
        .round(2)
    )

    print("\nMISSING FEATURE PERCENTAGE:")
    print(missing.to_string())

    missing.to_csv(
        OUTPUT_DIR / f"{group_name.lower()}_missing_features.csv"
    )

    # Species-level feature records

    for species in species_list:

        species_df = subset[
            subset["scientific_name"] == species
        ]

        for feature in features:

            values = species_df[feature].dropna()

            all_results.append({
                "group": group_name,
                "species": species,
                "feature": feature,
                "available_records": len(values),
                "mean": values.mean() if len(values) else np.nan,
                "median": values.median() if len(values) else np.nan,
                "std": values.std() if len(values) > 1 else np.nan
            })


# ------------------------------------------------------------
# SAVE COMBINED RESULTS
# ------------------------------------------------------------

results = pd.DataFrame(all_results)

results.to_csv(
    OUTPUT_DIR / "combined_feature_separation.csv",
    index=False
)


print("\n" + "=" * 75)
print("FEATURE ANALYSIS COMPLETED")
print("=" * 75)

print("\nOutput directory:")
print(OUTPUT_DIR)