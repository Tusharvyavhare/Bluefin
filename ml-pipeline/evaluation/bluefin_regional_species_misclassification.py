
from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# BLUEFIN REGIONAL SPECIES MISCLASSIFICATION ANALYSIS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_FILE = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "bluefin_ml_dataset.csv"
)

PREDICTIONS_FILE = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "model_evaluation"
    / "bluefin_buffered_spatial_predictions.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "model_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_REGION_RECORDS = 100
TOP_REGIONS = 10

print("=" * 75)
print("BLUEFIN REGIONAL SPECIES MISCLASSIFICATION ANALYSIS")
print("=" * 75)


# ============================================================
# 1. LOAD DATA
# ============================================================

print("\n[1] LOADING DATA")

dataset = pd.read_csv(DATASET_FILE)
predictions = pd.read_csv(PREDICTIONS_FILE)

print("Dataset records:", len(dataset))
print("Prediction records:", len(predictions))

required_dataset = [
    "observation_id",
    "scientific_name",
    "latitude",
    "longitude"
]

required_predictions = [
    "observation_id",
    "actual_species",
    "predicted_species",
    "fold"
]

for col in required_dataset:
    if col not in dataset.columns:
        raise ValueError(f"Missing dataset column: {col}")

for col in required_predictions:
    if col not in predictions.columns:
        raise ValueError(f"Missing prediction column: {col}")

if dataset["observation_id"].duplicated().any():
    raise ValueError("Duplicate observation IDs found in dataset.")

if predictions["observation_id"].duplicated().any():
    raise ValueError("Duplicate observation IDs found in predictions.")


# ============================================================
# 2. MERGE PREDICTIONS WITH GEOGRAPHIC COORDINATES
# ============================================================

print("\n[2] MERGING PREDICTIONS WITH COORDINATES")

data = predictions.merge(
    dataset[
        [
            "observation_id",
            "scientific_name",
            "latitude",
            "longitude",
            "depth_m"
        ]
    ],
    on="observation_id",
    how="left",
    validate="one_to_one",
    indicator=True
)

print("\nMerge status:")
print(data["_merge"].value_counts())

if (data["_merge"] != "both").any():
    raise ValueError(
        "Some predictions could not be matched to dataset records."
    )

data.drop(columns=["_merge"], inplace=True)

data["latitude"] = pd.to_numeric(
    data["latitude"], errors="coerce"
)

data["longitude"] = pd.to_numeric(
    data["longitude"], errors="coerce"
)

data["correct"] = (
    data["actual_species"] == data["predicted_species"]
)

data = data.dropna(
    subset=["latitude", "longitude"]
).copy()

print("\nMerged records with valid coordinates:", len(data))


# ============================================================
# 3. CREATE GEOGRAPHIC GRID
# ============================================================

print("\n[3] CREATING GEOGRAPHIC GRID")

# Same 10-degree geographic band approach used previously.

data["latitude_band"] = (
    np.floor(data["latitude"] / 10) * 10
)

data["longitude_band"] = (
    np.floor(data["longitude"] / 10) * 10
)

data["latitude_band"] = data["latitude_band"].astype(int)
data["longitude_band"] = data["longitude_band"].astype(int)

data["region"] = (
    data["latitude_band"].astype(str)
    + " / "
    + data["longitude_band"].astype(str)
)


# ============================================================
# 4. REGIONAL PERFORMANCE
# ============================================================

print("\n[4] CALCULATING REGIONAL PERFORMANCE")

regional = (
    data.groupby(
        ["latitude_band", "longitude_band", "region"]
    )
    .agg(
        records=("observation_id", "count"),
        correct=("correct", "sum")
    )
    .reset_index()
)

regional["incorrect"] = (
    regional["records"] - regional["correct"]
)

regional["accuracy"] = (
    regional["correct"] / regional["records"] * 100
)

regional["error_rate"] = (
    regional["incorrect"] / regional["records"] * 100
)

regional = regional.sort_values("accuracy")

regional_file = (
    OUTPUT_DIR / "bluefin_regional_misclassification_summary.csv"
)

regional.to_csv(regional_file, index=False)

eligible_regions = regional[
    regional["records"] >= MIN_REGION_RECORDS
].copy()

worst_regions = eligible_regions.head(TOP_REGIONS)

best_regions = eligible_regions.sort_values(
    "accuracy", ascending=False
).head(TOP_REGIONS)

print("\nLOWEST ACCURACY REGIONS")
print("-" * 75)

print(
    worst_regions[
        [
            "latitude_band",
            "longitude_band",
            "records",
            "correct",
            "incorrect",
            "accuracy"
        ]
    ].to_string(index=False)
)

print("\nHIGHEST ACCURACY REGIONS")
print("-" * 75)

print(
    best_regions[
        [
            "latitude_band",
            "longitude_band",
            "records",
            "correct",
            "incorrect",
            "accuracy"
        ]
    ].to_string(index=False)
)


# ============================================================
# 5. SPECIES PERFORMANCE INSIDE WORST REGIONS
# ============================================================

print("\n[5] ANALYSING SPECIES IN WORST REGIONS")

worst_region_keys = set(
    zip(
        worst_regions["latitude_band"],
        worst_regions["longitude_band"]
    )
)

regional_species = data[
    data.apply(
        lambda row: (
            row["latitude_band"],
            row["longitude_band"]
        ) in worst_region_keys,
        axis=1
    )
].copy()

species_performance = (
    regional_species.groupby(
        [
            "latitude_band",
            "longitude_band",
            "actual_species"
        ]
    )
    .agg(
        records=("observation_id", "count"),
        correct=("correct", "sum")
    )
    .reset_index()
)

species_performance["incorrect"] = (
    species_performance["records"]
    - species_performance["correct"]
)

species_performance["accuracy"] = (
    species_performance["correct"]
    / species_performance["records"]
    * 100
)

species_performance = species_performance.sort_values(
    ["latitude_band", "longitude_band", "accuracy"]
)

species_file = (
    OUTPUT_DIR
    / "bluefin_regional_species_performance.csv"
)

species_performance.to_csv(species_file, index=False)

print("\nWORST-PERFORMING SPECIES WITHIN EACH REGION")
print("-" * 75)

for _, region in worst_regions.iterrows():

    lat = region["latitude_band"]
    lon = region["longitude_band"]

    subset = species_performance[
        (species_performance["latitude_band"] == lat)
        & (species_performance["longitude_band"] == lon)
    ]

    print(
        f"\nRegion: Latitude {lat}, Longitude {lon}"
        f" | Records: {region['records']}"
        f" | Accuracy: {region['accuracy']:.2f}%"
    )

    print(
        subset[
            [
                "actual_species",
                "records",
                "correct",
                "incorrect",
                "accuracy"
            ]
        ].head(10).to_string(index=False)
    )


# ============================================================
# 6. SPECIES CONFUSION PAIRS WITHIN WORST REGIONS
# ============================================================

print("\n[6] ANALYSING REGIONAL SPECIES CONFUSIONS")

incorrect = regional_species[
    ~regional_species["correct"]
].copy()

confusions = (
    incorrect.groupby(
        [
            "latitude_band",
            "longitude_band",
            "actual_species",
            "predicted_species"
        ]
    )
    .size()
    .reset_index(name="error_count")
)

confusions = confusions.sort_values(
    ["latitude_band", "longitude_band", "error_count"],
    ascending=[True, True, False]
)

confusion_file = (
    OUTPUT_DIR
    / "bluefin_regional_species_confusions.csv"
)

confusions.to_csv(confusion_file, index=False)

for _, region in worst_regions.iterrows():

    lat = region["latitude_band"]
    lon = region["longitude_band"]

    subset = confusions[
        (confusions["latitude_band"] == lat)
        & (confusions["longitude_band"] == lon)
    ].head(10)

    print(
        f"\nREGION: Latitude {lat}, Longitude {lon}"
    )

    if subset.empty:
        print("No incorrect predictions.")
    else:
        print(
            subset[
                [
                    "actual_species",
                    "predicted_species",
                    "error_count"
                ]
            ].to_string(index=False)
        )


# ============================================================
# 7. OVERALL TOP REGIONAL ERROR CONTRIBUTORS
# ============================================================

print("\n[7] TOP SPECIES CONTRIBUTING TO REGIONAL ERRORS")

error_contributors = (
    incorrect.groupby("actual_species")
    .size()
    .reset_index(name="incorrect_predictions")
    .sort_values("incorrect_predictions", ascending=False)
)

contributors_file = (
    OUTPUT_DIR
    / "bluefin_regional_error_contributors.csv"
)

error_contributors.to_csv(
    contributors_file,
    index=False
)

print(error_contributors.head(20).to_string(index=False))


# ============================================================
# 8. SAVE ANALYSIS REPORT
# ============================================================

report_file = (
    OUTPUT_DIR
    / "bluefin_regional_species_misclassification_report.txt"
)

with open(report_file, "w", encoding="utf-8") as report:

    report.write(
        "BLUEFIN REGIONAL SPECIES MISCLASSIFICATION ANALYSIS\n"
    )

    report.write("=" * 70 + "\n\n")

    report.write(f"Dataset records: {len(dataset)}\n")
    report.write(f"Prediction records: {len(predictions)}\n")
    report.write(f"Records with valid coordinates: {len(data)}\n")

    report.write(
        f"Overall accuracy: "
        f"{data['correct'].mean() * 100:.2f}%\n\n"
    )

    report.write("WORST GEOGRAPHIC REGIONS\n")
    report.write("-" * 70 + "\n")

    report.write(
        worst_regions.to_string(index=False)
    )

    report.write("\n\nBEST GEOGRAPHIC REGIONS\n")
    report.write("-" * 70 + "\n")

    report.write(
        best_regions.to_string(index=False)
    )

    report.write("\n\nTOP REGIONAL ERROR CONTRIBUTORS\n")
    report.write("-" * 70 + "\n")

    report.write(
        error_contributors.head(20).to_string(index=False)
    )

print("\n[8] OUTPUT FILES CREATED")
print("-" * 75)

for file in [
    regional_file,
    species_file,
    confusion_file,
    contributors_file,
    report_file
]:
    print(file)

print("\n" + "=" * 75)
print("REGIONAL MISCLASSIFICATION ANALYSIS COMPLETED")
print("=" * 75)