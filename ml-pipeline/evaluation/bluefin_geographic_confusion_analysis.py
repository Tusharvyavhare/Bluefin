import pandas as pd
import numpy as np
import h3
from pathlib import Path


# ============================================================
# BLUEFIN GEOGRAPHIC CONFUSION ANALYSIS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "ml-pipeline" / "data"
EVAL_DIR = DATA_DIR / "model_evaluation"

PREDICTIONS_FILE = (
    EVAL_DIR / "bluefin_species_spatial_predictions.csv"
)

DATASET_FILE = DATA_DIR / "bluefin_ml_dataset.csv"

OUTPUT_DIR = EVAL_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


print("=" * 75)
print("BLUEFIN GEOGRAPHIC CONFUSION ANALYSIS")
print("=" * 75)


# ============================================================
# 1. LOAD FILES
# ============================================================

print("\n[1] LOADING DATA")

predictions = pd.read_csv(PREDICTIONS_FILE)
dataset = pd.read_csv(DATASET_FILE)

print("Predictions:", len(predictions))
print("Dataset:", len(dataset))

print("\nPrediction columns:")
print(predictions.columns.tolist())

print("\nDataset columns:")
print(dataset.columns.tolist())


# ============================================================
# 2. FILTER BEST MODEL
# ============================================================

print("\n[2] FILTERING RANDOM FOREST H3 RESOLUTION 4")

df = predictions[
    (predictions["resolution"] == 4)
    & (predictions["model"] == "RandomForest")
].copy()

print("Selected predictions:", len(df))


# ============================================================
# 3. MERGE COORDINATES AND ADDITIONAL DATA
# ============================================================

print("\n[3] PREPARING GEOGRAPHIC DATA")

# Normalize possible identifier names
prediction_id = next(
    (c for c in ["observation_id", "id", "fish_observation_id"]
     if c in df.columns),
    None
)

dataset_id = next(
    (c for c in ["observation_id", "id", "fish_observation_id"]
     if c in dataset.columns),
    None
)

if prediction_id and dataset_id:
    if prediction_id != dataset_id:
        dataset = dataset.rename(
            columns={dataset_id: prediction_id}
        )

    extra_columns = [
        c for c in dataset.columns
        if c not in df.columns
    ]

    df = df.merge(
        dataset[[prediction_id] + extra_columns],
        on=prediction_id,
        how="left"
    )

    print("Merged using:", prediction_id)

else:
    print("No matching observation ID found.")

# Identify coordinate columns
lat_col = next(
    (c for c in ["latitude", "lat", "decimalLatitude"]
     if c in df.columns),
    None
)

lon_col = next(
    (c for c in ["longitude", "lon", "decimalLongitude"]
     if c in df.columns),
    None
)

if not lat_col or not lon_col:
    raise ValueError(
        "Latitude/longitude columns not found. "
        "Check the printed column names."
    )

df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")

df = df.dropna(subset=[lat_col, lon_col])

print("Valid geographic predictions:", len(df))


# ============================================================
# 4. IDENTIFY DATA SOURCE COLUMN
# ============================================================

source_candidates = [
    "source",
    "source_name",
    "data_source",
    "dataset",
    "dataset_name",
    "institution_code"
]

source_col = next(
    (c for c in source_candidates if c in df.columns),
    None
)

if source_col:
    print("Data source column:", source_col)
else:
    print("No recognized data source column found.")


# ============================================================
# 5. CALCULATE H3 CELLS
# ============================================================

print("\n[4] CALCULATING H3 CELLS")

for resolution in [3, 4, 5]:

    column = f"h3_res{resolution}"

    df[column] = df.apply(
        lambda row: h3.latlng_to_cell(
            float(row[lat_col]),
            float(row[lon_col]),
            resolution
        ),
        axis=1
    )

print("H3 cells generated for resolutions 3, 4 and 5.")


# ============================================================
# 6. FIND MISCLASSIFIED RECORDS
# ============================================================

print("\n[5] IDENTIFYING CLASSIFICATION ERRORS")

errors = df[
    df["actual_species"] != df["predicted_species"]
].copy()

print("Total predictions:", len(df))
print("Incorrect predictions:", len(errors))
print(
    "Error percentage:",
    round(len(errors) / len(df) * 100, 2),
    "%"
)


# ============================================================
# 7. ANALYZE TOP CONFUSION PAIRS
# ============================================================

print("\n[6] ANALYZING TOP CONFUSION PAIRS")

confusion_pairs = (
    errors.groupby(
        ["actual_species", "predicted_species"]
    )
    .size()
    .reset_index(name="error_count")
    .sort_values("error_count", ascending=False)
)

top_pairs = confusion_pairs.head(20).copy()

print("\nTop 20 confusion pairs:")
print(top_pairs.to_string(index=False))


# ============================================================
# 8. GEOGRAPHIC OVERLAP ANALYSIS
# ============================================================

print("\n[7] GEOGRAPHIC OVERLAP ANALYSIS")

overlap_results = []

for _, pair in top_pairs.iterrows():

    actual = pair["actual_species"]
    predicted = pair["predicted_species"]

    actual_data = df[
        df["actual_species"] == actual
    ]

    predicted_data = df[
        df["actual_species"] == predicted
    ]

    result = {
        "actual_species": actual,
        "predicted_species": predicted,
        "error_count": pair["error_count"]
    }

    for resolution in [3, 4, 5]:

        column = f"h3_res{resolution}"

        actual_cells = set(
            actual_data[column].dropna()
        )

        predicted_cells = set(
            predicted_data[column].dropna()
        )

        common_cells = actual_cells.intersection(
            predicted_cells
        )

        union_cells = actual_cells.union(
            predicted_cells
        )

        jaccard = (
            len(common_cells) / len(union_cells)
            if union_cells else 0
        )

        result[f"actual_cells_res{resolution}"] = len(
            actual_cells
        )

        result[f"predicted_cells_res{resolution}"] = len(
            predicted_cells
        )

        result[f"common_cells_res{resolution}"] = len(
            common_cells
        )

        result[f"jaccard_res{resolution}"] = round(
            jaccard, 4
        )

    overlap_results.append(result)

overlap_df = pd.DataFrame(overlap_results)

print("\nGeographic overlap results:")
print(overlap_df.to_string(index=False))


# ============================================================
# 9. WHERE ARE THE ACTUAL ERRORS OCCURRING?
# ============================================================

print("\n[8] ERROR GEOGRAPHIC DISTRIBUTION")

for resolution in [3, 4, 5]:

    column = f"h3_res{resolution}"

    geographic_errors = (
        errors.groupby(column)
        .size()
        .reset_index(name="error_count")
        .sort_values("error_count", ascending=False)
    )

    print(f"\nH3 RESOLUTION {resolution}")
    print(geographic_errors.head(10).to_string(index=False))

    geographic_errors.to_csv(
        OUTPUT_DIR /
        f"bluefin_geographic_errors_res{resolution}.csv",
        index=False
    )


# ============================================================
# 10. DATA SOURCE ERROR ANALYSIS
# ============================================================

if source_col:

    print("\n[9] DATA SOURCE ERROR ANALYSIS")

    source_analysis = (
        df.groupby(source_col)
        .agg(
            total_records=("actual_species", "size"),
            incorrect_predictions=(
                "actual_species",
                lambda x: (
                    x != df.loc[x.index, "predicted_species"]
                ).sum()
            )
        )
        .reset_index()
    )

    source_analysis["error_percentage"] = (
        source_analysis["incorrect_predictions"]
        / source_analysis["total_records"]
        * 100
    ).round(2)

    print(source_analysis.to_string(index=False))

    source_analysis.to_csv(
        OUTPUT_DIR / "bluefin_source_error_analysis.csv",
        index=False
    )


# ============================================================
# 11. SPECIES GEOGRAPHIC CENTROIDS
# ============================================================

print("\n[10] SPECIES GEOGRAPHIC CENTROIDS")

centroids = (
    df.groupby("actual_species")
    .agg(
        observation_count=("actual_species", "size"),
        mean_latitude=(lat_col, "mean"),
        mean_longitude=(lon_col, "mean"),
        min_latitude=(lat_col, "min"),
        max_latitude=(lat_col, "max"),
        min_longitude=(lon_col, "min"),
        max_longitude=(lon_col, "max")
    )
    .reset_index()
)

centroids.to_csv(
    OUTPUT_DIR / "bluefin_species_geographic_centroids.csv",
    index=False
)

print("Species geographic centroids generated.")


# ============================================================
# 12. SAVE RESULTS
# ============================================================

print("\n[11] SAVING RESULTS")

top_pairs.to_csv(
    OUTPUT_DIR / "bluefin_top_geographic_confusion_pairs.csv",
    index=False
)

overlap_df.to_csv(
    OUTPUT_DIR / "bluefin_species_geographic_overlap.csv",
    index=False
)

errors.to_csv(
    OUTPUT_DIR / "bluefin_misclassified_geographic_records.csv",
    index=False
)

centroids.to_csv(
    OUTPUT_DIR / "bluefin_species_geographic_centroids.csv",
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("GEOGRAPHIC CONFUSION ANALYSIS COMPLETED")
print("=" * 75)

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.glob("bluefin_*geographic*.csv")):
    print(file.name)

print("bluefin_source_error_analysis.csv")
print("bluefin_top_geographic_confusion_pairs.csv")

print("\nOutput directory:")
print(OUTPUT_DIR)