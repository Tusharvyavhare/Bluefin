from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from pyproj import Transformer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import BallTree

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "ml-pipeline" / "data"
    / "bluefin_ml_dataset.csv"
)

OUTPUT_DIR = (
    ROOT / "ml-pipeline" / "data"
    / "model_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5

BLOCK_SIZE_KM = 25
BUFFER_DISTANCE_KM = 25

EARTH_RADIUS_KM = 6371.0088

FEATURES = [
    "latitude",
    "longitude",
    "observation_month",
    "depth_m"
]

TARGET = "scientific_name"

print("=" * 75)
print("BLUEFIN BUFFERED SPATIAL VALIDATION")
print("=" * 75)

print("Spatial block size:", BLOCK_SIZE_KM, "km")
print("Buffer distance:", BUFFER_DISTANCE_KM, "km")
print("Validation folds:", N_SPLITS)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n[1] LOADING DATASET")

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

print("Original records:", len(df))

required_columns = [
    "latitude",
    "longitude",
    "observation_date",
    "depth_m",
    TARGET
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df["observation_date"] = pd.to_datetime(
    df["observation_date"],
    errors="coerce",
    utc=True
)

df["observation_month"] = (
    df["observation_date"].dt.month
)

df["latitude"] = pd.to_numeric(
    df["latitude"], errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"], errors="coerce"
)

df["depth_m"] = pd.to_numeric(
    df["depth_m"], errors="coerce"
)

df.loc[
    (df["depth_m"] < 0)
    | (df["depth_m"] > 11000),
    "depth_m"
] = np.nan

df = df.dropna(
    subset=["latitude", "longitude", TARGET]
).copy()

df = df[
    df["latitude"].between(-90, 90)
    & df["longitude"].between(-180, 180)
].copy()

df = df.reset_index(drop=True)

print("Valid observations:", len(df))
print("Unique species:", df[TARGET].nunique())


# ============================================================
# 3. CREATE METRIC SPATIAL BLOCKS
# ============================================================

print("\n[2] CREATING SPATIAL BLOCKS")

# EPSG:6933 is a global equal-area projected coordinate system.
# Coordinates are converted to metres before creating blocks.

transformer = Transformer.from_crs(
    "EPSG:4326",
    "EPSG:6933",
    always_xy=True
)

x_m, y_m = transformer.transform(
    df["longitude"].to_numpy(),
    df["latitude"].to_numpy()
)

df["projected_x"] = x_m
df["projected_y"] = y_m

block_size_m = BLOCK_SIZE_KM * 1000

df["block_x"] = np.floor(
    df["projected_x"] / block_size_m
).astype(np.int64)

df["block_y"] = np.floor(
    df["projected_y"] / block_size_m
).astype(np.int64)

df["spatial_block"] = (
    df["block_x"].astype(str)
    + "_"
    + df["block_y"].astype(str)
)

print("Unique spatial blocks:", df["spatial_block"].nunique())

print("\nObservations per spatial block:")
print(
    df["spatial_block"]
    .value_counts()
    .describe()
    .to_string()
)


# ============================================================
# 4. CHECK SPECIES ELIGIBILITY
# ============================================================

print("\n[3] CHECKING SPECIES ELIGIBILITY")

species_block_counts = (
    df.groupby(TARGET)["spatial_block"].nunique()
)

eligible_species = species_block_counts[
    species_block_counts >= N_SPLITS
].index

excluded_species = species_block_counts[
    species_block_counts < N_SPLITS
]

print("Eligible species:", len(eligible_species))
print("Excluded species:", len(excluded_species))

if len(excluded_species):
    print("\nExcluded species:")
    print(excluded_species.to_string())

df = df[
    df[TARGET].isin(eligible_species)
].copy()

df = df.reset_index(drop=True)

X = df[FEATURES].copy()
y = df[TARGET].copy()

groups = df["spatial_block"].copy()

labels = sorted(y.unique())

print("\nEvaluation observations:", len(df))
print("Evaluation species:", len(labels))
print("Spatial groups:", groups.nunique())


# ============================================================
# 5. PREPARE SPATIAL VALIDATION
# ============================================================

print("\n[4] PREPARING SPATIAL VALIDATION")

cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

# Haversine calculations use latitude/longitude in radians.
coordinates_rad = np.radians(
    df[["latitude", "longitude"]].to_numpy()
)

buffer_radius = (
    BUFFER_DISTANCE_KM / EARTH_RADIUS_KM
)


# ============================================================
# 6. RANDOM FOREST MODEL
# ============================================================

def create_model():

    return Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        ),

        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )
    ])


# ============================================================
# 7. RUN BUFFERED SPATIAL VALIDATION
# ============================================================

print("\n[5] RUNNING BUFFERED SPATIAL VALIDATION")

all_metrics = []
all_predictions = []
all_reports = []

for fold, (train_idx, test_idx) in enumerate(
    cv.split(X, y, groups),
    start=1
):

    print("\n" + "=" * 65)
    print(f"FOLD {fold}")
    print("=" * 65)

    # Initial training and test indices.
    initial_train_idx = np.asarray(train_idx)
    test_idx = np.asarray(test_idx)

    test_coordinates = coordinates_rad[test_idx]

    # Build a spatial index for test observations.
    test_tree = BallTree(
        test_coordinates,
        metric="haversine"
    )

    # Find training observations within the buffer distance
    # of ANY test observation.
    train_coordinates = coordinates_rad[initial_train_idx]

    nearby_test_indices = test_tree.query_radius(
        train_coordinates,
        r=buffer_radius,
        return_distance=False
    )

    within_buffer = np.array([
        len(neighbors) > 0
        for neighbors in nearby_test_indices
    ])

    # Remove nearby training observations.
    filtered_train_idx = initial_train_idx[
        ~within_buffer
    ]

    removed_count = int(within_buffer.sum())

    X_train = X.iloc[filtered_train_idx]
    y_train = y.iloc[filtered_train_idx]

    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]

    print("Initial training records:", len(initial_train_idx))
    print("Removed by 25 km buffer:", removed_count)
    print("Remaining training records:", len(filtered_train_idx))
    print("Test records:", len(test_idx))

    if len(filtered_train_idx) == 0:
        print("ERROR: No training records remain. Skipping fold.")
        continue

    train_species = set(y_train.unique())
    test_species = set(y_test.unique())

    missing_train_species = sorted(
        test_species - train_species
    )

    print("Training species:", len(train_species))
    print("Test species:", len(test_species))
    print(
        "Test species absent from training:",
        len(missing_train_species)
    )

    if missing_train_species:
        print("Absent species:", missing_train_species)

    # Train model.
    model = create_model()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # Metrics.
    accuracy = accuracy_score(
        y_test, predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test, predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        labels=labels,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    macro_precision = precision_score(
        y_test,
        predictions,
        labels=labels,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_test,
        predictions,
        labels=labels,
        average="macro",
        zero_division=0
    )

    print("\nFOLD PERFORMANCE")

    print(f"Accuracy:           {accuracy:.4f}")
    print(f"Balanced accuracy:  {balanced_accuracy:.4f}")
    print(f"Macro F1:           {macro_f1:.4f}")
    print(f"Weighted F1:        {weighted_f1:.4f}")
    print(f"Macro precision:    {macro_precision:.4f}")
    print(f"Macro recall:       {macro_recall:.4f}")

    # Confirm geographic separation.
    remaining_coordinates = coordinates_rad[
        filtered_train_idx
    ]

    remaining_tree = BallTree(
        remaining_coordinates,
        metric="haversine"
    )

    nearest_distances, _ = remaining_tree.query(
        test_coordinates,
        k=1
    )

    min_distance_km = (
        nearest_distances.min() * EARTH_RADIUS_KM
    )

    print(
        "Minimum train-test distance:",
        f"{min_distance_km:.3f} km"
    )

    # Save fold metrics.
    all_metrics.append({
        "fold": fold,
        "initial_train_records": len(initial_train_idx),
        "removed_training_records": removed_count,
        "remaining_train_records": len(filtered_train_idx),
        "test_records": len(test_idx),
        "training_species": len(train_species),
        "test_species": len(test_species),
        "test_species_absent_from_training": len(
            missing_train_species
        ),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "minimum_train_test_distance_km": min_distance_km
    })

    # Save individual predictions.
    fold_predictions = pd.DataFrame({
        "observation_id": (
            df.iloc[test_idx]["observation_id"].values
            if "observation_id" in df.columns
            else test_idx
        ),
        "fold": fold,
        "actual_species": y_test.to_numpy(),
        "predicted_species": predictions,
        "correct": (
            y_test.to_numpy() == predictions
        )
    })

    all_predictions.append(fold_predictions)

    # Save classification report.
    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()
    report_df["fold"] = fold

    all_reports.append(report_df)


# ============================================================
# 8. SAVE RESULTS
# ============================================================

print("\n[6] SAVING RESULTS")

if not all_metrics:
    raise RuntimeError(
        "No validation folds completed. "
        "Check spatial groups and buffer settings."
    )

metrics_df = pd.DataFrame(all_metrics)

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

reports_df = pd.concat(
    all_reports,
    ignore_index=False
)

metrics_file = (
    OUTPUT_DIR
    / "bluefin_buffered_spatial_fold_metrics.csv"
)

predictions_file = (
    OUTPUT_DIR
    / "bluefin_buffered_spatial_predictions.csv"
)

reports_file = (
    OUTPUT_DIR
    / "bluefin_buffered_spatial_classification_reports.csv"
)

metrics_df.to_csv(
    metrics_file,
    index=False
)

predictions_df.to_csv(
    predictions_file,
    index=False
)

reports_df.to_csv(
    reports_file
    if False else reports_file,
    index=True
)


# ============================================================
# 9. OVERALL PERFORMANCE
# ============================================================

print("\n[7] OVERALL PERFORMANCE")

overall_accuracy = accuracy_score(
    predictions_df["actual_species"],
    predictions_df["predicted_species"]
)

overall_balanced_accuracy = balanced_accuracy_score(
    predictions_df["actual_species"],
    predictions_df["predicted_species"]
)

overall_macro_f1 = f1_score(
    predictions_df["actual_species"],
    predictions_df["predicted_species"],
    labels=labels,
    average="macro",
    zero_division=0
)

overall_weighted_f1 = f1_score(
    predictions_df["actual_species"],
    predictions_df["predicted_species"],
    average="weighted",
    zero_division=0
)

print("\nCOMBINED OUT-OF-FOLD RESULTS")

print("Evaluated predictions:", len(predictions_df))
print(f"Accuracy:           {overall_accuracy:.4f}")
print(f"Balanced accuracy:  {overall_balanced_accuracy:.4f}")
print(f"Macro F1:           {overall_macro_f1:.4f}")
print(f"Weighted F1:        {overall_weighted_f1:.4f}")

print("\nFOLD METRICS")
print(metrics_df.to_string(index=False))

print("\nOUTPUT FILES")
print(metrics_file)
print(predictions_file)
print(reports_file)

print("\nBUFFERED SPATIAL VALIDATION COMPLETED")
print("=" * 75)