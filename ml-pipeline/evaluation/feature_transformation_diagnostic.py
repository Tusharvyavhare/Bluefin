from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "bluefin_environmental_clusters.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "model_evaluation"
    / "feature_transformation"
)

PREDICTIONS_FILE = OUTPUT_DIR / "transformation_predictions.csv"

TARGET = "scientific_name"

FEATURES = [
    "sea_surface_temperature",
    "chlorophyll_a"
]

N_SPLITS = 5
RANDOM_STATE = 42


# ============================================================
# LOAD DATA
# ============================================================

print("\n========== FEATURE TRANSFORMATION DIAGNOSTIC ==========\n")

if not DATA_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

df = pd.read_csv(DATA_FILE)

required_columns = FEATURES + [
    TARGET,
    "latitude",
    "longitude"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

original_count = len(df)

df = df.dropna(subset=required_columns).copy()
df = df.reset_index(drop=True)

print(f"Original observations: {original_count}")
print(f"Valid observations: {len(df)}")


# ============================================================
# SPECIES DISTRIBUTION
# ============================================================

print("\n========== SPECIES DISTRIBUTION ==========\n")

species_counts = df[TARGET].value_counts()

print(species_counts)

ALL_CLASSES = sorted(df[TARGET].unique())

print("\nTotal species:", len(ALL_CLASSES))


# ============================================================
# FEATURE STATISTICS
# ============================================================

print("\n========== FEATURE STATISTICS ==========\n")

print(df[FEATURES].describe().round(4))

print("\nFeature skewness:")

print(df[FEATURES].skew().round(4))

if (df["chlorophyll_a"] < 0).any():
    raise ValueError(
        "Negative chlorophyll values found. "
        "Cannot safely apply log1p transformation."
    )


# ============================================================
# GEOGRAPHIC GROUPING
# ============================================================

print("\n========== GEOGRAPHIC GROUPING ==========\n")

df["latitude_group"] = np.floor(
    df["latitude"] / 5
).astype(int)

df["longitude_group"] = np.floor(
    df["longitude"] / 5
).astype(int)

df["spatial_group"] = (
    df["latitude_group"].astype(str)
    + "_"
    + df["longitude_group"].astype(str)
)

groups = df["spatial_group"]

print("Unique geographic groups:", groups.nunique())

print("\nGeographic groups per species:")

print(
    df.groupby(TARGET)["spatial_group"]
    .nunique()
)


# ============================================================
# GENERATE SAME SPATIAL FOLDS
# ============================================================

print("\n========== SPATIAL FOLD DIAGNOSTICS ==========\n")

X = df[FEATURES]
y = df[TARGET]

cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

folds = list(
    cv.split(X, y, groups)
)

fold_summary = []

for fold_number, (train_idx, test_idx) in enumerate(
    folds,
    start=1
):

    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]

    train_counts = (
        train_df[TARGET]
        .value_counts()
        .reindex(ALL_CLASSES, fill_value=0)
    )

    test_counts = (
        test_df[TARGET]
        .value_counts()
        .reindex(ALL_CLASSES, fill_value=0)
    )

    missing_train = train_counts[
        train_counts == 0
    ].index.tolist()

    missing_test = test_counts[
        test_counts == 0
    ].index.tolist()

    print(f"\n---------- FOLD {fold_number} ----------")

    print("Training observations:", len(train_df))
    print("Testing observations:", len(test_df))

    print("\nTraining species distribution:")
    print(train_counts)

    print("\nTesting species distribution:")
    print(test_counts)

    print("\nSpecies missing from training:", missing_train)
    print("Species missing from testing:", missing_test)

    fold_summary.append({
        "fold": fold_number,
        "train_size": len(train_df),
        "test_size": len(test_df),
        "missing_train_species": ", ".join(missing_train),
        "missing_test_species": ", ".join(missing_test)
    })


# ============================================================
# FEATURE TRANSFORMATION COMPARISON
# ============================================================

print("\n========== TRANSFORMATION VERIFICATION ==========\n")

raw_features = df[FEATURES].to_numpy()

log_features = df[FEATURES].copy()

log_features["chlorophyll_a"] = np.log1p(
    log_features["chlorophyll_a"]
)

log_features = log_features.to_numpy()

scaler = StandardScaler()

standardized_features = scaler.fit_transform(
    df[FEATURES]
)

print("Raw feature sample:")
print(raw_features[:5])

print("\nLog-transformed feature sample:")
print(log_features[:5])

print("\nStandardized feature sample:")
print(standardized_features[:5])


# ============================================================
# CHECK WHETHER TRANSFORMATIONS ARE DIFFERENT
# ============================================================

print("\n========== TRANSFORMATION DIFFERENCE CHECK ==========\n")

raw_vs_log = np.abs(
    raw_features - log_features
)

raw_vs_standardized = np.abs(
    raw_features - standardized_features
)

log_vs_standardized = np.abs(
    log_features - standardized_features
)

print(
    "Maximum difference: Raw vs Log:",
    np.max(raw_vs_log)
)

print(
    "Maximum difference: Raw vs Standardized:",
    np.max(raw_vs_standardized)
)

print(
    "Maximum difference: Log vs Standardized:",
    np.max(log_vs_standardized)
)

print(
    "\nRaw and Log features identical:",
    np.allclose(raw_features, log_features)
)

print(
    "Raw and Standardized features identical:",
    np.allclose(raw_features, standardized_features)
)

print(
    "Log and Standardized features identical:",
    np.allclose(log_features, standardized_features)
)


# ============================================================
# VERIFY TRANSFORMATION CHANGES
# ============================================================

print("\n========== INDIVIDUAL FEATURE CHECK ==========\n")

for index, feature in enumerate(FEATURES):

    print(f"\nFeature: {feature}")

    print(
        "Raw minimum:",
        round(raw_features[:, index].min(), 6)
    )

    print(
        "Raw maximum:",
        round(raw_features[:, index].max(), 6)
    )

    print(
        "Log minimum:",
        round(log_features[:, index].min(), 6)
    )

    print(
        "Log maximum:",
        round(log_features[:, index].max(), 6)
    )

    print(
        "Standardized minimum:",
        round(standardized_features[:, index].min(), 6)
    )

    print(
        "Standardized maximum:",
        round(standardized_features[:, index].max(), 6)
    )


# ============================================================
# CHECK SAVED PREDICTIONS
# ============================================================

print("\n========== SAVED PREDICTION DIAGNOSTICS ==========\n")

if PREDICTIONS_FILE.exists():

    predictions = pd.read_csv(PREDICTIONS_FILE)

    print("Prediction file columns:")
    print(predictions.columns.tolist())

    print("\nTotal prediction records:")
    print(len(predictions))

    print("\nFirst five records:")
    print(predictions.head())

    required_prediction_columns = [
        "actual_species",
        "predicted_species",
        "fold"
    ]

    if all(
        col in predictions.columns
        for col in required_prediction_columns
    ):

        if "experiment" in predictions.columns:

            experiment_groups = predictions.groupby(
                "experiment"
            )

        else:

            experiment_groups = [
                ("All Predictions", predictions)
            ]

        for experiment_name, experiment_df in experiment_groups:

            print(
                f"\n---------- {experiment_name} ----------"
            )

            print("\nActual species distribution:")

            print(
                experiment_df["actual_species"]
                .value_counts()
            )

            print("\nPredicted species distribution:")

            print(
                experiment_df["predicted_species"]
                .value_counts()
            )

            print("\nFold-wise prediction analysis:")

            for fold_number in sorted(
                experiment_df["fold"].unique()
            ):

                fold_df = experiment_df[
                    experiment_df["fold"] == fold_number
                ]

                actual = set(
                    fold_df["actual_species"].unique()
                )

                predicted = set(
                    fold_df["predicted_species"].unique()
                )

                print(f"\nFold {fold_number}")

                print("Actual classes:", sorted(actual))
                print("Predicted classes:", sorted(predicted))

                print(
                    "Predicted classes absent from actual:",
                    sorted(predicted - actual)
                )

                print(
                    "Correct predictions:",
                    (
                        fold_df["actual_species"]
                        == fold_df["predicted_species"]
                    ).sum()
                )

                print(
                    "Incorrect predictions:",
                    (
                        fold_df["actual_species"]
                        != fold_df["predicted_species"]
                    ).sum()
                )

    else:

        print(
            "\nPrediction file does not contain "
            "the expected prediction columns."
        )

else:

    print("Prediction file not found.")


# ============================================================
# SAVE FOLD SUMMARY
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

fold_summary_df = pd.DataFrame(fold_summary)

fold_summary_file = (
    OUTPUT_DIR
    / "feature_transformation_fold_diagnostic.csv"
)

fold_summary_df.to_csv(
    fold_summary_file,
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========== DIAGNOSTIC SUMMARY ==========\n")

print("Valid observations:", len(df))
print("Total species:", len(ALL_CLASSES))
print("Geographic groups:", groups.nunique())
print("Spatial folds:", len(folds))

print("\nTransformation differences:")

print(
    "Raw vs Log:",
    not np.allclose(raw_features, log_features)
)

print(
    "Raw vs Standardized:",
    not np.allclose(
        raw_features,
        standardized_features
    )
)

print(
    "Log vs Standardized:",
    not np.allclose(
        log_features,
        standardized_features
    )
)

print("\nSaved diagnostic file:")
print(fold_summary_file)

print("\n========== DIAGNOSTIC COMPLETED ==========\n")