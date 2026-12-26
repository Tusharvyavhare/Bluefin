
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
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
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "sea_surface_temperature",
    "chlorophyll_a"
]

TARGET = "scientific_name"

RANDOM_STATE = 42
N_SPLITS = 5


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\n========== SPATIAL AND TEMPORAL VALIDATION ==========\n")

df = pd.read_csv(INPUT_FILE)

required_columns = FEATURES + [
    TARGET,
    "latitude",
    "longitude",
    "observation_date"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(
    subset=FEATURES + [TARGET, "latitude", "longitude"]
).copy()

df["observation_date"] = pd.to_datetime(
    df["observation_date"],
    errors="coerce",
    utc=True
)

print("Valid spatial observations:", len(df))

print("\nSpecies distribution:")
print(df[TARGET].value_counts())


# ==========================================
# 3. MODEL
# ==========================================

def create_model():

    return Pipeline([
        ("scaler", StandardScaler()),

        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ])


# ==========================================
# 4. EVALUATION FUNCTION
# ==========================================

def evaluate_predictions(
    y_true,
    y_pred,
    labels,
    validation_name
):

    return {
        "validation": validation_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        )
    }


labels = sorted(df[TARGET].unique())

results = []
spatial_predictions = []


# ==========================================
# 5. SPATIAL GROUP VALIDATION
# ==========================================

print("\n========== SPATIAL VALIDATION ==========\n")

# Create geographic grid cells.
# Each 5-degree latitude/longitude cell
# is assigned to one geographic group.

df["spatial_group"] = (
    (np.floor((df["latitude"] + 90) / 5)).astype(str)
    + "_"
    + (np.floor((df["longitude"] + 180) / 5)).astype(str)
)

print("Unique geographic groups:", df["spatial_group"].nunique())

X = df[FEATURES]
y = df[TARGET]
groups = df["spatial_group"]

class_group_counts = (
    df.groupby(TARGET)["spatial_group"].nunique()
)

print("\nGeographic groups represented per species:")
print(class_group_counts)

if class_group_counts.min() < N_SPLITS:

    print(
        "\nWARNING: Some species occur in fewer than "
        "5 geographic groups."
    )

    print(
        "Five-fold spatial validation may not reliably "
        "evaluate every species."
    )

else:

    spatial_cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    fold_number = 0

    for train_idx, test_idx in spatial_cv.split(
        X, y, groups
    ):

        fold_number += 1

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        model = create_model()

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        print(f"\nSpatial Fold {fold_number}")

        print("Training observations:", len(train_idx))
        print("Testing observations:", len(test_idx))

        print("\nTest species distribution:")
        print(y_test.value_counts())

        if set(y_train) != set(labels):

            print(
                "WARNING: Training fold does not contain "
                "all species."
            )

        metrics = evaluate_predictions(
            y_test,
            predictions,
            labels,
            f"Spatial Fold {fold_number}"
        )

        results.append(metrics)

        fold_output = pd.DataFrame({
            "actual_species": y_test.values,
            "predicted_species": predictions,
            "fold": fold_number
        })

        spatial_predictions.append(fold_output)

        print("Accuracy:", round(metrics["accuracy"], 4))
        print(
            "Balanced accuracy:",
            round(metrics["balanced_accuracy"], 4)
        )
        print("Macro F1:", round(metrics["macro_f1"], 4))


# ==========================================
# 6. SAVE SPATIAL PREDICTIONS
# ==========================================

if spatial_predictions:

    spatial_df = pd.concat(
        spatial_predictions,
        ignore_index=True
    )

    spatial_df.to_csv(
        OUTPUT_DIR / "spatial_validation_predictions.csv",
        index=False
    )


# ==========================================
# 7. TEMPORAL HOLDOUT VALIDATION
# ==========================================

print("\n========== TEMPORAL VALIDATION ==========\n")

temporal_df = df.dropna(
    subset=["observation_date"]
).sort_values("observation_date").copy()

print("Observations with valid dates:", len(temporal_df))

if len(temporal_df) < 20:

    print("Insufficient dated observations for temporal validation.")

else:

    cutoff_index = int(len(temporal_df) * 0.80)

    train_df = temporal_df.iloc[:cutoff_index]
    test_df = temporal_df.iloc[cutoff_index:]

    print("Training observations:", len(train_df))
    print("Testing observations:", len(test_df))

    print("\nTraining date range:")
    print(
        train_df["observation_date"].min(),
        "to",
        train_df["observation_date"].max()
    )

    print("\nTesting date range:")
    print(
        test_df["observation_date"].min(),
        "to",
        test_df["observation_date"].max()
    )

    print("\nTraining species:")
    print(train_df[TARGET].value_counts())

    print("\nTesting species:")
    print(test_df[TARGET].value_counts())

    if (
        set(train_df[TARGET]) != set(labels)
        or set(test_df[TARGET]) != set(labels)
    ):

        print(
            "\nTEMPORAL VALIDATION NOT SCORED:"
            "\nThe chronological split does not contain "
            "all three species in both training and testing."
            "\nThis is a data coverage limitation, not a "
            "reason to randomly rearrange the dates."
        )

    else:

        temporal_model = create_model()

        temporal_model.fit(
            train_df[FEATURES],
            train_df[TARGET]
        )

        temporal_predictions = temporal_model.predict(
            test_df[FEATURES]
        )

        temporal_metrics = evaluate_predictions(
            test_df[TARGET],
            temporal_predictions,
            labels,
            "Temporal Holdout"
        )

        results.append(temporal_metrics)

        print("\nTemporal classification report:\n")

        print(
            classification_report(
                test_df[TARGET],
                temporal_predictions,
                zero_division=0
            )
        )

        print("\nTemporal metrics:")

        for key, value in temporal_metrics.items():
            print(key, ":", value)

        temporal_output = pd.DataFrame({
            "observation_date": test_df["observation_date"],
            "actual_species": test_df[TARGET],
            "predicted_species": temporal_predictions
        })

        temporal_output.to_csv(
            OUTPUT_DIR / "temporal_validation_predictions.csv",
            index=False
        )


# ==========================================
# 8. SAVE VALIDATION SUMMARY
# ==========================================

print("\n========== VALIDATION SUMMARY ==========\n")

if results:

    results_df = pd.DataFrame(results)

    results_file = (
        OUTPUT_DIR / "spatial_temporal_validation_summary.csv"
    )

    results_df.to_csv(
        results_file,
        index=False
    )

    print(results_df.to_string(index=False))

    print("\nSummary saved:", results_file)

else:

    print("No validation metrics could be calculated.")


# ==========================================
# 9. FINAL STATUS
# ==========================================

print("\n========== VALIDATION COMPLETED ==========\n")

print("Output directory:", OUTPUT_DIR)

print(
    "\nIMPORTANT: Spatial and temporal validation "
    "measure generalization differently from random "
    "cross-validation."
)

print(
    "These results apply only to the available "
    "presence-only observations."
)
