
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "model_evaluation"
)

PREDICTION_FILE = (
    DATA_DIR / "bluefin_species_spatial_predictions.csv"
)

METRICS_FILE = (
    DATA_DIR / "bluefin_species_spatial_fold_metrics.csv"
)

print("\n" + "=" * 70)
print("BLUEFIN SPECIES ERROR ANALYSIS")
print("=" * 70)

predictions = pd.read_csv(PREDICTION_FILE)
metrics = pd.read_csv(METRICS_FILE)

# --------------------------------------------------
# 1. SELECT BEST BASELINE MODEL
# --------------------------------------------------

df = predictions[
    (predictions["resolution"] == 4)
    & (predictions["model"] == "RandomForest")
].copy()

if df.empty:
    raise ValueError("No Random Forest resolution-4 predictions found.")

print("\n1. DATASET SUMMARY")
print("-" * 60)

print("Predictions:", len(df))
print("Actual species:", df["actual_species"].nunique())
print("Predicted species:", df["predicted_species"].nunique())

print("\nFold distribution:")
print(df["fold"].value_counts().sort_index())

# --------------------------------------------------
# 2. SPECIES-WISE CLASSIFICATION PERFORMANCE
# --------------------------------------------------

print("\n2. SPECIES-WISE PERFORMANCE")
print("-" * 60)

labels = sorted(df["actual_species"].unique())

report = classification_report(
    df["actual_species"],
    df["predicted_species"],
    labels=labels,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

species_report = report_df.loc[
    labels,
    ["precision", "recall", "f1-score", "support"]
].copy()

species_report = species_report.sort_values(
    "f1-score",
    ascending=True
)

print("\n10 Most difficult species:")
print(species_report.head(10).round(4).to_string())

print("\n10 Best predicted species:")
print(species_report.tail(10).round(4).to_string())

species_report.to_csv(
    DATA_DIR / "bluefin_species_wise_performance.csv"
)

# --------------------------------------------------
# 3. CONFUSION MATRIX
# --------------------------------------------------

print("\n3. CONFUSION MATRIX")
print("-" * 60)

cm = confusion_matrix(
    df["actual_species"],
    df["predicted_species"],
    labels=labels
)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

cm_df.to_csv(
    DATA_DIR / "bluefin_species_error_confusion_matrix.csv"
)

# --------------------------------------------------
# 4. MOST COMMON CLASSIFICATION ERRORS
# --------------------------------------------------

print("\n4. MOST COMMON SPECIES CONFUSIONS")
print("-" * 60)

errors = df[
    df["actual_species"] != df["predicted_species"]
]

confusions = (
    errors.groupby(
        ["actual_species", "predicted_species"]
    )
    .size()
    .reset_index(name="error_count")
    .sort_values(
        "error_count",
        ascending=False
    )
)

print(confusions.head(20).to_string(index=False))

confusions.to_csv(
    DATA_DIR / "bluefin_species_top_confusions.csv",
    index=False
)

# --------------------------------------------------
# 5. FOLD-WISE PERFORMANCE
# --------------------------------------------------

print("\n5. FOLD-WISE PERFORMANCE")
print("-" * 60)

fold_metrics = metrics[
    (metrics["resolution"] == 4)
    & (metrics["model"] == "RandomForest")
].copy()

print(
    fold_metrics[
        [
            "fold",
            "train_observations",
            "test_observations",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "weighted_f1"
        ]
    ].round(4).to_string(index=False)
)

# --------------------------------------------------
# 6. SPECIES PREDICTION DISTRIBUTION
# --------------------------------------------------

print("\n6. PREDICTION DISTRIBUTION")
print("-" * 60)

actual_counts = df["actual_species"].value_counts()
predicted_counts = df["predicted_species"].value_counts()

distribution = pd.DataFrame({
    "actual_count": actual_counts,
    "predicted_count": predicted_counts
}).fillna(0)

distribution["difference"] = (
    distribution["predicted_count"]
    - distribution["actual_count"]
)

print(
    distribution.sort_values(
        "difference"
    ).head(10).to_string()
)

distribution.to_csv(
    DATA_DIR / "bluefin_species_prediction_distribution.csv"
)

# --------------------------------------------------
# 7. SUMMARY
# --------------------------------------------------

print("\n" + "=" * 70)
print("ERROR ANALYSIS COMPLETED")
print("=" * 70)

print("\nGenerated files:")

for filename in [
    "bluefin_species_wise_performance.csv",
    "bluefin_species_error_confusion_matrix.csv",
    "bluefin_species_top_confusions.csv",
    "bluefin_species_prediction_distribution.csv"
]:
    print(filename)

print("\nOutput directory:", DATA_DIR)
