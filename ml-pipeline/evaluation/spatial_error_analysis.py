from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVALUATION_DIR = (
    PROJECT_ROOT / "ml-pipeline" / "data" / "model_evaluation"
)

PREDICTION_FILE = (
    EVALUATION_DIR / "spatial_validation_predictions.csv"
)

OUTPUT_DIR = EVALUATION_DIR / "spatial_error_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. LOAD PREDICTIONS
# ==========================================================

print("\n========== SPATIAL ERROR ANALYSIS ==========\n")

if not PREDICTION_FILE.exists():
    raise FileNotFoundError(PREDICTION_FILE)

df = pd.read_csv(PREDICTION_FILE)

required_columns = [
    "actual_species",
    "predicted_species",
    "fold"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df = df.dropna(subset=required_columns).copy()

df["actual_species"] = df["actual_species"].astype(str)
df["predicted_species"] = df["predicted_species"].astype(str)

df["correct"] = (
    df["actual_species"] == df["predicted_species"]
)

df["error"] = ~df["correct"]

print("Total predictions:", len(df))
print("Correct predictions:", int(df["correct"].sum()))
print("Incorrect predictions:", int(df["error"].sum()))

print(
    "Overall accuracy:",
    round(df["correct"].mean(), 4)
)


# ==========================================================
# 3. FOLD-WISE ANALYSIS
# ==========================================================

print("\n========== FOLD-WISE ANALYSIS ==========\n")

fold_results = []

for fold, group in df.groupby("fold"):

    correct = int(group["correct"].sum())
    incorrect = int(group["error"].sum())

    accuracy = group["correct"].mean()

    fold_results.append({
        "fold": fold,
        "total_observations": len(group),
        "correct_predictions": correct,
        "incorrect_predictions": incorrect,
        "accuracy": accuracy,
        "error_rate": 1 - accuracy
    })

    print(f"Fold {fold}")
    print("Observations:", len(group))
    print("Correct:", correct)
    print("Incorrect:", incorrect)
    print("Accuracy:", round(accuracy, 4))
    print()

fold_df = pd.DataFrame(fold_results)

fold_df.to_csv(
    OUTPUT_DIR / "fold_error_analysis.csv",
    index=False
)


# ==========================================================
# 4. SPECIES-WISE ANALYSIS
# ==========================================================

print("\n========== SPECIES-WISE ANALYSIS ==========\n")

species_results = []

for species, group in df.groupby("actual_species"):

    total = len(group)
    correct = int(group["correct"].sum())
    incorrect = total - correct

    accuracy = correct / total

    species_results.append({
        "species": species,
        "total_observations": total,
        "correct_predictions": correct,
        "incorrect_predictions": incorrect,
        "accuracy": accuracy,
        "error_rate": 1 - accuracy
    })

    print("Species:", species)
    print("Total:", total)
    print("Correct:", correct)
    print("Incorrect:", incorrect)
    print("Accuracy:", round(accuracy, 4))
    print()

species_df = pd.DataFrame(species_results)

species_df.to_csv(
    OUTPUT_DIR / "species_error_analysis.csv",
    index=False
)


# ==========================================================
# 5. MISCLASSIFICATION PATTERNS
# ==========================================================

print("\n========== MISCLASSIFICATION PATTERNS ==========\n")

errors = df[df["error"]].copy()

if not errors.empty:

    error_patterns = (
        errors.groupby([
            "actual_species",
            "predicted_species"
        ])
        .size()
        .reset_index(name="error_count")
        .sort_values("error_count", ascending=False)
    )

    print(error_patterns.to_string(index=False))

else:

    error_patterns = pd.DataFrame(
        columns=[
            "actual_species",
            "predicted_species",
            "error_count"
        ]
    )

    print("No misclassifications found.")

error_patterns.to_csv(
    OUTPUT_DIR / "misclassification_patterns.csv",
    index=False
)


# ==========================================================
# 6. CLASSIFICATION REPORT
# ==========================================================

print("\n========== CLASSIFICATION REPORT ==========\n")

labels = sorted(
    set(df["actual_species"])
    | set(df["predicted_species"])
)

report = classification_report(
    df["actual_species"],
    df["predicted_species"],
    labels=labels,
    zero_division=0
)

print(report)

(
    OUTPUT_DIR / "classification_report.txt"
).write_text(report, encoding="utf-8")


# ==========================================================
# 7. CONFUSION MATRIX
# ==========================================================

cm = confusion_matrix(
    df["actual_species"],
    df["predicted_species"],
    labels=labels
)

fig, ax = plt.subplots(figsize=(9, 7))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45,
    values_format="d"
)

ax.set_title("Bluefin Spatial Validation Confusion Matrix")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "spatial_confusion_matrix.png",
    dpi=300
)

plt.close()


# ==========================================================
# 8. FOLD ACCURACY GRAPH
# ==========================================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    fold_df["fold"].astype(str),
    fold_df["accuracy"]
)

ax.set_title("Spatial Validation Accuracy by Fold")
ax.set_xlabel("Spatial Fold")
ax.set_ylabel("Accuracy")
ax.set_ylim(0, 1)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "fold_accuracy.png",
    dpi=300
)

plt.close()


# ==========================================================
# 9. SPECIES ERROR GRAPH
# ==========================================================

fig, ax = plt.subplots(figsize=(10, 5))

ax.bar(
    species_df["species"],
    species_df["error_rate"]
)

ax.set_title("Species-wise Spatial Error Rate")
ax.set_xlabel("Species")
ax.set_ylabel("Error Rate")
ax.set_ylim(0, 1)

plt.xticks(rotation=25, ha="right")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "species_error_rate.png",
    dpi=300
)

plt.close()


# ==========================================================
# 10. GENERATE SUMMARY
# ==========================================================

summary = []

summary.append("BLUEFIN SPATIAL ERROR ANALYSIS")
summary.append("=" * 60)

summary.append(f"Total predictions: {len(df)}")
summary.append(
    f"Correct predictions: {int(df['correct'].sum())}"
)
summary.append(
    f"Incorrect predictions: {int(df['error'].sum())}"
)

summary.append(
    f"Overall accuracy: {df['correct'].mean():.4f}"
)

summary.append("\nFOLD-WISE RESULTS")
summary.append(fold_df.to_string(index=False))

summary.append("\nSPECIES-WISE RESULTS")
summary.append(species_df.to_string(index=False))

summary.append("\nMISCLASSIFICATION PATTERNS")
summary.append(error_patterns.to_string(index=False))

summary.append("\nCLASSIFICATION REPORT")
summary.append(report)

summary_file = OUTPUT_DIR / "spatial_error_summary.txt"

summary_file.write_text(
    "\n".join(summary),
    encoding="utf-8"
)


# ==========================================================
# 11. COMPLETION
# ==========================================================

print("\n========== ANALYSIS COMPLETED ==========")

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.iterdir()):
    print(file.name)

print("\n========== BLUEFIN ERROR ANALYSIS COMPLETE ==========")