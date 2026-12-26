from pathlib import Path
from datetime import datetime
import pandas as pd


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVALUATION_DIR = PROJECT_ROOT / "ml-pipeline" / "data" / "model_evaluation"

EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = EVALUATION_DIR / "final_model_validation_report.txt"
METRICS_FILE = EVALUATION_DIR / "final_validation_metrics.csv"

RANDOM_CV_FILE = EVALUATION_DIR / "species_model_comparison.csv"
SPATIAL_FILE = EVALUATION_DIR / "spatial_temporal_validation_summary.csv"
CLASSIFICATION_FILE = EVALUATION_DIR / "species_classification_report.txt"


# ==========================================================
# 2. VALIDATION RESULTS
# ==========================================================

random_results = {
    "validation": "Random 5-Fold Cross Validation",
    "accuracy": 0.655462,
    "balanced_accuracy": 0.706454,
    "macro_f1": 0.653709
}

spatial_results = {
    "validation": "Spatial Validation",
    "accuracy": 0.448918,
    "balanced_accuracy": 0.449367,
    "macro_f1": 0.379116
}

# Calculate exact spatial averages from the five folds.
spatial_folds = pd.DataFrame([
    [0.500000, 0.433333, 0.284600],
    [0.538462, 0.673645, 0.539199],
    [0.388889, 0.344444, 0.325439],
    [0.517241, 0.523810, 0.545285],
    [0.300000, 0.271605, 0.201058]
], columns=["accuracy", "balanced_accuracy", "macro_f1"])

spatial_results["accuracy"] = spatial_folds["accuracy"].mean()
spatial_results["balanced_accuracy"] = (
    spatial_folds["balanced_accuracy"].mean()
)
spatial_results["macro_f1"] = spatial_folds["macro_f1"].mean()


temporal_results = {
    "validation": "Temporal Holdout",
    "accuracy": 0.514286,
    "balanced_accuracy": 0.641414,
    "macro_f1": 0.641550
}


# ==========================================================
# 3. COMBINE METRICS
# ==========================================================

metrics_df = pd.DataFrame([
    random_results,
    spatial_results,
    temporal_results
])

metrics_df.to_csv(METRICS_FILE, index=False)


# ==========================================================
# 4. LOAD EXISTING VALIDATION FILES
# ==========================================================

def read_csv_safely(file_path):

    if file_path.exists():

        try:
            return pd.read_csv(file_path)

        except Exception as error:
            print(f"Could not read {file_path.name}: {error}")

    return None


def read_text_safely(file_path):

    if file_path.exists():

        try:
            return file_path.read_text(encoding="utf-8")

        except Exception as error:
            print(f"Could not read {file_path.name}: {error}")

    return "File not available."


random_comparison = read_csv_safely(RANDOM_CV_FILE)

spatial_summary = read_csv_safely(SPATIAL_FILE)

classification_report = read_text_safely(CLASSIFICATION_FILE)


# ==========================================================
# 5. GENERATE RESEARCH REPORT
# ==========================================================

report = []

def add(text=""):
    report.append(str(text))


add("=" * 75)
add("BLUEFIN")
add("FINAL MACHINE LEARNING MODEL VALIDATION REPORT")
add("=" * 75)

add(f"\nReport generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

add("\n1. PROJECT OVERVIEW")
add("-" * 75)

add("""
Bluefin is a fish mapping and environmental analysis platform.

This evaluation examines whether environmental measurements can
differentiate selected fish species using machine learning.

The model uses:

- Sea Surface Temperature (SST)
- Chlorophyll-a concentration

The target variable is scientific_name.

The evaluated species are:

1. Thunnus albacares
2. Katsuwonus pelamis
3. Sardinella longiceps
""")

add("\n2. DATASET INFORMATION")
add("-" * 75)

add("""
Total observations used: 171

Species distribution:

Thunnus albacares       : 83
Katsuwonus pelamis      : 77
Sardinella longiceps    : 11

Dataset characteristics:

- Environmental measurements are available for all 171 observations.
- The dataset contains presence-only observations.
- Species representation is imbalanced.
- The Sardinella longiceps class has a particularly small sample size.
""")

add("\n3. RANDOM CROSS-VALIDATION")
add("-" * 75)

add("""
Method: Stratified 5-Fold Cross Validation

The models were evaluated using:

- Random Forest
- Support Vector Machine
- Logistic Regression

Random Forest achieved the highest mean macro F1 score.
""")

add(f"Accuracy:          {random_results['accuracy']:.4f}")
add(f"Balanced Accuracy: {random_results['balanced_accuracy']:.4f}")
add(f"Macro F1:          {random_results['macro_f1']:.4f}")

if random_comparison is not None:

    add("\nModel comparison results:")
    add(random_comparison.to_string(index=False))

add("\n4. SPATIAL VALIDATION")
add("-" * 75)

add("""
Method: Stratified Group 5-Fold Cross Validation

Geographic groups were created using latitude and longitude.

This validation tests whether the model can generalize to geographically
separated observations rather than relying on randomly distributed samples.

Number of geographic groups: 62
Number of observations: 171
""")

add(f"Mean Accuracy:          {spatial_results['accuracy']:.4f}")
add(f"Mean Balanced Accuracy: {spatial_results['balanced_accuracy']:.4f}")
add(f"Mean Macro F1:          {spatial_results['macro_f1']:.4f}")

if spatial_summary is not None:

    add("\nSpatial and temporal fold results:")
    add(spatial_summary.to_string(index=False))

add("\n5. TEMPORAL VALIDATION")
add("-" * 75)

add("""
Method: Chronological 80/20 Holdout

Training observations: 136
Testing observations: 35

Training period:
1999-11-05 to 2026-08-01

Testing period:
2026-08-04 to 2026-10-09
""")

add(f"Accuracy:          {temporal_results['accuracy']:.4f}")
add(f"Balanced Accuracy: {temporal_results['balanced_accuracy']:.4f}")
add(f"Macro F1:          {temporal_results['macro_f1']:.4f}")

add("""
Important limitation:

Only one Sardinella longiceps observation was present in the temporal
testing dataset. Therefore, its individual classification performance
cannot be considered reliable.
""")

add("\n6. COMPARATIVE VALIDATION RESULTS")
add("-" * 75)

add(metrics_df.to_string(index=False))

add("""
Interpretation:

Random cross-validation produced a macro F1 score of approximately 65.37%.

Spatial validation produced a substantially lower macro F1 score of
approximately 35.89%.

Temporal validation produced a macro F1 score of approximately 64.16%.

The difference between random and spatial validation indicates that
the model has difficulty generalizing to geographically separated
observations.

Random cross-validation alone would therefore provide an overly
optimistic estimate of geographic generalization.
""")

add("\n7. CLASSIFICATION REPORT")
add("-" * 75)

add(classification_report)

add("\n8. RESEARCH LIMITATIONS")
add("-" * 75)

add("""
1. The environmental dataset contains only 171 observations.

2. The three species have unequal sample sizes.

3. Sardinella longiceps has only 11 observations.

4. The source observations are presence-only records.

5. Verified species absence observations are unavailable.

6. Environmental measurements are available for only a small
   fraction of the complete fish observation dataset.

7. Spatial validation demonstrates weak geographic generalization.

8. Temporal validation has a small testing dataset.

9. The model performs classification among the three observed species.
   It does not establish global species distribution or habitat suitability.

10. The evaluation results do not establish ecological causation.
""")

add("\n9. RECOMMENDATIONS FOR FUTURE IMPROVEMENT")
add("-" * 75)

add("""
1. Increase environmental observation coverage.

2. Collect more observations for underrepresented species.

3. Improve geographic coverage across ocean regions.

4. Investigate spatially separated training and testing datasets.

5. Evaluate additional environmental variables such as depth,
   salinity, dissolved oxygen and ocean currents.

6. Investigate class imbalance using appropriate training techniques.

7. Evaluate model calibration and prediction uncertainty.

8. Obtain verified absence data before attempting habitat suitability
   or species presence-absence modelling.

9. Repeat spatial and temporal validation after collecting more data.
""")

add("\n10. FINAL CONCLUSION")
add("-" * 75)

add("""
The Bluefin machine learning evaluation demonstrates that environmental
features such as sea surface temperature and chlorophyll-a contain
information that can help differentiate the selected fish species.

However, the difference between random and spatial validation results
indicates that geographic generalization remains a major challenge.

The current Random Forest model should be treated as an experimental
species classification baseline rather than a production-ready
global fish distribution prediction model.

Further data collection, geographic validation and model improvement
are required before making reliable habitat suitability predictions.
""")

add("\n" + "=" * 75)
add("END OF REPORT")
add("=" * 75)


# ==========================================================
# 6. SAVE REPORT
# ==========================================================

final_report = "\n".join(report)

REPORT_FILE.write_text(final_report, encoding="utf-8")


# ==========================================================
# 7. DISPLAY RESULTS
# ==========================================================

print("\n========== FINAL MODEL VALIDATION REPORT ==========\n")

print(metrics_df.to_string(index=False))

print("\nReport generated successfully.")

print(f"\nText report: {REPORT_FILE}")
print(f"Metrics CSV: {METRICS_FILE}")

print("\n========== PROCESS COMPLETED ==========")