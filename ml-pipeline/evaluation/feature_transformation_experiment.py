from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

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

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "sea_surface_temperature",
    "chlorophyll_a"
]

TARGET = "scientific_name"

N_SPLITS = 5
RANDOM_STATE = 42


# ==========================================================
# 2. LOAD DATA
# ==========================================================

print("\n========== FEATURE TRANSFORMATION EXPERIMENT ==========\n")

if not DATA_FILE.exists():
    raise FileNotFoundError(DATA_FILE)

df = pd.read_csv(DATA_FILE)

required_columns = FEATURES + [
    TARGET,
    "latitude",
    "longitude"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=required_columns).copy()

df = df.reset_index(drop=True)

X_raw = df[FEATURES].astype(float)

y = df[TARGET].astype(str)

print("Valid observations:", len(df))

print("\nSpecies distribution:")
print(y.value_counts())

print("\nEnvironmental features:")
print(FEATURES)


# ==========================================================
# 3. CREATE GEOGRAPHIC GROUPS
# ==========================================================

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

group_counts = (
    df.groupby(TARGET)["spatial_group"]
    .nunique()
)

print("\nGeographic groups per species:")
print(group_counts)

if group_counts.min() < N_SPLITS:
    raise ValueError(
        "Not enough geographic groups per species for "
        "5-fold stratified group validation."
    )


# ==========================================================
# 4. CREATE IDENTICAL SPATIAL FOLDS
# ==========================================================

print("\n========== GENERATING SPATIAL FOLDS ==========\n")

cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

# Generate folds once and reuse them for every experiment.
folds = list(
    cv.split(X_raw, y, groups)
)

for fold_number, (train_idx, test_idx) in enumerate(folds, 1):

    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    assert train_groups.isdisjoint(test_groups)

    print(
        f"Fold {fold_number}: "
        f"Train={len(train_idx)}, "
        f"Test={len(test_idx)}, "
        f"Train groups={len(train_groups)}, "
        f"Test groups={len(test_groups)}"
    )


# ==========================================================
# 5. DEFINE FEATURE TRANSFORMATIONS
# ==========================================================

print("\n========== FEATURE EXPERIMENTS ==========\n")

# Experiment 1: Original raw environmental features.
X_variants = {
    "Raw Features": X_raw.copy()
}

# Experiment 2: Log transformation of chlorophyll-a.
X_log = X_raw.copy()

if (X_log["chlorophyll_a"] < 0).any():
    raise ValueError(
        "Negative chlorophyll values found. "
        "Cannot safely apply log1p."
    )

X_log["chlorophyll_a"] = np.log1p(
    X_log["chlorophyll_a"]
)

X_variants["Log Chlorophyll"] = X_log

# Experiment 3: Standardization.
# StandardScaler is fitted separately inside every training fold.
X_variants["Standardized Features"] = X_raw.copy()


# ==========================================================
# 6. MODEL CONFIGURATION
# ==========================================================

def create_model(use_scaler=False):

    steps = []

    if use_scaler:
        steps.append(
            ("scaler", StandardScaler())
        )

    steps.append(
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=5,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )
    )

    return Pipeline(steps)


# ==========================================================
# 7. RUN SPATIAL VALIDATION
# ==========================================================

print("\n========== RUNNING EXPERIMENTS ==========\n")

all_fold_results = []

all_predictions = []

class_labels = sorted(y.unique())

for experiment_name, X_experiment in X_variants.items():

    print("\nExperiment:", experiment_name)

    use_scaler = (
        experiment_name == "Standardized Features"
    )

    for fold_number, (train_idx, test_idx) in enumerate(
        folds, 1
    ):

        X_train = X_experiment.iloc[train_idx]
        X_test = X_experiment.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        model = create_model(use_scaler=use_scaler)

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        balanced_accuracy = balanced_accuracy_score(
            y_test,
            predictions
        )

        macro_f1 = f1_score(
            y_test,
            predictions,
            labels=class_labels,
            average="macro",
            zero_division=0
        )

        all_fold_results.append({
            "experiment": experiment_name,
            "fold": fold_number,
            "observations": len(test_idx),
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "macro_f1": macro_f1
        })

        for actual, predicted in zip(
            y_test,
            predictions
        ):

            all_predictions.append({
                "experiment": experiment_name,
                "fold": fold_number,
                "actual_species": actual,
                "predicted_species": predicted,
                "correct": actual == predicted
            })

        print(
            f"Fold {fold_number}: "
            f"Accuracy={accuracy:.4f}, "
            f"Balanced Accuracy={balanced_accuracy:.4f}, "
            f"Macro F1={macro_f1:.4f}"
        )


# ==========================================================
# 8. SAVE FOLD RESULTS
# ==========================================================

fold_df = pd.DataFrame(all_fold_results)

fold_file = OUTPUT_DIR / "transformation_fold_results.csv"

fold_df.to_csv(
    fold_file,
    index=False
)


# ==========================================================
# 9. GENERATE COMPARISON SUMMARY
# ==========================================================

print("\n========== EXPERIMENT COMPARISON ==========\n")

summary_df = (
    fold_df.groupby("experiment")
    .agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),

        balanced_accuracy_mean=(
            "balanced_accuracy", "mean"
        ),

        balanced_accuracy_std=(
            "balanced_accuracy", "std"
        ),

        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std")
    )
    .reset_index()
)

summary_df = summary_df.sort_values(
    "macro_f1_mean",
    ascending=False
)

summary_file = OUTPUT_DIR / "transformation_comparison.csv"

summary_df.to_csv(
    summary_file,
    index=False
)

print(summary_df.to_string(index=False))


# ==========================================================
# 10. SAVE PREDICTIONS
# ==========================================================

prediction_df = pd.DataFrame(all_predictions)

prediction_file = (
    OUTPUT_DIR / "transformation_predictions.csv"
)

prediction_df.to_csv(
    prediction_file,
    index=False
)


# ==========================================================
# 11. IDENTIFY BEST EXPERIMENT
# ==========================================================

best_result = summary_df.iloc[0]

print("\n========== BEST FEATURE REPRESENTATION ==========\n")

print("Best experiment:", best_result["experiment"])

print(
    "Mean Macro F1:",
    round(best_result["macro_f1_mean"], 4)
)

print(
    "Mean Accuracy:",
    round(best_result["accuracy_mean"], 4)
)


# ==========================================================
# 12. SAVE RESEARCH SUMMARY
# ==========================================================

report = []

report.append("BLUEFIN FEATURE TRANSFORMATION EXPERIMENT")
report.append("=" * 65)

report.append(f"\nTotal observations: {len(df)}")
report.append(f"Geographic groups: {groups.nunique()}")
report.append(f"Validation folds: {N_SPLITS}")

report.append("\nSpecies distribution:")
report.append(y.value_counts().to_string())

report.append("\nFeature transformation comparison:")
report.append(summary_df.to_string(index=False))

report.append("\nBest experiment:")
report.append(str(best_result["experiment"]))

report.append(
    f"Best mean macro F1: {best_result['macro_f1_mean']:.4f}"
)

report.append("\nIMPORTANT LIMITATIONS:")

report.append("""
1. The experiment uses only three observed fish species.

2. The dataset contains presence-only observations.

3. Geographic generalization is evaluated using grouped folds.

4. The minority species has only 11 observations.

5. Feature transformations cannot replace additional environmental data.

6. Standardization generally does not change Random Forest tree
   splits because tree models are largely insensitive to monotonic
   feature scaling.

7. The best result is exploratory and requires further validation.
""")

report_file = OUTPUT_DIR / "feature_transformation_report.txt"

report_file.write_text(
    "\n".join(report),
    encoding="utf-8"
)


# ==========================================================
# 13. COMPLETION
# ==========================================================

print("\n========== EXPERIMENT COMPLETED ==========")

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.iterdir()):
    print(file.name)

print("\n========== BLUEFIN FEATURE EXPERIMENT COMPLETE ==========")