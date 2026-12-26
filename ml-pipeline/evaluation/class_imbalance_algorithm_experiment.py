
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)


# ============================================================
# CONFIGURATION
# ============================================================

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
    / "class_imbalance_algorithm"
)

TARGET = "scientific_name"

FEATURES = [
    "sea_surface_temperature",
    "chlorophyll_a"
]

N_SPLITS = 5
RANDOM_STATE = 42


# ============================================================
# LOAD DATASET
# ============================================================

print("\n========== CLASS IMBALANCE AND ALGORITHM EXPERIMENT ==========\n")

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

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
    raise ValueError(f"Missing columns: {missing_columns}")

df = df.dropna(subset=required_columns).copy()
df = df.reset_index(drop=True)

print("Valid observations:", len(df))

print("\nSpecies distribution:")
print(df[TARGET].value_counts())

X = df[FEATURES]
y = df[TARGET]

CLASSES = sorted(y.unique())

print("\nSpecies labels:")
for index, species in enumerate(CLASSES):
    print(index, species)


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
    df.groupby(TARGET)["spatial_group"].nunique()
)


# ============================================================
# GENERATE SPATIAL FOLDS
# ============================================================

print("\n========== GENERATING SPATIAL FOLDS ==========\n")

cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

folds = list(
    cv.split(X, y, groups)
)

for fold_number, (train_idx, test_idx) in enumerate(
    folds,
    start=1
):

    train_species = set(y.iloc[train_idx])
    test_species = set(y.iloc[test_idx])

    print(
        f"Fold {fold_number}: "
        f"Train={len(train_idx)}, "
        f"Test={len(test_idx)}, "
        f"Train groups={groups.iloc[train_idx].nunique()}, "
        f"Test groups={groups.iloc[test_idx].nunique()}"
    )

    missing_test = set(CLASSES) - test_species

    if missing_test:
        print("  Missing test species:", sorted(missing_test))


# ============================================================
# DEFINE CLASSIFIERS
# ============================================================

print("\n========== DEFINING CLASSIFIERS ==========\n")

models = {

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=200,
        max_depth=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced"
        ))
    ]),

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ]),

    "Dummy Classifier": DummyClassifier(
        strategy="most_frequent"
    )
}


# ============================================================
# EXPERIMENT EXECUTION
# ============================================================

fold_results = []
prediction_results = []

all_model_predictions = {}

print("\n========== RUNNING MODEL EXPERIMENTS ==========\n")

for model_name, model in models.items():

    print(f"\nExperiment: {model_name}")

    model_predictions = np.empty(
        len(df),
        dtype=object
    )

    model_fold_scores = []

    for fold_number, (train_idx, test_idx) in enumerate(
        folds,
        start=1
    ):

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        model.fit(
            X_train,
            y_train
        )

        predictions = model.predict(X_test)

        model_predictions[test_idx] = predictions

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
            labels=CLASSES,
            average="macro",
            zero_division=0
        )

        model_fold_scores.append({
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "macro_f1": macro_f1
        })

        fold_results.append({
            "model": model_name,
            "fold": fold_number,
            "train_size": len(train_idx),
            "test_size": len(test_idx),
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "macro_f1": macro_f1
        })

        for actual, predicted in zip(
            y_test,
            predictions
        ):

            prediction_results.append({
                "model": model_name,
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

    all_model_predictions[model_name] = model_predictions


# ============================================================
# FOLD-LEVEL COMPARISON
# ============================================================

print("\n========== FOLD-LEVEL MODEL COMPARISON ==========\n")

fold_df = pd.DataFrame(fold_results)

comparison = (
    fold_df.groupby("model")
    .agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_std=("balanced_accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std")
    )
    .reset_index()
    .sort_values(
        "macro_f1_mean",
        ascending=False
    )
)

print(comparison.to_string(index=False))


# ============================================================
# POOLED OUT-OF-FOLD EVALUATION
# ============================================================

print("\n========== POOLED OUT-OF-FOLD EVALUATION ==========\n")

pooled_results = []

for model_name, predictions in all_model_predictions.items():

    accuracy = accuracy_score(
        y,
        predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y,
        predictions
    )

    macro_f1 = f1_score(
        y,
        predictions,
        labels=CLASSES,
        average="macro",
        zero_division=0
    )

    pooled_results.append({
        "model": model_name,
        "pooled_accuracy": accuracy,
        "pooled_balanced_accuracy": balanced_accuracy,
        "pooled_macro_f1": macro_f1
    })

    print(f"\nModel: {model_name}")

    print(
        classification_report(
            y,
            predictions,
            labels=CLASSES,
            zero_division=0
        )
    )

    print("Confusion Matrix:")

    print(
        confusion_matrix(
            y,
            predictions,
            labels=CLASSES
        )
    )

pooled_df = pd.DataFrame(pooled_results)

print("\nPooled comparison:")

print(
    pooled_df.sort_values(
        "pooled_macro_f1",
        ascending=False
    ).to_string(index=False)
)


# ============================================================
# SPECIES-WISE METRICS
# ============================================================

print("\n========== SPECIES-WISE PERFORMANCE ==========\n")

species_results = []

for model_name, predictions in all_model_predictions.items():

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y,
            predictions,
            labels=CLASSES,
            zero_division=0
        )
    )

    for index, species in enumerate(CLASSES):

        species_results.append({
            "model": model_name,
            "species": species,
            "precision": precision[index],
            "recall": recall[index],
            "f1_score": f1[index],
            "support": support[index]
        })

species_df = pd.DataFrame(species_results)

print(
    species_df.to_string(index=False)
)


# ============================================================
# SAVE RESULTS
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

fold_file = OUTPUT_DIR / "algorithm_fold_results.csv"

comparison_file = OUTPUT_DIR / "algorithm_comparison.csv"

pooled_file = OUTPUT_DIR / "algorithm_pooled_results.csv"

species_file = OUTPUT_DIR / "algorithm_species_performance.csv"

predictions_file = OUTPUT_DIR / "algorithm_predictions.csv"

report_file = OUTPUT_DIR / "algorithm_experiment_report.txt"


fold_df.to_csv(
    fold_file,
    index=False
)

comparison.to_csv(
    comparison_file,
    index=False
)

pooled_df.to_csv(
    pooled_file,
    index=False
)

species_df.to_csv(
    species_file,
    index=False
)

pd.DataFrame(
    prediction_results
).to_csv(
    predictions_file,
    index=False
)


# ============================================================
# GENERATE TEXT REPORT
# ============================================================

best_model = comparison.iloc[0]

with open(
    report_file,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "BLUEFIN CLASS IMBALANCE AND ALGORITHM EXPERIMENT\n"
    )

    file.write("=" * 65 + "\n\n")

    file.write(f"Valid observations: {len(df)}\n")
    file.write(f"Species count: {len(CLASSES)}\n")
    file.write(f"Geographic groups: {groups.nunique()}\n")
    file.write(f"Spatial folds: {N_SPLITS}\n\n")

    file.write("Species distribution:\n")
    file.write(df[TARGET].value_counts().to_string())
    file.write("\n\n")

    file.write("Fold-level comparison:\n")
    file.write(comparison.to_string(index=False))
    file.write("\n\n")

    file.write("Pooled out-of-fold comparison:\n")
    file.write(pooled_df.to_string(index=False))
    file.write("\n\n")

    file.write("Species-wise performance:\n")
    file.write(species_df.to_string(index=False))
    file.write("\n\n")

    file.write("Best model by mean fold Macro F1:\n")
    file.write(str(best_model["model"]) + "\n")

    file.write(
        f"Mean Macro F1: {best_model['macro_f1_mean']:.4f}\n"
    )

    file.write(
        f"Mean Accuracy: {best_model['accuracy_mean']:.4f}\n"
    )

    file.write(
        f"Mean Balanced Accuracy: "
        f"{best_model['balanced_accuracy_mean']:.4f}\n"
    )

    file.write("\nIMPORTANT LIMITATIONS:\n")

    file.write(
        "- The dataset contains only 171 complete environmental observations.\n"
    )

    file.write(
        "- Sardinella longiceps has only 11 observations.\n"
    )

    file.write(
        "- Sardine observations occur in only five geographic groups.\n"
    )

    file.write(
        "- Some spatial test folds contain no Sardine observations.\n"
    )

    file.write(
        "- The dataset contains presence-only observations.\n"
    )

    file.write(
        "- Results do not establish global habitat suitability.\n"
    )

    file.write(
        "- Pooled metrics and mean fold metrics answer different questions.\n"
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========== BEST MODEL ==========\n")

print("Best model:", best_model["model"])

print(
    "Mean Macro F1:",
    round(best_model["macro_f1_mean"], 4)
)

print(
    "Mean Accuracy:",
    round(best_model["accuracy_mean"], 4)
)

print(
    "Mean Balanced Accuracy:",
    round(best_model["balanced_accuracy_mean"], 4)
)

print("\n========== GENERATED FILES ==========\n")

for path in [
    fold_file,
    comparison_file,
    pooled_file,
    species_file,
    predictions_file,
    report_file
]:

    print(path)

print("\n========== EXPERIMENT COMPLETED ==========\n")
