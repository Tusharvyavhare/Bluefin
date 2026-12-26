
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import h3

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "bluefin_ml_dataset.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "model_evaluation"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "models"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5

FEATURES = [
    "latitude",
    "longitude",
    "observation_month",
    "depth_m"
]

TARGET = "scientific_name"

RESOLUTIONS = [3, 4]

print("\n" + "=" * 70)
print("BLUEFIN SPATIAL SPECIES CLASSIFICATION")
print("=" * 70)


# ==========================================================
# 2. LOAD DATASET
# ==========================================================

print("\n[1/8] Loading dataset...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

print("Original observations:", len(df))

required_columns = [
    "latitude",
    "longitude",
    "observation_date",
    "depth_m",
    TARGET
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["observation_date"] = pd.to_datetime(
    df["observation_date"],
    errors="coerce",
    utc=True
)

# Extract month
df["observation_month"] = (
    df["observation_date"].dt.month
)

# Remove invalid coordinates and missing targets
df = df.dropna(
    subset=[
        "latitude",
        "longitude",
        TARGET
    ]
).copy()

df = df[
    df["latitude"].between(-90, 90)
    & df["longitude"].between(-180, 180)
].copy()

print("Valid observations:", len(df))
print("Unique species:", df[TARGET].nunique())

print("\nSpecies distribution:")
print(df[TARGET].value_counts().to_string())


# ==========================================================
# 3. FEATURE PREPARATION
# ==========================================================

print("\n[2/8] Preparing features...")

# Convert depth to numeric
df["depth_m"] = pd.to_numeric(
    df["depth_m"],
    errors="coerce"
)

# Reject physically invalid depths
df.loc[
    (df["depth_m"] < 0)
    | (df["depth_m"] > 11000),
    "depth_m"
] = np.nan

# Keep observations without a recorded month.
# Missing months will be imputed within each training fold.
X = df[FEATURES].copy()
y = df[TARGET].copy()

labels = sorted(y.unique())

print("Features:", FEATURES)
print("Classes:", len(labels))
print("Missing feature values:")
print(X.isna().sum())


# ==========================================================
# 4. DEFINE MODELS
# ==========================================================

print("\n[3/8] Configuring classification algorithms...")


def create_models():

    return {

        "RandomForest": Pipeline([

            ("imputer", SimpleImputer(
                strategy="median",
                add_indicator=True
            )),

            ("classifier", RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))

        ]),

        "ExtraTrees": Pipeline([

            ("imputer", SimpleImputer(
                strategy="median",
                add_indicator=True
            )),

            ("classifier", ExtraTreesClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))

        ]),

        "LogisticRegression": Pipeline([

            ("imputer", SimpleImputer(
                strategy="median",
                add_indicator=True
            )),

            ("scaler", StandardScaler()),

            ("classifier", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ))

        ])

    }


# ==========================================================
# 5. EVALUATION STORAGE
# ==========================================================

print("\n[4/8] Initializing evaluation...")

all_metrics = []
all_predictions = []
all_reports = []

model_summary = []


# ==========================================================
# 6. SPATIAL GROUP CROSS-VALIDATION
# ==========================================================

print("\n[5/8] Running spatial validation...")


for resolution in RESOLUTIONS:

    print("\n" + "=" * 70)
    print(f"H3 RESOLUTION {resolution}")
    print("=" * 70)

    group_column = f"h3_res_{resolution}"

    if group_column not in df.columns:

        df[group_column] = df.apply(
            lambda row: h3.latlng_to_cell(
                row["latitude"],
                row["longitude"],
                resolution
            ),
            axis=1
        )

    groups = df[group_column]

    print("Unique spatial groups:", groups.nunique())

    # Check how many geographic groups contain each species
    species_group_counts = (
        df.groupby(TARGET)[group_column].nunique()
    )

    print(
        "Minimum groups represented by a species:",
        species_group_counts.min()
    )

    eligible_species = species_group_counts[
        species_group_counts >= N_SPLITS
    ].index

    eligible_mask = y.isin(eligible_species)

    X_eval = X.loc[eligible_mask].reset_index(drop=True)
    y_eval = y.loc[eligible_mask].reset_index(drop=True)
    groups_eval = groups.loc[eligible_mask].reset_index(drop=True)

    print("Eligible observations:", len(X_eval))
    print("Eligible species:", y_eval.nunique())

    if y_eval.nunique() < 2:

        print("Insufficient species for classification.")
        continue

    # Ensure each fold has all eligible classes in training
    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    models = create_models()

    for model_name, model in models.items():

        print("\n" + "-" * 60)
        print("MODEL:", model_name)
        print("-" * 60)

        fold_metrics = []
        fold_predictions = []

        for fold, (train_idx, test_idx) in enumerate(
            cv.split(X_eval, y_eval, groups_eval),
            start=1
        ):

            X_train = X_eval.iloc[train_idx]
            X_test = X_eval.iloc[test_idx]

            y_train = y_eval.iloc[train_idx]
            y_test = y_eval.iloc[test_idx]

            # Skip folds missing any evaluation class in training
            if set(y_train.unique()) != set(y_eval.unique()):

                print(
                    f"Fold {fold}: skipped because "
                    "some classes are absent from training."
                )
                continue

            fold_model = create_models()[model_name]

            fold_model.fit(X_train, y_train)

            predictions = fold_model.predict(X_test)

            metrics = {

                "resolution": resolution,
                "model": model_name,
                "fold": fold,

                "train_observations": len(train_idx),
                "test_observations": len(test_idx),

                "accuracy": accuracy_score(
                    y_test,
                    predictions
                ),

                "balanced_accuracy": balanced_accuracy_score(
                    y_test,
                    predictions
                ),

                "macro_f1": f1_score(
                    y_test,
                    predictions,
                    labels=labels,
                    average="macro",
                    zero_division=0
                ),

                "weighted_f1": f1_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                ),

                "macro_precision": precision_score(
                    y_test,
                    predictions,
                    labels=labels,
                    average="macro",
                    zero_division=0
                ),

                "macro_recall": recall_score(
                    y_test,
                    predictions,
                    labels=labels,
                    average="macro",
                    zero_division=0
                )

            }

            fold_metrics.append(metrics)
            all_metrics.append(metrics)

            prediction_df = pd.DataFrame({

                "observation_id": (
                    df.loc[
                        eligible_mask
                    ].iloc[test_idx]["observation_id"].values
                    if "observation_id" in df.columns
                    else test_idx
                ),

                "resolution": resolution,
                "model": model_name,
                "fold": fold,

                "actual_species": y_test.values,
                "predicted_species": predictions

            })

            fold_predictions.append(prediction_df)
            all_predictions.append(prediction_df)

            print(
                f"Fold {fold}: "
                f"Accuracy={metrics['accuracy']:.4f}, "
                f"Balanced Accuracy={metrics['balanced_accuracy']:.4f}, "
                f"Macro F1={metrics['macro_f1']:.4f}"
            )

        if not fold_metrics:

            print("No valid folds for this model.")
            continue

        model_results = pd.DataFrame(fold_metrics)

        summary = {

            "resolution": resolution,
            "model": model_name,
            "valid_folds": len(model_results),

            "mean_accuracy": model_results["accuracy"].mean(),

            "mean_balanced_accuracy": (
                model_results["balanced_accuracy"].mean()
            ),

            "mean_macro_f1": (
                model_results["macro_f1"].mean()
            ),

            "mean_weighted_f1": (
                model_results["weighted_f1"].mean()
            )

        }

        model_summary.append(summary)

        print("\nMODEL SUMMARY")

        for key, value in summary.items():

            if isinstance(value, float):
                print(key, ":", round(value, 4))
            else:
                print(key, ":", value)


# ==========================================================
# 7. SAVE RESULTS
# ==========================================================

print("\n[6/8] Saving evaluation results...")

if not all_metrics:

    raise RuntimeError(
        "No valid spatial validation results were generated."
    )

metrics_df = pd.DataFrame(all_metrics)

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

summary_df = pd.DataFrame(model_summary)

metrics_df.to_csv(
    OUTPUT_DIR / "bluefin_species_spatial_fold_metrics.csv",
    index=False
)

predictions_df.to_csv(
    OUTPUT_DIR / "bluefin_species_spatial_predictions.csv",
    index=False
)

summary_df.to_csv(
    OUTPUT_DIR / "bluefin_species_spatial_model_comparison.csv",
    index=False
)


# ==========================================================
# 8. FINAL CLASSIFICATION REPORTS
# ==========================================================

print("\n[7/8] Generating classification reports...")

for (resolution, model_name), group in predictions_df.groupby(
    ["resolution", "model"]
):

    report = classification_report(
        group["actual_species"],
        group["predicted_species"],
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_file = (
        OUTPUT_DIR
        / f"classification_report_res{resolution}_{model_name}.csv"
    )

    report_df.to_csv(report_file)

    cm = confusion_matrix(
        group["actual_species"],
        group["predicted_species"],
        labels=labels
    )

    cm_df = pd.DataFrame(
        cm,
        index=labels,
        columns=labels
    )

    cm_df.to_csv(
        OUTPUT_DIR
        / f"confusion_matrix_res{resolution}_{model_name}.csv"
    )


# ==========================================================
# 9. FINAL STATUS
# ==========================================================

print("\n[8/8] FINAL MODEL COMPARISON")

print("\n")
print(
    summary_df.sort_values(
        "mean_macro_f1",
        ascending=False
    ).to_string(index=False)
)

print("\n" + "=" * 70)
print("SPATIAL SPECIES CLASSIFICATION COMPLETED")
print("=" * 70)

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.glob("bluefin_species_spatial_*")):
    print(file.name)

print("\nOutput directory:", OUTPUT_DIR)

print(
    "\nNOTE: These scores measure generalization to held-out "
    "geographic groups, not confirmed species presence "
    "at arbitrary ocean locations."
)
