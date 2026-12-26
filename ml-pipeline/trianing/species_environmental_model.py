
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "bluefin_species_training_dataset.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "model_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\n========== SPECIES ENVIRONMENTAL MODELING ==========\n")

df = pd.read_csv(INPUT_FILE)

FEATURES = [
    "sea_surface_temperature",
    "chlorophyll_a"
]

TARGET = "scientific_name"

X = df[FEATURES]
y = df[TARGET]

print("Total observations:", len(df))
print("Features:", FEATURES)
print("Species:", y.nunique())

print("\nSpecies distribution:")
print(y.value_counts())


# ==========================================
# 3. CROSS VALIDATION
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)


# ==========================================
# 4. DEFINE MODELS
# ==========================================

models = {

    "Random Forest": Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ]),

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ]),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced"
        ))
    ])
}


# ==========================================
# 5. EVALUATION
# ==========================================

scoring = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "macro_f1": "f1_macro"
}

results = []

for name, model in models.items():

    print("\nEvaluating:", name)

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
        n_jobs=-1
    )

    result = {
        "model": name,
        "accuracy_mean": scores["test_accuracy"].mean(),
        "accuracy_std": scores["test_accuracy"].std(),
        "balanced_accuracy_mean": scores["test_balanced_accuracy"].mean(),
        "balanced_accuracy_std": scores["test_balanced_accuracy"].std(),
        "macro_f1_mean": scores["test_macro_f1"].mean(),
        "macro_f1_std": scores["test_macro_f1"].std()
    }

    results.append(result)

    print("Accuracy:", round(result["accuracy_mean"], 4))
    print("Balanced Accuracy:", round(result["balanced_accuracy_mean"], 4))
    print("Macro F1:", round(result["macro_f1_mean"], 4))


# ==========================================
# 6. SAVE COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="macro_f1_mean",
    ascending=False
)

comparison_file = OUTPUT_DIR / "species_model_comparison.csv"

results_df.to_csv(
    comparison_file,
    index=False
)

print("\n========== MODEL COMPARISON ==========\n")
print(results_df.to_string(index=False))


# ==========================================
# 7. SELECT BEST BASELINE
# ==========================================

best_name = results_df.iloc[0]["model"]

print("\nBest baseline by mean macro F1:", best_name)

best_model = models[best_name]


# ==========================================
# 8. GENERATE OUT-OF-FOLD PREDICTIONS
# ==========================================

from sklearn.model_selection import cross_val_predict

oof_predictions = cross_val_predict(
    best_model,
    X,
    y,
    cv=cv,
    n_jobs=-1
)

print("\n========== OUT-OF-FOLD CLASSIFICATION REPORT ==========\n")

report = classification_report(
    y,
    oof_predictions,
    zero_division=0
)

print(report)

with open(
    OUTPUT_DIR / "species_classification_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("BLUEFIN SPECIES CLASSIFICATION REPORT\n\n")
    file.write(f"Selected baseline: {best_name}\n\n")
    file.write(report)


# ==========================================
# 9. CONFUSION MATRIX
# ==========================================

labels = sorted(y.unique())

cm = confusion_matrix(
    y,
    oof_predictions,
    labels=labels
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

fig, ax = plt.subplots(figsize=(10, 8))

display.plot(
    ax=ax,
    xticks_rotation=45,
    cmap="Blues",
    colorbar=False
)

plt.title("Bluefin Species Classification - Cross Validation")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "species_confusion_matrix.png",
    dpi=300
)

plt.close()


# ==========================================
# 10. SAVE CROSS-VALIDATION PREDICTIONS
# ==========================================

prediction_df = df.copy()

prediction_df["predicted_species"] = oof_predictions

prediction_df["correct_prediction"] = (
    prediction_df[TARGET]
    == prediction_df["predicted_species"]
)

prediction_df.to_csv(
    OUTPUT_DIR / "species_oof_predictions.csv",
    index=False
)


# ==========================================
# 11. FINAL SUMMARY
# ==========================================

print("\n========== MODELING COMPLETED ==========\n")

print("Best baseline:", best_name)

print("\nGenerated files:")

for file in [
    comparison_file,
    OUTPUT_DIR / "species_classification_report.txt",
    OUTPUT_DIR / "species_confusion_matrix.png",
    OUTPUT_DIR / "species_oof_predictions.csv"
]:

    print(file)

print("\nNote:")
print("These results measure classification within the collected")
print("presence-only observations, not global habitat prediction.")

print("\nBluefin modeling phase completed successfully.")
