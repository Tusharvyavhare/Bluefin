
from pathlib import Path

import pandas as pd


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

OUTPUT_FILE = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "bluefin_species_training_dataset.csv"
)


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\n========== SPECIES TRAINING DATA PREPARATION ==========\n")

df = pd.read_csv(INPUT_FILE)

print("Original dataset:", df.shape)


# ==========================================
# 3. SELECT FEATURES
# ==========================================

features = [
    "sea_surface_temperature",
    "chlorophyll_a",
]

target = "scientific_name"

training_df = df[features + [target]].copy()


# ==========================================
# 4. DATA VALIDATION
# ==========================================

training_df = training_df.dropna()

training_df = training_df[
    training_df["sea_surface_temperature"].between(-2, 40)
    & (training_df["chlorophyll_a"] > 0)
]

print("\nValid training observations:", len(training_df))

print("\nSpecies distribution:")
print(training_df[target].value_counts())


# ==========================================
# 5. CHECK MINIMUM SAMPLE SIZE
# ==========================================

class_counts = training_df[target].value_counts()

if class_counts.min() < 5:
    raise ValueError(
        "Insufficient observations for reliable stratified modelling."
    )


# ==========================================
# 6. SAVE TRAINING DATASET
# ==========================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

training_df.to_csv(OUTPUT_FILE, index=False)

print("\nFeatures:", features)
print("Target:", target)

print("\nDataset saved:", OUTPUT_FILE)

print("\n========== PREPARATION COMPLETED ==========\n")
