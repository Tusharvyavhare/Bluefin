from pathlib import Path

import numpy as np
import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "ml-pipeline" / "data" / "bluefin_ml_dataset.csv"

OUTPUT_FILE = (
    ROOT / "ml-pipeline" / "data" /
    "bluefin_environmental_preprocessed.csv"
)


# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(INPUT_FILE)

print("\n========== ENVIRONMENTAL PREPROCESSING ==========\n")

# ==========================================
# SELECT COMPLETE ENVIRONMENTAL RECORDS
# ==========================================

features = [
    "sea_surface_temperature",
    "chlorophyll_a"
]

df_clean = df.dropna(subset=features).copy()

print("Original observations:", len(df))
print("Complete environmental observations:", len(df_clean))

# ==========================================
# CHECK INVALID VALUES
# ==========================================

df_clean = df_clean[
    (df_clean["sea_surface_temperature"] >= -2) &
    (df_clean["sea_surface_temperature"] <= 40) &
    (df_clean["chlorophyll_a"] > 0)
].copy()

print("After basic physical-range checks:", len(df_clean))

# ==========================================
# TRANSFORM CHLOROPHYLL
# ==========================================

df_clean["log_chlorophyll_a"] = np.log1p(
    df_clean["chlorophyll_a"]
)

# ==========================================
# STANDARDIZE ENVIRONMENTAL FEATURES
# ==========================================

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

scaled = scaler.fit_transform(
    df_clean[
        [
            "sea_surface_temperature",
            "log_chlorophyll_a"
        ]
    ]
)

df_clean["sst_scaled"] = scaled[:, 0]
df_clean["chlorophyll_scaled"] = scaled[:, 1]

# ==========================================
# SAVE
# ==========================================

df_clean.to_csv(OUTPUT_FILE, index=False)

print("\nSpecies distribution:")
print(df_clean["scientific_name"].value_counts())

print("\nSaved:", OUTPUT_FILE)

print("\n===============================================")