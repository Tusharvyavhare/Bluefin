from pathlib import Path

import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "ml-pipeline" / "data" / "bluefin_ml_dataset.csv"

OUTPUT_DIR = ROOT / "ml-pipeline" / "data"

REPORT_FILE = OUTPUT_DIR / "bluefin_ml_data_quality_report.csv"


# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(INPUT_FILE)

print("\n========== BLUEFIN ML DATA ANALYSIS ==========\n")

print("Total observations:", len(df))

# ==========================================
# SPECIES ANALYSIS
# ==========================================

print("\nSPECIES DISTRIBUTION")

print(
    df["scientific_name"]
    .value_counts()
)

# ==========================================
# ENVIRONMENTAL ANALYSIS
# ==========================================

print("\nENVIRONMENTAL STATISTICS")

environmental_columns = [
    "sea_surface_temperature",
    "chlorophyll_a"
]

print(df[environmental_columns].describe())

# ==========================================
# MISSING VALUE ANALYSIS
# ==========================================

print("\nMISSING VALUE PERCENTAGE")

missing_percentage = (
    df.isnull().mean() * 100
).round(2)

print(missing_percentage)

# ==========================================
# DUPLICATE ANALYSIS
# ==========================================

print("\nDUPLICATE OBSERVATIONS")

print(
    "Duplicate IDs:",
    df["observation_id"].duplicated().sum()
)

# ==========================================
# DATA QUALITY REPORT
# ==========================================

report = pd.DataFrame({
    "column": df.columns,
    "missing_count": df.isnull().sum().values,
    "missing_percentage": missing_percentage.values,
    "data_type": df.dtypes.astype(str).values
})

report.to_csv(REPORT_FILE, index=False)

print("\nQuality report saved:", REPORT_FILE)

print("\n=============================================")