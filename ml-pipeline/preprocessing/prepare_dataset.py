import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db_connection import engine

OUTPUT_DIR = PROJECT_ROOT / "ml-pipeline" / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "bluefin_ml_dataset.csv"


# ==========================================
# EXTRACT FISH + ENVIRONMENTAL DATA
# ==========================================

QUERY = text("""
SELECT
    fo.id AS observation_id,

    fs.common_name,
    fs.scientific_name,

    fo.latitude,
    fo.longitude,
    fo.observation_date,
    fo.depth_m,

    MAX(em.value) FILTER (
        WHERE em.parameter = 'SST'
    ) AS sea_surface_temperature,

    MAX(em.value) FILTER (
        WHERE em.parameter = 'CHLOROPHYLL_A'
    ) AS chlorophyll_a,

    MAX(em.measurement_date) FILTER (
        WHERE em.parameter = 'SST'
    ) AS sst_measurement_date,

    MAX(em.measurement_date) FILTER (
        WHERE em.parameter = 'CHLOROPHYLL_A'
    ) AS chlorophyll_measurement_date

FROM fish_observations fo

JOIN fish_species fs
    ON fs.id = fo.species_id

LEFT JOIN environmental_measurements em
    ON em.fish_observation_id = fo.id

GROUP BY
    fo.id,
    fs.common_name,
    fs.scientific_name,
    fo.latitude,
    fo.longitude,
    fo.observation_date,
    fo.depth_m

ORDER BY fo.observation_date;
""")


# ==========================================
# MAIN
# ==========================================

def main():

    print("\n========== BLUEFIN ML DATA PREPARATION ==========\n")

    with engine.connect() as connection:
        df = pd.read_sql(QUERY, connection)

    print("Total extracted observations:", len(df))

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nSpecies distribution:")
    print(df["common_name"].value_counts())

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nDataset saved successfully!")
    print("Location:", OUTPUT_FILE)

    print("\nDataset shape:", df.shape)

    print("\n===============================================")


if __name__ == "__main__":
    main()