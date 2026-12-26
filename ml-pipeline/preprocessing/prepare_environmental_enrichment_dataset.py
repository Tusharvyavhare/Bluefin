
import importlib
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / "ml-pipeline" / "data"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_database_engine():

    module = importlib.import_module(
        "backend.app.db_connection"
    )

    for obj in vars(module).values():

        if isinstance(obj, Engine):
            return obj

    raise RuntimeError(
        "SQLAlchemy engine not found."
    )


# ============================================================
# EXTRACT FISH OBSERVATIONS
# ============================================================

def extract_observations(engine):

    print("\n========== EXTRACTING FISH OBSERVATIONS ==========")

    query = text("""
        WITH environmental_coverage AS (

            SELECT

                fish_observation_id,

                MAX(
                    CASE
                        WHEN UPPER(parameter) = 'SST'
                        AND value IS NOT NULL
                        THEN 1 ELSE 0
                    END
                ) AS has_sst,

                MAX(
                    CASE
                        WHEN UPPER(parameter) = 'CHLOROPHYLL_A'
                        AND value IS NOT NULL
                        THEN 1 ELSE 0
                    END
                ) AS has_chlorophyll

            FROM environmental_measurements

            GROUP BY fish_observation_id
        )

        SELECT

            fo.id AS observation_id,

            fs.scientific_name,

            fs.common_name,

            fo.latitude,

            fo.longitude,

            fo.observation_date,

            fo.depth_m,

            COALESCE(ec.has_sst, 0) AS has_sst,

            COALESCE(
                ec.has_chlorophyll, 0
            ) AS has_chlorophyll

        FROM fish_observations fo

        LEFT JOIN fish_species fs

            ON fs.id = fo.species_id

        LEFT JOIN environmental_coverage ec

            ON ec.fish_observation_id = fo.id

        ORDER BY fo.id
    """)

    df = pd.read_sql(query, engine)

    print("Total observations:", len(df))

    return df


# ============================================================
# DATA QUALITY
# ============================================================

def prepare_dataset(df):

    print("\n========== DATA QUALITY CHECK ==========")

    df["observation_date"] = pd.to_datetime(
        df["observation_date"],
        errors="coerce",
        utc=True
    )

    df["latitude"] = pd.to_numeric(
        df["latitude"],
        errors="coerce"
    )

    df["longitude"] = pd.to_numeric(
        df["longitude"],
        errors="coerce"
    )

    df["depth_m"] = pd.to_numeric(
        df["depth_m"],
        errors="coerce"
    )

    valid_coordinates = (
        df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
    )

    df["valid_coordinates"] = (
        valid_coordinates.astype(int)
    )

    df["has_depth"] = (
        df["depth_m"].notna().astype(int)
    )

    df["has_date"] = (
        df["observation_date"].notna().astype(int)
    )

    df["needs_sst"] = (
        df["has_sst"] == 0
    ).astype(int)

    df["needs_chlorophyll"] = (
        df["has_chlorophyll"] == 0
    ).astype(int)

    df["needs_environmental_data"] = (
        (df["needs_sst"] == 1)
        | (df["needs_chlorophyll"] == 1)
    ).astype(int)

    df["complete_environmental_data"] = (
        (df["has_sst"] == 1)
        & (df["has_chlorophyll"] == 1)
    ).astype(int)

    print("Valid coordinates:",
          int(df["valid_coordinates"].sum()))

    print("Available dates:",
          int(df["has_date"].sum()))

    print("Available depth:",
          int(df["has_depth"].sum()))

    print("Observations needing environmental data:",
          int(df["needs_environmental_data"].sum()))

    print("Observations with both environmental features:",
          int(df["complete_environmental_data"].sum()))

    return df


# ============================================================
# SAVE DATASETS
# ============================================================

def save_datasets(df):

    print("\n========== SAVING DATASETS ==========")

    all_file = (
        OUTPUT_DIR
        / "bluefin_all_observations_for_enrichment.csv"
    )

    target_file = (
        OUTPUT_DIR
        / "bluefin_environmental_enrichment_targets.csv"
    )

    # All observations
    df.to_csv(
        all_file,
        index=False
    )

    # Observations requiring at least one environmental feature
    targets = df[
        (df["needs_environmental_data"] == 1)
        & (df["valid_coordinates"] == 1)
        & (df["has_date"] == 1)
    ].copy()

    targets.to_csv(
        target_file,
        index=False
    )

    print("All observations:", len(df))

    print("Enrichment targets with valid coordinates and dates:",
          len(targets))

    print("\nSaved files:")

    print(all_file)

    print(target_file)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 65)
    print("BLUEFIN ENVIRONMENTAL ENRICHMENT DATASET PREPARATION")
    print("=" * 65)

    engine = get_database_engine()

    df = extract_observations(engine)

    df = prepare_dataset(df)

    save_datasets(df)

    print("\n========== PROCESS COMPLETED ==========")


if __name__ == "__main__":

    main()
