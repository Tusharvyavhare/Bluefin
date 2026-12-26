import math
import uuid
import sys

from pathlib import Path
from datetime import datetime

import pandas as pd

from sqlalchemy import text


# ============================================================
# ADD PROJECT ROOT TO PYTHON IMPORT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# DATABASE CONNECTION
# ============================================================

from backend.app.db_connection import engine

INPUT_FILE = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "environmental_enrichment"
    / "copernicus_chlorophyll_production_enriched.csv"
)

# SAFETY:
# First execution is a dry run.
# Change to False only after checking the dry-run results.

DRY_RUN = False

PARAMETER = "CHLOROPHYLL_A"
SOURCE = "Copernicus Marine"

DEFAULT_DATASET = (
    "cmems_obs-oc_glo_bgc-plankton_my_l4-gapfree-multi-4km_P1D"
)

DEFAULT_UNIT = "mg m-3"

# Copernicus dataset spatial resolution in kilometres.
GRID_RESOLUTION_KM = 4.0


# ============================================================
# SQL QUERIES
# ============================================================

INSERT_SQL = text("""
    INSERT INTO environmental_measurements (
        fish_observation_id,
        parameter,
        value,
        unit,
        measurement_date,
        latitude,
        longitude,
        source,
        dataset,
        grid_resolution,
        quality_flag,
        fetched_at
    )
    VALUES (
        CAST(:observation_id AS UUID),
        :parameter,
        :value,
        :unit,
        :measurement_date,
        :latitude,
        :longitude,
        :source,
        :dataset,
        :grid_resolution,
        :quality_flag,
        :fetched_at
    )

    ON CONFLICT ON CONSTRAINT unique_environmental_measurement

    DO UPDATE SET
        value = EXCLUDED.value,
        unit = EXCLUDED.unit,
        measurement_date = EXCLUDED.measurement_date,
        latitude = EXCLUDED.latitude,
        longitude = EXCLUDED.longitude,
        dataset = EXCLUDED.dataset,
        grid_resolution = EXCLUDED.grid_resolution,
        quality_flag = EXCLUDED.quality_flag,
        fetched_at = EXCLUDED.fetched_at

    WHERE environmental_measurements.value IS NULL
      AND EXCLUDED.value IS NOT NULL

    RETURNING (xmax = 0) AS was_inserted
""")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_section(title):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def get_database_counts(connection):

    result = connection.execute(text("""
        SELECT
            parameter,
            source,
            COUNT(*) AS total_records,
            COUNT(value) AS valid_records,
            COUNT(*) FILTER (
                WHERE value IS NULL
            ) AS unavailable_records
        FROM environmental_measurements
        GROUP BY parameter, source
        ORDER BY parameter, source
    """))

    return result.fetchall()


def load_csv():

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Environmental CSV not found:\n{INPUT_FILE}"
        )

    print("Loading:", INPUT_FILE)

    df = pd.read_csv(
        INPUT_FILE,
        dtype={"observation_id": "string"}
    )

    required_columns = [
        "observation_id",
        "latitude",
        "longitude",
        "observation_date",
        "copernicus_chlorophyll_a",
        "chlorophyll_quality_flag",
        "chlorophyll_unit",
        "chlorophyll_dataset",
        "chlorophyll_dataset_version",
        "chlorophyll_fetched_at"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing CSV columns: {missing_columns}"
        )

    return df


def validate_csv(df):

    print_section("CSV VALIDATION")

    print("Total observations:", len(df))

    df["copernicus_chlorophyll_a"] = pd.to_numeric(
        df["copernicus_chlorophyll_a"],
        errors="coerce"
    )

    df["latitude"] = pd.to_numeric(
        df["latitude"],
        errors="coerce"
    )

    df["longitude"] = pd.to_numeric(
        df["longitude"],
        errors="coerce"
    )

    df["observation_date"] = pd.to_datetime(
        df["observation_date"],
        errors="coerce"
    )

    flags = (
        df["chlorophyll_quality_flag"]
        .fillna("")
        .astype(str)
        .str.upper()
    )

    valid_mask = (
        (flags == "VALID")
        & df["copernicus_chlorophyll_a"].notna()
        & df["latitude"].notna()
        & df["longitude"].notna()
        & df["observation_date"].notna()
    )

    valid_mask &= (
        df["copernicus_chlorophyll_a"] >= 0
    )

    valid_mask &= df["latitude"].between(-90, 90)
    valid_mask &= df["longitude"].between(-180, 180)

    valid_df = df.loc[valid_mask].copy()

    print("Valid measurements:", len(valid_df))
    print("Rejected or unavailable:", len(df) - len(valid_df))

    print("\nQuality flag distribution:")

    print(
        df["chlorophyll_quality_flag"]
        .value_counts(dropna=False)
        .to_string()
    )

    print(
        "\nDuplicate observation IDs:",
        df["observation_id"].duplicated().sum()
    )

    if df["observation_id"].duplicated().any():

        raise ValueError(
            "Duplicate observation IDs found. "
            "Resolve duplicates before synchronization."
        )

    return valid_df


# ============================================================
# DATABASE SYNCHRONIZATION
# ============================================================

def synchronize_environmental_data(valid_df):

    print_section("CONNECTING TO BLUEFIN DATABASE")

    inserted = 0
    updated = 0
    skipped_existing_valid = 0
    skipped_missing_observation = 0
    invalid_records = 0

    with engine.connect() as connection:

        transaction = connection.begin()

        try:

            print("Database connected successfully.")

            print_section("BEFORE SYNCHRONIZATION")

            before_counts = get_database_counts(connection)

            for row in before_counts:
                print(row)

            # Load all available fish observation IDs.
            observation_ids = connection.execute(
                text("""
                    SELECT id
                    FROM fish_observations
                """)
            ).scalars().all()

            observation_id_set = {
                str(value)
                for value in observation_ids
            }

            print(
                "\nFish observations in database:",
                len(observation_id_set)
            )

            print_section("PROCESSING CHLOROPHYLL MEASUREMENTS")

            for index, row in valid_df.iterrows():

                observation_id = str(
                    row["observation_id"]
                ).strip()

                # Validate UUID.
                try:

                    observation_id = str(
                        uuid.UUID(observation_id)
                    )

                except (ValueError, AttributeError):

                    invalid_records += 1
                    continue

                # Check foreign-key availability.
                if observation_id not in observation_id_set:

                    skipped_missing_observation += 1
                    continue

                value = float(
                    row["copernicus_chlorophyll_a"]
                )

                if not math.isfinite(value) or value < 0:

                    invalid_records += 1
                    continue

                latitude = float(row["latitude"])
                longitude = float(row["longitude"])

                if (
                    not math.isfinite(latitude)
                    or not math.isfinite(longitude)
                    or not -90 <= latitude <= 90
                    or not -180 <= longitude <= 180
                ):

                    invalid_records += 1
                    continue

                measurement_date = (
                    row["observation_date"].date()
                )

                dataset = row["chlorophyll_dataset"]

                if pd.isna(dataset) or not str(dataset).strip():

                    dataset = DEFAULT_DATASET

                unit = row["chlorophyll_unit"]

                if pd.isna(unit) or not str(unit).strip():

                    unit = DEFAULT_UNIT

                fetched_at = pd.to_datetime(
                    row["chlorophyll_fetched_at"],
                    errors="coerce"
                )

                # Some cached production values do not have
                # an extraction timestamp. In that case,
                # record the synchronization timestamp.
                if pd.isna(fetched_at):

                    fetched_at = datetime.now()

                else:

                    fetched_at = fetched_at.to_pydatetime()

                parameters = {

                    "observation_id": observation_id,

                    "parameter": PARAMETER,

                    "value": value,

                    "unit": str(unit),

                    "measurement_date": measurement_date,

                    "latitude": latitude,

                    "longitude": longitude,

                    "source": SOURCE,

                    "dataset": str(dataset),

                    "grid_resolution": GRID_RESOLUTION_KM,

                    "quality_flag": "available",

                    "fetched_at": fetched_at
                }

                result = connection.execute(
                    INSERT_SQL,
                    parameters
                )

                returned = result.fetchone()

                if returned is None:

                    # Existing valid measurement was preserved.
                    skipped_existing_valid += 1

                elif returned[0]:

                    inserted += 1

                else:

                    # Existing NULL measurement was updated.
                    updated += 1

                if (inserted + updated + skipped_existing_valid) % 100 == 0:

                    print(
                        "Processed:",
                        inserted + updated + skipped_existing_valid,
                        "/",
                        len(valid_df)
                    )

            print_section("SYNCHRONIZATION SUMMARY")

            print("Valid CSV measurements:", len(valid_df))

            print("New records inserted:", inserted)

            print("Existing unavailable records updated:", updated)

            print(
                "Existing valid records preserved:",
                skipped_existing_valid
            )

            print(
                "Missing fish observations:",
                skipped_missing_observation
            )

            print("Invalid records:", invalid_records)

            if DRY_RUN:

                transaction.rollback()

                print("\nDRY RUN ENABLED.")
                print("All database changes have been rolled back.")
                print("No permanent records were changed.")

            else:

                transaction.commit()

                print("\nDATABASE TRANSACTION COMMITTED.")

        except Exception:

            transaction.rollback()

            print("\nERROR: Transaction rolled back.")

            raise

        finally:

            connection.close()

    return {
        "inserted": inserted,
        "updated": updated,
        "preserved": skipped_existing_valid,
        "missing_observation": skipped_missing_observation,
        "invalid": invalid_records
    }


# ============================================================
# FINAL DATABASE REPORT
# ============================================================

def show_final_report():

    print_section("FINAL DATABASE ENVIRONMENTAL REPORT")

    with engine.connect() as connection:

        counts = get_database_counts(connection)

        for row in counts:

            print(
                f"Parameter: {row[0]}\n"
                f"Source: {row[1]}\n"
                f"Total records: {row[2]}\n"
                f"Valid records: {row[3]}\n"
                f"Unavailable records: {row[4]}\n"
            )

        total = connection.execute(text("""
            SELECT COUNT(*)
            FROM environmental_measurements
        """)).scalar()

        print("Total environmental measurements:", total)


# ============================================================
# MAIN
# ============================================================

def main():

    print_section("BLUEFIN ENVIRONMENTAL DATABASE SYNCHRONIZATION")

    print("Dry run:", DRY_RUN)

    print("Target parameter:", PARAMETER)

    print("Target source:", SOURCE)

    df = load_csv()

    valid_df = validate_csv(df)

    results = synchronize_environmental_data(valid_df)

    show_final_report()

    print_section("COMPLETED")

    if DRY_RUN:

        print("Review the dry-run results.")

        print("If correct, set DRY_RUN = False and run again.")

    else:

        print("Environmental data synchronization successful.")

    print("\nRESULTS:", results)


if __name__ == "__main__":

    main()