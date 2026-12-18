import sys
import time
import logging
from pathlib import Path

import pandas as pd
import numpy as np
import copernicusmarine

from sqlalchemy import text

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db_connection import engine


# ==========================================
# COPERNICUS CONFIGURATION
# ==========================================

DATASET_ID = (
    "cmems_obs-oc_glo_bgc-plankton_my_l4-gapfree-multi-4km_P1D"
)

# Correct dataset ID
DATASET_ID = (
    "cmems_obs-oc_glo_bgc-plankton_my_l4-gapfree-multi-4km_P1D"
)

VARIABLE = "CHL"

PARAMETER = "CHLOROPHYLL_A"

UNIT = "mg m-3"

SOURCE = "Copernicus Marine"

GRID_RESOLUTION = 0.041667

SEARCH_WINDOW_DAYS = 3

DATASET_START_DATE = "1997-09-04"

MAX_RETRIES = 3

RETRY_DELAY = 5

REQUEST_DELAY = 1


# ==========================================
# LOGGING CONFIGURATION
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# ==========================================
# STEP 1: LOAD ELIGIBLE OBSERVATIONS
# ==========================================

def load_observations():

    print("\nLoading fish observations from PostgreSQL...")

    query = text("""
        SELECT
            id,
            species_id,
            latitude,
            longitude,
            observation_date
        FROM fish_observations
        WHERE observation_date IS NOT NULL
          AND latitude IS NOT NULL
          AND longitude IS NOT NULL
          AND (observation_date AT TIME ZONE 'UTC')::date
              >= CAST(:start_date AS date)
        ORDER BY observation_date;
    """)

    with engine.connect() as connection:

        df = pd.read_sql(
            query,
            connection,
            params={"start_date": DATASET_START_DATE}
        )

    print("Eligible observations:", len(df))

    return df


# ==========================================
# STEP 2: LOAD EXISTING RECORDS
# ==========================================

def load_existing_records():

    query = text("""
        SELECT fish_observation_id
        FROM environmental_measurements
        WHERE parameter = :parameter
          AND source = :source;
    """)

    with engine.connect() as connection:

        rows = connection.execute(
            query,
            {
                "parameter": PARAMETER,
                "source": SOURCE
            }
        ).fetchall()

    existing_ids = {
        str(row[0]) for row in rows
    }

    print("Already existing records:", len(existing_ids))

    return existing_ids


# ==========================================
# STEP 3: EXTRACT CHLOROPHYLL FROM COPERNICUS
# ==========================================

def extract_chlorophyll(observation):

    latitude = float(observation["latitude"])
    longitude = float(observation["longitude"])

    observation_date = pd.to_datetime(
        observation["observation_date"],
        utc=True
    )

    start_date = (
        observation_date -
        pd.Timedelta(days=SEARCH_WINDOW_DAYS)
    ).strftime("%Y-%m-%d")

    end_date = (
        observation_date +
        pd.Timedelta(days=SEARCH_WINDOW_DAYS)
    ).strftime("%Y-%m-%d")

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            df = copernicusmarine.read_dataframe(

                dataset_id=DATASET_ID,

                variables=[VARIABLE],

                minimum_longitude=longitude,
                maximum_longitude=longitude,

                minimum_latitude=latitude,
                maximum_latitude=latitude,

                start_datetime=start_date,
                end_datetime=end_date
            )

            if df is None or df.empty:
                return None

            # Convert index into columns
            df = df.reset_index()

            # Check required columns
            required_columns = [
                "time",
                "latitude",
                "longitude",
                VARIABLE
            ]

            missing_columns = [
                col for col in required_columns
                if col not in df.columns
            ]

            if missing_columns:

                raise ValueError(
                    f"Missing columns: {missing_columns}"
                )

            # Convert chlorophyll values to numeric
            df[VARIABLE] = pd.to_numeric(
                df[VARIABLE],
                errors="coerce"
            )

            # Remove invalid values
            df = df[
                np.isfinite(df[VARIABLE]) &
                (df[VARIABLE] >= 0)
            ].copy()

            if df.empty:
                return None

            # Convert satellite time
            df["time"] = pd.to_datetime(
                df["time"],
                utc=True
            )

            # Find nearest valid measurement date
            df["date_difference"] = (
                df["time"] - observation_date
            ).abs()

            best = df.sort_values(
                "date_difference"
            ).iloc[0]

            return {
                "value": float(best[VARIABLE]),

                "measurement_date": (
                    best["time"].date()
                ),

                "latitude": float(best["latitude"]),

                "longitude": float(best["longitude"])
            }

        except Exception as error:

            logging.warning(
                "Attempt %s/%s failed for observation %s: %s",
                attempt,
                MAX_RETRIES,
                observation["id"],
                error
            )

            if attempt < MAX_RETRIES:

                time.sleep(
                    RETRY_DELAY * attempt
                )

            else:

                raise

    return None


# ==========================================
# STEP 4: SAVE MEASUREMENT TO POSTGRESQL
# ==========================================

def save_measurement(
    observation,
    result,
    quality_flag
):

    if result is not None:

        value = result["value"]

        measurement_date = result["measurement_date"]

        latitude = result["latitude"]

        longitude = result["longitude"]

    else:

        # Do not replace missing values with zero
        value = None

        measurement_date = pd.to_datetime(
            observation["observation_date"],
            utc=True
        ).date()

        latitude = float(observation["latitude"])

        longitude = float(observation["longitude"])

    query = text("""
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

            :fish_observation_id,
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
            NOW()

        )

        ON CONFLICT (
            fish_observation_id,
            parameter,
            source
        )

        DO NOTHING;
    """)

    with engine.begin() as connection:

        connection.execute(
            query,
            {
                "fish_observation_id": str(
                    observation["id"]
                ),

                "parameter": PARAMETER,

                "value": value,

                "unit": UNIT,

                "measurement_date": measurement_date,

                "latitude": latitude,

                "longitude": longitude,

                "source": SOURCE,

                "dataset": DATASET_ID,

                "grid_resolution": GRID_RESOLUTION,

                "quality_flag": quality_flag
            }
        )


# ==========================================
# STEP 5: BATCH EXTRACTION
# ==========================================

def run_batch_extraction():

    print("\n========================================")
    print("BLUEFIN CHLOROPHYLL-A BATCH EXTRACTION")
    print("========================================")

    observations = load_observations()

    if observations.empty:

        print("No eligible observations found.")

        return

    existing_ids = load_existing_records()

    total = len(observations)

    successful = 0

    unavailable = 0

    failed = 0

    skipped = 0

    print("\nStarting extraction...\n")

    for index, observation in observations.iterrows():

        observation_id = str(observation["id"])

        if observation_id in existing_ids:

            skipped += 1

            continue

        print(
            f"\nProcessing {successful + unavailable + failed + skipped + 1}/{total}"
        )

        print("Observation ID:", observation_id)

        print(
            "Date:",
            observation["observation_date"]
        )

        print(
            "Coordinates:",
            observation["latitude"],
            observation["longitude"]
        )

        try:

            result = extract_chlorophyll(observation)

            if result is not None:

                save_measurement(
                    observation,
                    result,
                    "available"
                )

                successful += 1

                existing_ids.add(observation_id)

                print(
                    "CHL:",
                    result["value"],
                    UNIT
                )

                print(
                    "Measurement date:",
                    result["measurement_date"]
                )

                print("Status: SAVED")

            else:

                save_measurement(
                    observation,
                    None,
                    "unavailable"
                )

                unavailable += 1

                existing_ids.add(observation_id)

                print(
                    "No valid satellite measurement found."
                )

                print("Status: UNAVAILABLE")

        except Exception as error:

            failed += 1

            print("Extraction failed:", error)

            print("Status: FAILED")

            # Failed requests are NOT inserted.
            # They can be retried in the next run.

        time.sleep(REQUEST_DELAY)

        # Progress report every 10 observations
        processed = (
            successful +
            unavailable +
            failed +
            skipped
        )

        if processed % 10 == 0:

            print("\n---------- PROGRESS ----------")

            print("Processed:", processed, "/", total)

            print("Successful:", successful)

            print("Unavailable:", unavailable)

            print("Failed:", failed)

            print("Skipped:", skipped)

            print("------------------------------")

    # ======================================
    # FINAL REPORT
    # ======================================

    print("\n========================================")
    print("CHLOROPHYLL BATCH EXTRACTION COMPLETED")
    print("========================================")

    print("Total eligible observations:", total)

    print("Successfully extracted:", successful)

    print("Unavailable satellite values:", unavailable)

    print("Failed API/database operations:", failed)

    print("Already existing records skipped:", skipped)

    print(
        "Total processed:",
        successful + unavailable + failed + skipped
    )

    print("\nDatabase:", "bluefin_db")

    print("Table:", "environmental_measurements")

    print("Parameter:", PARAMETER)

    print("Dataset:", DATASET_ID)

    print("========================================")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    try:

        run_batch_extraction()

    except KeyboardInterrupt:

        print("\nExtraction interrupted by user.")

        print(
            "Saved records are preserved. "
            "Run the script again to resume."
        )

    except Exception as error:

        logging.exception(
            "Batch extraction stopped: %s",
            error
        )