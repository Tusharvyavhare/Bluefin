import sys
import csv
import io
import time
import math
import requests

from pathlib import Path
from datetime import datetime, timezone

from sqlalchemy import text

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db_connection import engine


NOAA_URL = (
    "https://upwell.pfeg.noaa.gov/erddap/griddap/"
    "ncdcOisst21Agg_LonPM180.csv"
)

GRID_SIZE = 0.25

NOAA_SOURCE = "NOAA OISST"
NOAA_DATASET = "NOAA OISST Version 2.1"

PARAMETER = "SST"
UNIT = "degree_C"

MAX_RETRIES = 3
REQUEST_DELAY = 0.2


# --------------------------------------------------
# GRID COORDINATE FUNCTIONS
# --------------------------------------------------

def nearest_latitude(value):

    return round(
        -89.875 +
        round((value + 89.875) / GRID_SIZE) * GRID_SIZE,
        3
    )


def nearest_longitude(value):

    return round(
        -179.875 +
        round((value + 179.875) / GRID_SIZE) * GRID_SIZE,
        3
    )


# --------------------------------------------------
# FETCH FISH OBSERVATIONS
# --------------------------------------------------

def load_observations():

    query = text("""
        SELECT
            id,
            latitude,
            longitude,
            observation_date
        FROM fish_observations
        WHERE observation_date IS NOT NULL
          AND latitude IS NOT NULL
          AND longitude IS NOT NULL
          AND (observation_date AT TIME ZONE 'UTC')::date
              >= DATE '1981-09-01'
        ORDER BY observation_date;
    """)

    with engine.connect() as connection:

        observations = connection.execute(query).fetchall()

    print("\nTotal NOAA-compatible observations:", len(observations))

    return observations


# --------------------------------------------------
# CONVERT OBSERVATION DATE TO UTC DATE
# --------------------------------------------------

def get_utc_date(observation_date):

    if observation_date.tzinfo is not None:

        return observation_date.astimezone(
            timezone.utc
        ).strftime("%Y-%m-%d")

    return observation_date.strftime("%Y-%m-%d")


# --------------------------------------------------
# FETCH SST FROM NOAA
# --------------------------------------------------

def fetch_noaa_sst(session, utc_date, latitude, longitude):

    query_string = (
        f"sst[({utc_date}T12:00:00Z)]"
        f"[(0.0)]"
        f"[({latitude})]"
        f"[({longitude})]"
    )

    url = f"{NOAA_URL}?{query_string}"

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            response = session.get(
                url,
                timeout=90
            )

            response.raise_for_status()

            rows = csv.reader(io.StringIO(response.text))

            # First row: column names
            next(rows, None)

            # Second row: units
            next(rows, None)

            data = next(rows, None)

            if not data or len(data) < 5:
                return None

            raw_sst = data[4].strip()

            if not raw_sst:
                return None

            sst = float(raw_sst)

            if not math.isfinite(sst):
                return None

            return sst

        except (requests.RequestException, ValueError, StopIteration) as error:

            print(
                f"  NOAA request failed "
                f"(attempt {attempt}/{MAX_RETRIES}): {error}"
            )

            if attempt < MAX_RETRIES:

                time.sleep(2 ** attempt)

    return None


# --------------------------------------------------
# CHECK EXISTING MEASUREMENTS
# --------------------------------------------------

def measurement_exists(connection, observation_id):

    query = text("""
        SELECT EXISTS (
            SELECT 1
            FROM environmental_measurements
            WHERE fish_observation_id = :observation_id
              AND parameter = :parameter
              AND source = :source
        );
    """)

    return connection.execute(
        query,
        {
            "observation_id": observation_id,
            "parameter": PARAMETER,
            "source": NOAA_SOURCE
        }
    ).scalar()


# --------------------------------------------------
# SAVE SST TO POSTGRESQL
# --------------------------------------------------

def save_measurement(
    connection,
    observation_id,
    sst,
    utc_date,
    latitude,
    longitude
):

    quality_flag = "available" if sst is not None else "unavailable"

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
            quality_flag
        )
        VALUES (
            :observation_id,
            :parameter,
            :value,
            :unit,
            :measurement_date,
            :latitude,
            :longitude,
            :source,
            :dataset,
            :grid_resolution,
            :quality_flag
        )
        ON CONFLICT (
            fish_observation_id,
            parameter,
            source
        )
        DO NOTHING;
    """)

    connection.execute(
        query,
        {
            "observation_id": observation_id,
            "parameter": PARAMETER,
            "value": sst,
            "unit": UNIT,
            "measurement_date": utc_date,
            "latitude": latitude,
            "longitude": longitude,
            "source": NOAA_SOURCE,
            "dataset": NOAA_DATASET,
            "grid_resolution": GRID_SIZE,
            "quality_flag": quality_flag
        }
    )


# --------------------------------------------------
# MAIN BATCH EXTRACTION
# --------------------------------------------------

def main():

    print("\n==========================================")
    print(" BLUEFIN NOAA SST BATCH EXTRACTION")
    print("==========================================")

    observations = load_observations()

    if not observations:

        print("No compatible observations found.")
        return

    session = requests.Session()

    # Cache repeated date + grid combinations.
    sst_cache = {}

    processed = 0
    successful = 0
    unavailable = 0
    skipped = 0
    failed = 0

    try:

        with engine.begin() as connection:

            total = len(observations)

            for index, observation in enumerate(observations, start=1):

                observation_id = observation.id

                try:

                    utc_date = get_utc_date(
                        observation.observation_date
                    )

                    grid_lat = nearest_latitude(
                        observation.latitude
                    )

                    grid_lon = nearest_longitude(
                        observation.longitude
                    )

                    cache_key = (
                        utc_date,
                        grid_lat,
                        grid_lon
                    )

                    if measurement_exists(
                        connection,
                        observation_id
                    ):

                        skipped += 1

                        print(
                            f"[{index}/{total}] Already exists. Skipping."
                        )

                        continue

                    # Reuse previously fetched grid values.
                    if cache_key in sst_cache:

                        sst = sst_cache[cache_key]

                    else:

                        print(
                            f"\n[{index}/{total}] Fetching NOAA SST..."
                        )

                        print(
                            f"Date: {utc_date} | "
                            f"Grid: ({grid_lat}, {grid_lon})"
                        )

                        sst = fetch_noaa_sst(
                            session,
                            utc_date,
                            grid_lat,
                            grid_lon
                        )

                        sst_cache[cache_key] = sst

                        time.sleep(REQUEST_DELAY)

                    save_measurement(
                        connection,
                        observation_id,
                        sst,
                        utc_date,
                        grid_lat,
                        grid_lon
                    )

                    processed += 1

                    if sst is not None:

                        successful += 1

                        print(
                            f"  SST: {sst} °C | SAVED"
                        )

                    else:

                        unavailable += 1

                        print(
                            "  SST unavailable | NULL SAVED"
                        )

                except Exception as error:

                    failed += 1

                    print(
                        f"  ERROR for observation {observation_id}: {error}"
                    )

    finally:

        session.close()

    print("\n==========================================")
    print(" NOAA SST EXTRACTION COMPLETED")
    print("==========================================")

    print("Total observations:", len(observations))
    print("New records processed:", processed)
    print("Successful SST values:", successful)
    print("Unavailable SST values:", unavailable)
    print("Already existing records:", skipped)
    print("Failed observations:", failed)
    print("Unique date/grid combinations:", len(sst_cache))

    print("\nDatabase: bluefin_db")
    print("Table: environmental_measurements")

    print("\n==========================================")


if __name__ == "__main__":

    main()