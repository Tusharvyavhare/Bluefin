import sys
from pathlib import Path

import pandas as pd
import numpy as np
import copernicusmarine

from sqlalchemy import text

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db_connection import engine


# ==========================================
# COPERNICUS CONFIGURATION
# ==========================================

DATASET_ID = (
    "cmems_obs-oc_glo_bgc-plankton_my_l4-gapfree-multi-4km_P1D"
)

VARIABLE = "CHL"

SEARCH_WINDOW_DAYS = 3


# ==========================================
# STEP 1: LOAD ONE FISH OBSERVATION
# ==========================================

def load_test_observation():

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
              >= DATE '1997-09-04'
        ORDER BY observation_date
        LIMIT 1;
    """)

    with engine.connect() as connection:
        df = pd.read_sql(query, connection)

    if df.empty:
        raise ValueError(
            "No eligible fish observations found."
        )

    return df.iloc[0]


# ==========================================
# STEP 2: EXTRACT CHLOROPHYLL DATA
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

    print("\nRequesting Copernicus data...")

    print("Latitude:", latitude)
    print("Longitude:", longitude)
    print("Observation date:", observation_date)

    print("Search period:", start_date, "to", end_date)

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

    if df.empty:
        print("No satellite data returned.")
        return None

    # Convert time index into a normal column
    df = df.reset_index()

    # Remove invalid satellite readings
    df[VARIABLE] = pd.to_numeric(
        df[VARIABLE],
        errors="coerce"
    )

    df = df[
        np.isfinite(df[VARIABLE]) &
        (df[VARIABLE] >= 0)
    ].copy()

    if df.empty:
        print("No valid chlorophyll readings found.")
        return None

    # Find closest valid date
    df["time"] = pd.to_datetime(
        df["time"],
        utc=True
    )

    df["date_difference"] = (
        df["time"] - observation_date
    ).abs()

    best = df.sort_values(
        "date_difference"
    ).iloc[0]

    return best


# ==========================================
# STEP 3: MAIN TEST
# ==========================================

def main():

    print("\n====================================")
    print("BLUEFIN CHLOROPHYLL EXTRACTION TEST")
    print("====================================")

    observation = load_test_observation()

    print("\nFish observation selected:")
    print("Observation ID:", observation["id"])
    print("Latitude:", observation["latitude"])
    print("Longitude:", observation["longitude"])
    print("Date:", observation["observation_date"])

    result = extract_chlorophyll(observation)

    if result is None:

        print("\nCHLOROPHYLL TEST: NO VALID DATA")
        return

    print("\n====================================")
    print("CHLOROPHYLL EXTRACTION SUCCESSFUL")
    print("====================================")

    print("Fish observation ID:", observation["id"])

    print("Satellite measurement date:", result["time"])

    print("Satellite latitude:", result["latitude"])

    print("Satellite longitude:", result["longitude"])

    print("Chlorophyll-a:", result[VARIABLE], "mg/m3")

    print("Dataset:", DATASET_ID)

    print("\nTest completed successfully.")

    print("No database records have been inserted yet.")


if __name__ == "__main__":
    main()