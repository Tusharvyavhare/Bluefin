import sys
from pathlib import Path
from datetime import timezone

import requests
from sqlalchemy import text

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db_connection import engine

NOAA_URL = (
    "https://upwell.pfeg.noaa.gov/erddap/griddap/"
    "ncdcOisst21Agg_LonPM180.csv"
)

GRID_SIZE = 0.25

# ==========================================
# 2. FETCH FISH OBSERVATION
# ==========================================

print("\n========== BLUEFIN NOAA SST EXTRACTION ==========\n")

query = text("""
    SELECT
        fo.id,
        fo.latitude,
        fo.longitude,
        fo.observation_date,
        fs.scientific_name,
        fs.common_name
    FROM fish_observations fo
    JOIN fish_species fs
        ON fo.species_id = fs.id
    WHERE fo.observation_date IS NOT NULL
      AND (fo.observation_date AT TIME ZONE 'UTC')::date
          >= DATE '1981-09-01'
    ORDER BY fo.observation_date
    LIMIT 1;
""")

with engine.connect() as connection:
    observation = connection.execute(query).fetchone()

if observation is None:
    raise RuntimeError("No compatible observation found.")

observation_id = observation[0]
latitude = float(observation[1])
longitude = float(observation[2])
observation_date = observation[3]

scientific_name = observation[4]
common_name = observation[5]

# ==========================================
# 3. CONVERT DATE TO UTC
# ==========================================

if observation_date.tzinfo is not None:
    utc_date = observation_date.astimezone(
        timezone.utc
    ).strftime("%Y-%m-%d")
else:
    utc_date = observation_date.strftime("%Y-%m-%d")

# ==========================================
# 4. FIND NEAREST NOAA GRID CELL
# ==========================================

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


grid_latitude = nearest_latitude(latitude)
grid_longitude = nearest_longitude(longitude)

# ==========================================
# 5. DISPLAY OBSERVATION
# ==========================================

print("FISH OBSERVATION")
print("--------------------------------")

print("Observation ID:", observation_id)
print("Species:", common_name)
print("Scientific name:", scientific_name)
print("Latitude:", latitude)
print("Longitude:", longitude)
print("UTC date:", utc_date)

print("\nNOAA GRID")
print("--------------------------------")

print("Grid latitude:", grid_latitude)
print("Grid longitude:", grid_longitude)

# ==========================================
# 6. BUILD NOAA REQUEST
# ==========================================

query_string = (
    f"sst[({utc_date}T12:00:00Z)]"
    f"[(0.0)]"
    f"[({grid_latitude})]"
    f"[({grid_longitude})]"
)

request_url = NOAA_URL + "?" + query_string

print("\nNOAA DATASET:")
print("ncdcOisst21Agg_LonPM180")

print("\nConnecting to NOAA...")

# ==========================================
# 7. REQUEST DATA
# ==========================================

try:

    response = requests.get(
        request_url,
        timeout=90
    )

    print("HTTP Status:", response.status_code)

    response.raise_for_status()

    print("\nNOAA RESPONSE")
    print("--------------------------------")

    print(response.text[:2000])

    print("\n========================================")
    print("NOAA SST EXTRACTION SUCCESSFUL!")
    print("========================================")

except requests.RequestException as error:

    print("\nNOAA REQUEST FAILED")
    print("Error:", error)

    if error.response is not None:
        print("Server response:")
        print(error.response.text[:2000])