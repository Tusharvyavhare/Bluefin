import time
import pandas as pd
import copernicusmarine
from pathlib import Path

print("\n" + "=" * 65)
print("BLUEFIN COPERNICUS POINT EXTRACTION SPEED TEST")
print("=" * 65)

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "ml-pipeline"
    / "data"
    / "bluefin_environmental_enrichment_targets.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "ml-pipeline"
    / "evaluation"
    / "copernicus_point_test.csv"
)

DATASET_ID = (
    "cmems_obs-oc_glo_bgc-plankton_my_l4-gapfree-multi-4km_P1D"
)

DATASET_VERSION = "202611"

# --------------------------------------------------
# 1. LOAD OBSERVATIONS
# --------------------------------------------------

print("\n[1] Loading fish observations...")

df = pd.read_csv(INPUT_FILE)

df["observation_date"] = pd.to_datetime(
    df["observation_date"],
    errors="coerce"
)

# Select February 2020 observations in the
# geographic area of the previously slow batch.

sample = df[
    (df["observation_date"].dt.year == 2020)
    & (df["observation_date"].dt.month == 2)
    & (df["latitude"].between(10, 15))
    & (df["longitude"].between(-75, -70))
].dropna(
    subset=["latitude", "longitude", "observation_date"]
)

if sample.empty:
    raise ValueError("No matching observation found.")

point = sample.iloc[0]

latitude = float(point["latitude"])
longitude = float(point["longitude"])
date = point["observation_date"].strftime("%Y-%m-%d")

print("Selected observation:")
print("Latitude :", latitude)
print("Longitude:", longitude)
print("Date     :", date)

# --------------------------------------------------
# 2. DOWNLOAD ONE POINT
# --------------------------------------------------

print("\n[2] Requesting Copernicus data...")
print("Method: read_dataframe()")
print("Variable: CHL")

start_time = time.time()

try:

    result = copernicusmarine.read_dataframe(

        dataset_id=DATASET_ID,

        dataset_version=DATASET_VERSION,

        variables=["CHL"],

        minimum_longitude=longitude,
        maximum_longitude=longitude,

        minimum_latitude=latitude,
        maximum_latitude=latitude,

        start_datetime=f"{date}T00:00:00",
        end_datetime=f"{date}T23:59:59",

        coordinates_selection_method="nearest",

        disable_progress_bar=False
    )

    elapsed = time.time() - start_time

    print("\n[3] DOWNLOAD SUCCESSFUL")

    print("Time taken:", round(elapsed, 2), "seconds")
    print("Rows returned:", len(result))
    print("Columns:", list(result.columns))

    print("\nSample result:")
    print(result.head())

    # Save diagnostic output separately.
    result.to_csv(OUTPUT_FILE, index=False)

    print("\nSaved:", OUTPUT_FILE)

    print("\n" + "=" * 65)
    print("SPEED TEST COMPLETED")
    print("=" * 65)

except Exception as error:

    elapsed = time.time() - start_time

    print("\nCOPERNICUS REQUEST FAILED")

    print("Time elapsed:", round(elapsed, 2), "seconds")
    print("Error:", repr(error))