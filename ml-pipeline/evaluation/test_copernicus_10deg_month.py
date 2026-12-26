import time
from pathlib import Path

import pandas as pd
import numpy as np
import xarray as xr
import copernicusmarine

print("\n" + "=" * 65)
print("BLUEFIN 10-DEGREE MONTHLY LOCAL EXTRACTION TEST")
print("=" * 65)

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "ml-pipeline"
    / "data"
    / "bluefin_environmental_enrichment_targets.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "ml-pipeline"
    / "data"
    / "copernicus_local_cache"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "bluefin_chl_10deg_feb2020.nc"

RESULT_FILE = (
    BASE_DIR
    / "ml-pipeline"
    / "evaluation"
    / "bluefin_10deg_feb2020_results.csv"
)

DATASET_ID = (
    "cmems_obs-oc_glo_bgc-plankton_my_l4-gapfree-multi-4km_P1D"
)

DATASET_VERSION = "202611"

# --------------------------------------------------
# 1. LOAD OBSERVATIONS
# --------------------------------------------------

print("\n[1] Loading observations...")

df = pd.read_csv(INPUT_FILE)

df["observation_date"] = pd.to_datetime(
    df["observation_date"],
    errors="coerce"
)

# 10-degree geographic region.
MIN_LAT = 10
MAX_LAT = 20

MIN_LON = -80
MAX_LON = -70

targets = df[
    (df["observation_date"].dt.year == 2020)
    & (df["observation_date"].dt.month == 2)
    & (df["latitude"].between(MIN_LAT, MAX_LAT))
    & (df["longitude"].between(MIN_LON, MAX_LON))
].dropna(
    subset=["latitude", "longitude", "observation_date"]
).copy()

print("Matching observations:", len(targets))

if targets.empty:
    raise ValueError("No observations found.")

print("\nRegion:")
print("Latitude:", MIN_LAT, "to", MAX_LAT)
print("Longitude:", MIN_LON, "to", MAX_LON)

# --------------------------------------------------
# 2. DOWNLOAD REGIONAL NETCDF
# --------------------------------------------------

print("\n[2] Downloading 10-degree monthly region...")

download_start = time.time()

response = copernicusmarine.subset(

    dataset_id=DATASET_ID,

    dataset_version=DATASET_VERSION,

    variables=["CHL"],

    minimum_longitude=MIN_LON,
    maximum_longitude=MAX_LON,

    minimum_latitude=MIN_LAT,
    maximum_latitude=MAX_LAT,

    start_datetime="2020-02-01T00:00:00",
    end_datetime="2020-02-29T23:59:59",

    output_directory=str(OUTPUT_DIR),

    output_filename=OUTPUT_FILE.name,

    file_format="netcdf",

    overwrite=True,

    disable_progress_bar=False
)

download_time = time.time() - download_start

print("\nDOWNLOAD SUCCESSFUL")
print("Download time:", round(download_time, 2), "seconds")
print("Response:", response)

# --------------------------------------------------
# 3. LOCAL EXTRACTION
# --------------------------------------------------

print("\n[3] Extracting observations locally...")

extraction_start = time.time()

with xr.open_dataset(OUTPUT_FILE) as ds:

    print("Dataset dimensions:", dict(ds.sizes))

    if "CHL" not in ds:
        raise ValueError("CHL variable missing.")

    selected = ds["CHL"].sel(

        latitude=xr.DataArray(
            targets["latitude"].to_numpy(),
            dims="observation"
        ),

        longitude=xr.DataArray(
            targets["longitude"].to_numpy(),
            dims="observation"
        ),

        time=xr.DataArray(
            targets["observation_date"].to_numpy(
                dtype="datetime64[ns]"
            ),
            dims="observation"
        ),

        method="nearest"
    )

    values = selected.compute().values

    targets["chlorophyll_a"] = np.asarray(values).reshape(-1)

    targets["matched_latitude"] = selected.latitude.values
    targets["matched_longitude"] = selected.longitude.values
    targets["matched_date"] = selected.time.values

extraction_time = time.time() - extraction_start

# --------------------------------------------------
# 4. COVERAGE
# --------------------------------------------------

valid = targets["chlorophyll_a"].notna()

total = len(targets)
valid_count = int(valid.sum())
missing_count = int((~valid).sum())

coverage = valid_count / total * 100

print("\n[4] EXTRACTION RESULTS")

print("Total observations:", total)
print("Valid CHL:", valid_count)
print("Missing CHL:", missing_count)
print("Coverage:", round(coverage, 2), "%")

print("\nDownload time:", round(download_time, 2), "seconds")
print("Extraction time:", round(extraction_time, 3), "seconds")

print(
    "Total time:",
    round(download_time + extraction_time, 2),
    "seconds"
)

# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

targets.to_csv(RESULT_FILE, index=False)

file_size = OUTPUT_FILE.stat().st_size / (1024 * 1024)

print("\nNetCDF file size:", round(file_size, 2), "MB")

print("\nResults saved:")
print(RESULT_FILE)

print("\nSample:")
print(
    targets[
        [
            "latitude",
            "longitude",
            "observation_date",
            "chlorophyll_a"
        ]
    ].head(10)
)

print("\n" + "=" * 65)
print("10-DEGREE BENCHMARK COMPLETED")
print("=" * 65)