import time
from pathlib import Path

import pandas as pd
import numpy as np
import xarray as xr
import copernicusmarine

print("\n" + "=" * 65)
print("BLUEFIN 5-DEGREE MONTHLY LOCAL EXTRACTION TEST")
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

OUTPUT_FILE = OUTPUT_DIR / "bluefin_chl_5deg_feb2020.nc"

RESULT_FILE = (
    BASE_DIR
    / "ml-pipeline"
    / "evaluation"
    / "bluefin_5deg_feb2020_results.csv"
)

DATASET_ID = (
    "cmems_obs-oc_glo_bgc-plankton_my_l4-gapfree-multi-4km_P1D"
)

DATASET_VERSION = "202611"

# --------------------------------------------------
# 1. LOAD TARGETS
# --------------------------------------------------

print("\n[1] Loading observations...")

df = pd.read_csv(INPUT_FILE)

df["observation_date"] = pd.to_datetime(
    df["observation_date"],
    errors="coerce"
)

targets = df[
    (df["observation_date"].dt.year == 2020)
    & (df["observation_date"].dt.month == 2)
    & (df["latitude"].between(10, 15))
    & (df["longitude"].between(-75, -70))
].dropna(
    subset=["latitude", "longitude", "observation_date"]
).copy()

print("Matching observations:", len(targets))

if targets.empty:
    raise ValueError("No observations found.")

# --------------------------------------------------
# 2. DOWNLOAD REGIONAL DATA
# --------------------------------------------------

print("\n[2] Downloading 5-degree monthly region...")

download_start = time.time()

response = copernicusmarine.subset(

    dataset_id=DATASET_ID,

    dataset_version=DATASET_VERSION,

    variables=["CHL"],

    minimum_longitude=-75,
    maximum_longitude=-70,

    minimum_latitude=10,
    maximum_latitude=15,

    start_datetime="2020-02-01T00:00:00",
    end_datetime="2020-02-29T23:59:59",

    output_directory=str(OUTPUT_DIR),

    output_filename=OUTPUT_FILE.name,

    file_format="netcdf",

    overwrite=True,

    disable_progress_bar=False
)

download_time = time.time() - download_start

print("\nDOWNLOAD COMPLETED")
print("Time:", round(download_time, 2), "seconds")
print("Response:", response)

# --------------------------------------------------
# 3. EXTRACT LOCALLY
# --------------------------------------------------

print("\n[3] Extracting values locally...")

extraction_start = time.time()

with xr.open_dataset(OUTPUT_FILE) as ds:

    print("Dataset dimensions:", dict(ds.sizes))

    if "CHL" not in ds:
        raise ValueError("CHL variable missing.")

    # Vectorized nearest-grid matching.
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

    # Record actual matched grid coordinates.
    targets["matched_latitude"] = selected.latitude.values
    targets["matched_longitude"] = selected.longitude.values
    targets["matched_date"] = selected.time.values

extraction_time = time.time() - extraction_start

# --------------------------------------------------
# 4. RESULTS
# --------------------------------------------------

valid = targets["chlorophyll_a"].notna()

print("\n[4] EXTRACTION RESULTS")

print("Total observations:", len(targets))
print("Valid CHL values:", int(valid.sum()))
print("Missing CHL values:", int((~valid).sum()))

coverage = (
    valid.sum() / len(targets) * 100
)

print("Observation coverage:", round(coverage, 2), "%")

print("\nDownload time:", round(download_time, 2), "seconds")
print("Local extraction time:", round(extraction_time, 3), "seconds")

print(
    "Total time:",
    round(download_time + extraction_time, 2),
    "seconds"
)

# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

targets.to_csv(RESULT_FILE, index=False)

print("\nResults saved:")
print(RESULT_FILE)

print("\nSample output:")
print(
    targets[
        [
            "latitude",
            "longitude",
            "observation_date",
            "chlorophyll_a",
            "matched_latitude",
            "matched_longitude"
        ]
    ].head(10)
)

print("\n" + "=" * 65)
print("5-DEGREE MONTHLY TEST COMPLETED")
print("=" * 65)