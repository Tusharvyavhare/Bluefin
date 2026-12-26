import time
from pathlib import Path

import copernicusmarine
import xarray as xr
import pandas as pd

print("\n" + "=" * 65)
print("BLUEFIN COPERNICUS LOCAL NETCDF SPEED TEST")
print("=" * 65)

BASE_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    BASE_DIR
    / "ml-pipeline"
    / "data"
    / "copernicus_local_cache"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_ID = (
    "cmems_obs-oc_glo_bgc-plankton_my_l4-gapfree-multi-4km_P1D"
)

DATASET_VERSION = "202611"

OUTPUT_FILENAME = "bluefin_chl_test_1deg_202002.nc"

OUTPUT_PATH = OUTPUT_DIR / OUTPUT_FILENAME

# --------------------------------------------------
# 1. SELECT SMALL REGION
# --------------------------------------------------

latitude = 10.922888
longitude = -74.595451

start_date = "2020-02-10T00:00:00"
end_date = "2020-02-16T23:59:59"

# Approximately 1-degree geographic region.

min_lat = latitude - 0.5
max_lat = latitude + 0.5

min_lon = longitude - 0.5
max_lon = longitude + 0.5

print("\nREGION")
print("Latitude :", min_lat, "to", max_lat)
print("Longitude:", min_lon, "to", max_lon)
print("Time     :", start_date, "to", end_date)

# --------------------------------------------------
# 2. DOWNLOAD LOCAL NETCDF
# --------------------------------------------------

print("\nStarting Copernicus regional download...")

start_time = time.time()

try:

    response = copernicusmarine.subset(

        dataset_id=DATASET_ID,

        dataset_version=DATASET_VERSION,

        variables=["CHL"],

        minimum_longitude=min_lon,
        maximum_longitude=max_lon,

        minimum_latitude=min_lat,
        maximum_latitude=max_lat,

        start_datetime=start_date,
        end_datetime=end_date,

        output_directory=str(OUTPUT_DIR),

        output_filename=OUTPUT_FILENAME,

        file_format="netcdf",

        overwrite=True,

        disable_progress_bar=False
    )

    download_time = time.time() - start_time

    print("\nDOWNLOAD SUCCESSFUL")
    print("Time taken:", round(download_time, 2), "seconds")
    print("Response:", response)

    # --------------------------------------------------
    # 3. OPEN LOCAL FILE
    # --------------------------------------------------

    if not OUTPUT_PATH.exists():
        raise FileNotFoundError(
            f"Expected NetCDF file not found: {OUTPUT_PATH}"
        )

    print("\nOpening local NetCDF file...")

    file_size = OUTPUT_PATH.stat().st_size / (1024 * 1024)

    print("File size:", round(file_size, 3), "MB")

    with xr.open_dataset(OUTPUT_PATH) as ds:

        print("\nDATASET DIMENSIONS")
        print(ds.sizes)

        print("\nAVAILABLE VARIABLES")
        print(list(ds.data_vars))

        if "CHL" in ds:

            chl = ds["CHL"]

            print("\nCHL STATISTICS")

            print("Total values:", chl.size)

            print(
                "Valid values:",
                int(chl.notnull().sum().compute().item())
            )

            print(
                "Missing values:",
                int(chl.isnull().sum().compute().item())
            )

            print("Minimum:", float(chl.min(skipna=True).compute()))
            print("Maximum:", float(chl.max(skipna=True).compute()))

        else:
            print("CHL variable not found!")

    print("\nLOCAL FILE READY")
    print(OUTPUT_PATH)

    print("\nTOTAL TIME:", round(time.time() - start_time, 2), "seconds")

except Exception as error:

    print("\nTEST FAILED")
    print(repr(error))

print("\n" + "=" * 65)
print("TEST FINISHED")
print("=" * 65)