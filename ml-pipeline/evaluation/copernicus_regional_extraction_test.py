import pandas as pd
import numpy as np
import xarray as xr
import copernicusmarine
from pathlib import Path
import time
import traceback


# ============================================================
# BLUEFIN COPERNICUS REGIONAL EXTRACTION TEST
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "ml-pipeline"
    / "data"
    / "bluefin_environmental_enrichment_targets.csv"
)

DATASET_ID = (
    "cmems_obs-oc_glo_bgc-plankton_my_l4-gapfree-multi-4km_P1D"
)

DATASET_VERSION = "202611"

VARIABLE = "CHL"

# One-degree spatial tile
TILE_SIZE = 1.0

# Small margin around the selected observations
MARGIN = 0.08

print("\n" + "=" * 65)
print("BLUEFIN COPERNICUS REGIONAL EXTRACTION TEST")
print("=" * 65)


# ============================================================
# LOAD INPUT
# ============================================================

print("\n========== LOADING OBSERVATIONS ==========")

df = pd.read_csv(INPUT_FILE)

df["observation_date"] = pd.to_datetime(
    df["observation_date"],
    errors="coerce",
    utc=True
).dt.tz_convert(None)

df["latitude"] = pd.to_numeric(
    df["latitude"],
    errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"],
    errors="coerce"
)

df = df.dropna(
    subset=[
        "observation_date",
        "latitude",
        "longitude"
    ]
).copy()

# Dataset temporal coverage
df = df[
    (df["observation_date"] >= "1997-09-06") &
    (df["observation_date"] <= "2026-12-15")
].copy()

# Normalize longitude
df["longitude"] = (
    (df["longitude"] + 180) % 360
) - 180

print("Valid eligible observations:", len(df))


# ============================================================
# IDENTIFY DENSEST REGION AND MONTH
# ============================================================

print("\n========== FINDING BEST TEST REGION ==========")

df["latitude_tile"] = np.floor(
    df["latitude"] / TILE_SIZE
).astype(int)

df["longitude_tile"] = np.floor(
    df["longitude"] / TILE_SIZE
).astype(int)

df["year_month"] = (
    df["observation_date"].dt.to_period("M").astype(str)
)

groups = (
    df.groupby(
        [
            "latitude_tile",
            "longitude_tile",
            "year_month"
        ]
    )
    .size()
    .reset_index(name="observations")
)

groups = groups.sort_values(
    "observations",
    ascending=False
)

best = groups.iloc[0]

selected = df[
    (df["latitude_tile"] == best["latitude_tile"]) &
    (df["longitude_tile"] == best["longitude_tile"]) &
    (df["year_month"] == best["year_month"])
].copy()

print("Selected month:", best["year_month"])
print("Observations in region:", len(selected))

print("\nSelected coordinates:")
print(
    selected[
        ["latitude", "longitude", "observation_date"]
    ].head(10).to_string(index=False)
)


# ============================================================
# DEFINE REGIONAL BOUNDARIES
# ============================================================

minimum_latitude = max(
    -90,
    float(selected["latitude"].min()) - MARGIN
)

maximum_latitude = min(
    90,
    float(selected["latitude"].max()) + MARGIN
)

minimum_longitude = max(
    -180,
    float(selected["longitude"].min()) - MARGIN
)

maximum_longitude = min(
    180,
    float(selected["longitude"].max()) + MARGIN
)

start_date = selected["observation_date"].min().strftime(
    "%Y-%m-%d"
)

end_date = selected["observation_date"].max().strftime(
    "%Y-%m-%d"
)

print("\n========== REGIONAL REQUEST ==========")

print("Latitude:", minimum_latitude, "to", maximum_latitude)
print("Longitude:", minimum_longitude, "to", maximum_longitude)
print("Start date:", start_date)
print("End date:", end_date)

print("\nRequesting regional dataset...")


# ============================================================
# OPEN REGIONAL DATASET
# ============================================================

start_time = time.time()

ds = None

try:

    ds = copernicusmarine.open_dataset(
        dataset_id=DATASET_ID,
        dataset_version=DATASET_VERSION,
        variables=[VARIABLE],

        minimum_longitude=minimum_longitude,
        maximum_longitude=maximum_longitude,

        minimum_latitude=minimum_latitude,
        maximum_latitude=maximum_latitude,

        start_datetime=start_date,
        end_datetime=end_date,

        coordinates_selection_method="nearest"
    )

    print("\nRegional dataset opened successfully.")

    print("\n========== DATASET INFORMATION ==========")

    print(ds)

    print("\nDimensions:")
    print(ds.sizes)

    print("\nCoordinates:")
    print(list(ds.coords))

    print("\nData variables:")
    print(list(ds.data_vars))

    if VARIABLE not in ds.data_vars:
        raise ValueError(
            f"{VARIABLE} variable not found in dataset."
        )

    # Identify coordinate names
    time_name = next(
        (name for name in ["time"] if name in ds.coords),
        None
    )

    latitude_name = next(
        (name for name in ["latitude", "lat"] if name in ds.coords),
        None
    )

    longitude_name = next(
        (name for name in ["longitude", "lon"] if name in ds.coords),
        None
    )

    if not all([
        time_name,
        latitude_name,
        longitude_name
    ]):
        raise ValueError(
            "Could not identify time/latitude/longitude coordinates."
        )

    print("\nCoordinate mapping:")
    print("Time:", time_name)
    print("Latitude:", latitude_name)
    print("Longitude:", longitude_name)

    # Extract multiple observation locations together
    times = xr.DataArray(
        selected["observation_date"].values.astype(
            "datetime64[ns]"
        ),
        dims="points"
    )

    latitudes = xr.DataArray(
        selected["latitude"].values,
        dims="points"
    )

    longitudes = xr.DataArray(
        selected["longitude"].values,
        dims="points"
    )

    print("\n========== EXTRACTING MULTIPLE POINTS ==========")

    extracted = ds[VARIABLE].sel(
        {
            time_name: times,
            latitude_name: latitudes,
            longitude_name: longitudes
        },
        method="nearest"
    )

    # Trigger remote data retrieval
    values = extracted.compute().values

    values = np.asarray(values).reshape(-1)

    selected["copernicus_chlorophyll_a"] = values

    valid = (
        np.isfinite(values)
    )

    selected["quality_flag"] = np.where(
        valid,
        "VALID",
        "MISSING_GRID_VALUE"
    )

    print("\n========== EXTRACTION RESULTS ==========")

    print("Total points:", len(selected))
    print("Successful values:", int(valid.sum()))
    print("Missing values:", int((~valid).sum()))

    print("\nSample extracted observations:")

    print(
        selected[
            [
                "observation_date",
                "latitude",
                "longitude",
                "copernicus_chlorophyll_a",
                "quality_flag"
            ]
        ].head(15).to_string(index=False)
    )

    output_file = (
        BASE_DIR
        / "ml-pipeline"
        / "data"
        / "environmental_enrichment"
        / "copernicus_regional_extraction_test.csv"
    )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    selected.to_csv(
        output_file,
        index=False
    )

    elapsed = time.time() - start_time

    print("\n========== TEST SUMMARY ==========")

    print("Elapsed seconds:", round(elapsed, 2))
    print("Successful values:", int(valid.sum()))
    print("Missing values:", int((~valid).sum()))

    print("\nOutput:")
    print(output_file)

    print("\nREGIONAL EXTRACTION TEST COMPLETED.")

except Exception as error:

    print("\nREGIONAL EXTRACTION FAILED.")

    print("Error:", str(error))

    traceback.print_exc()

finally:

    if ds is not None:
        ds.close()