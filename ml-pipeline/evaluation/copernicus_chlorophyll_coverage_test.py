import time
import random
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import copernicusmarine


# ============================================================
# BLUEFIN COPERNICUS CHLOROPHYLL-A COVERAGE TEST
# ============================================================

print("\n" + "=" * 65)
print("BLUEFIN COPERNICUS CHLOROPHYLL-A COVERAGE TEST")
print("=" * 65)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "bluefin_environmental_enrichment_targets.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "evaluation"
    / "environmental_source_test"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "copernicus_chlorophyll_coverage_test.csv"

SUMMARY_FILE = (
    OUTPUT_DIR
    / "copernicus_chlorophyll_coverage_summary.txt"
)


# ============================================================
# COPERNICUS DATASET CONFIGURATION
# ============================================================

DATASET_ID = (
    "cmems_obs-oc_glo_bgc-plankton_my_l4-gapfree-multi-4km_P1D"
)

VARIABLE = "CHL"

DATASET_START_DATE = pd.Timestamp("1997-09-06")

# Current catalogue coverage checked on 24 December 2026.
# Recheck catalogue metadata if running this experiment later.
DATASET_END_DATE = pd.Timestamp("2026-12-15")

GRID_RESOLUTION = "4 km"

UNIT = "mg m-3"

SAMPLE_SIZE = 60

RANDOM_SEED = 42

REQUEST_DELAY = 0.5


# ============================================================
# LOAD INPUT DATA
# ============================================================

print("\n========== LOADING ENRICHMENT TARGETS ==========")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

print("Input file:", INPUT_FILE)
print("Total observations:", len(df))

required_columns = [
    "observation_id",
    "latitude",
    "longitude",
    "observation_date"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# DATA CLEANING
# ============================================================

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
    errors="coerce",
    utc=True
).dt.tz_convert(None)

df = df.dropna(
    subset=[
        "latitude",
        "longitude",
        "observation_date"
    ]
).copy()

# Validate coordinates.

df = df[
    df["latitude"].between(-90, 90)
    & df["longitude"].between(-180, 360)
].copy()

# Normalize longitude to [-180, 180].

df["longitude"] = (
    (df["longitude"] + 180) % 360
) - 180

df["observation_date"] = (
    df["observation_date"].dt.normalize()
)

print("Valid observations:", len(df))


# ============================================================
# TEMPORAL COVERAGE ANALYSIS
# ============================================================

print("\n========== TEMPORAL COVERAGE ==========")

before_coverage = df[
    df["observation_date"] < DATASET_START_DATE
]

after_coverage = df[
    df["observation_date"] > DATASET_END_DATE
]

eligible = df[
    df["observation_date"].between(
        DATASET_START_DATE,
        DATASET_END_DATE
    )
].copy()

print("Dataset starts:", DATASET_START_DATE.date())
print("Dataset ends:", DATASET_END_DATE.date())

print(
    "Before temporal coverage:",
    len(before_coverage)
)

print(
    "After temporal coverage:",
    len(after_coverage)
)

print(
    "Eligible observations:",
    len(eligible)
)

if eligible.empty:
    raise ValueError(
        "No observations fall within Copernicus temporal coverage."
    )


# ============================================================
# STRATIFIED SAMPLE SELECTION
# ============================================================

print("\n========== SELECTING SAMPLE ==========")

random.seed(RANDOM_SEED)

eligible["year"] = (
    eligible["observation_date"].dt.year
)

years = sorted(eligible["year"].unique())

sample_indices = []

# First select one observation from every available year.

for year in years:

    year_data = eligible[
        eligible["year"] == year
    ]

    selected_index = random.choice(
        year_data.index.tolist()
    )

    sample_indices.append(selected_index)


# Fill remaining sample slots randomly.

remaining_count = max(
    0,
    SAMPLE_SIZE - len(sample_indices)
)

remaining_data = eligible.drop(
    index=sample_indices
)

if remaining_count > 0 and not remaining_data.empty:

    extra_count = min(
        remaining_count,
        len(remaining_data)
    )

    extra_indices = random.sample(
        remaining_data.index.tolist(),
        extra_count
    )

    sample_indices.extend(extra_indices)


sample_df = eligible.loc[
    sample_indices
].copy()

sample_df = sample_df.sample(
    frac=1,
    random_state=RANDOM_SEED
).reset_index(drop=True)

print("Available years:", len(years))
print("Sample size:", len(sample_df))


# ============================================================
# COPERNICUS API REQUEST FUNCTION
# ============================================================

def fetch_chlorophyll(latitude, longitude, observation_date):

    try:

        date_string = observation_date.strftime(
            "%Y-%m-%d"
        )

        result = copernicusmarine.read_dataframe(

            dataset_id=DATASET_ID,

            variables=[VARIABLE],

            minimum_longitude=float(longitude),
            maximum_longitude=float(longitude),

            minimum_latitude=float(latitude),
            maximum_latitude=float(latitude),

            start_datetime=date_string,
            end_datetime=date_string,

            coordinates_selection_method="nearest",

            disable_progress_bar=True
        )

        if result is None or result.empty:

            return {
                "chlorophyll_a": np.nan,
                "status": "NO_DATA_RETURNED",
                "returned_latitude": np.nan,
                "returned_longitude": np.nan
            }

        # Extract CHL values.

        if VARIABLE in result.columns:

            values = pd.to_numeric(
                result[VARIABLE],
                errors="coerce"
            )

        elif "value" in result.columns:

            values = pd.to_numeric(
                result["value"],
                errors="coerce"
            )

        else:

            return {
                "chlorophyll_a": np.nan,
                "status": "VARIABLE_NOT_FOUND",
                "returned_latitude": np.nan,
                "returned_longitude": np.nan
            }

        valid_values = values[
            np.isfinite(values)
        ]

        if valid_values.empty:

            status = "MISSING_GRID_VALUE"
            chlorophyll = np.nan

        else:

            chlorophyll = float(
                valid_values.iloc[0]
            )

            if chlorophyll > 0:

                status = "SUCCESS"

            else:

                status = "INVALID_NON_POSITIVE_VALUE"
                chlorophyll = np.nan

        # Returned grid coordinates, if available.

        returned_latitude = np.nan
        returned_longitude = np.nan

        if "latitude" in result.columns:

            returned_latitude = float(
                result["latitude"].iloc[0]
            )

        if "longitude" in result.columns:

            returned_longitude = float(
                result["longitude"].iloc[0]
            )

        return {
            "chlorophyll_a": chlorophyll,
            "status": status,
            "returned_latitude": returned_latitude,
            "returned_longitude": returned_longitude
        }

    except Exception as error:

        return {
            "chlorophyll_a": np.nan,
            "status": "API_ERROR",
            "returned_latitude": np.nan,
            "returned_longitude": np.nan,
            "error_message": str(error)[:500]
        }


# ============================================================
# EXECUTE COVERAGE TEST
# ============================================================

print("\n========== FETCHING CHLOROPHYLL DATA ==========")

results = []

for index, row in sample_df.iterrows():

    observation_id = row["observation_id"]

    latitude = row["latitude"]

    longitude = row["longitude"]

    observation_date = row["observation_date"]

    print(
        f"\nRequest {index + 1}/{len(sample_df)}"
    )

    print(
        f"ID: {observation_id} | "
        f"Date: {observation_date.date()} | "
        f"Lat: {latitude:.4f} | "
        f"Lon: {longitude:.4f}"
    )

    response = fetch_chlorophyll(
        latitude,
        longitude,
        observation_date
    )

    record = {

        "observation_id": observation_id,

        "latitude": latitude,

        "longitude": longitude,

        "observation_date": observation_date,

        "chlorophyll_a": response["chlorophyll_a"],

        "unit": UNIT,

        "dataset": DATASET_ID,

        "variable": VARIABLE,

        "grid_resolution": GRID_RESOLUTION,

        "returned_latitude": response["returned_latitude"],

        "returned_longitude": response["returned_longitude"],

        "status": response["status"],

        "error_message": response.get(
            "error_message",
            ""
        )
    }

    results.append(record)

    print(
        "Status:",
        response["status"]
    )

    if response["status"] == "SUCCESS":

        print(
            "CHL:",
            response["chlorophyll_a"],
            UNIT
        )

    time.sleep(REQUEST_DELAY)


# ============================================================
# SAVE RESULTS
# ============================================================

print("\n========== SAVING RESULTS ==========")

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_CSV,
    index=False
)

print("CSV saved:", OUTPUT_CSV)


# ============================================================
# COVERAGE SUMMARY
# ============================================================

print("\n========== COVERAGE SUMMARY ==========")

total_sampled = len(results_df)

successful = (
    results_df["status"] == "SUCCESS"
).sum()

missing_values = (
    results_df["status"] == "MISSING_GRID_VALUE"
).sum()

no_data = (
    results_df["status"] == "NO_DATA_RETURNED"
).sum()

api_errors = (
    results_df["status"] == "API_ERROR"
).sum()

variable_errors = (
    results_df["status"] == "VARIABLE_NOT_FOUND"
).sum()

invalid_values = (
    results_df["status"] == "INVALID_NON_POSITIVE_VALUE"
).sum()

coverage_percentage = (
    successful / total_sampled * 100
    if total_sampled > 0
    else 0
)

summary = f"""
===========================================================
BLUEFIN COPERNICUS CHLOROPHYLL-A COVERAGE REPORT
===========================================================

Dataset:
{DATASET_ID}

Variable:
{VARIABLE}

Grid Resolution:
{GRID_RESOLUTION}

Unit:
{UNIT}

Temporal Coverage:
{DATASET_START_DATE.date()} to {DATASET_END_DATE.date()}

-----------------------------------------------------------
INPUT DATA
-----------------------------------------------------------

Total valid enrichment targets:
{len(df)}

Before temporal coverage:
{len(before_coverage)}

After temporal coverage:
{len(after_coverage)}

Eligible observations:
{len(eligible)}

-----------------------------------------------------------
SAMPLE TEST
-----------------------------------------------------------

Total sampled:
{total_sampled}

Successful retrievals:
{successful}

Missing grid values:
{missing_values}

No data returned:
{no_data}

API errors:
{api_errors}

Variable errors:
{variable_errors}

Invalid non-positive values:
{invalid_values}

-----------------------------------------------------------
CHLOROPHYLL COVERAGE
-----------------------------------------------------------

Sample coverage:
{coverage_percentage:.2f}%

-----------------------------------------------------------
IMPORTANT
-----------------------------------------------------------

This percentage represents only the tested sample.

It must not be treated as the coverage percentage
of all eligible observations.

No missing values were imputed.

-----------------------------------------------------------
OUTPUT
-----------------------------------------------------------

{OUTPUT_CSV}

===========================================================
"""

print(summary)

with open(
    SUMMARY_FILE,
    "w",
    encoding="utf-8"
) as file:

    file.write(summary)

print("Summary saved:", SUMMARY_FILE)

print("\nCOPERNICUS COVERAGE TEST COMPLETED.")