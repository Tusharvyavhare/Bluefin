import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import copernicusmarine


# ============================================================
# BLUEFIN COPERNICUS CHLOROPHYLL-A ENRICHMENT
# ============================================================

print("\n" + "=" * 70)
print("BLUEFIN COPERNICUS CHLOROPHYLL-A ENRICHMENT")
print("=" * 70)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "bluefin_environmental_enrichment_targets.csv"
)

TEST_FILE = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "evaluation"
    / "environmental_source_test"
    / "copernicus_chlorophyll_coverage_test.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "environmental_enrichment"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHECKPOINT_FILE = (
    OUTPUT_DIR
    / "copernicus_chlorophyll_checkpoint.csv"
)

FINAL_FILE = (
    OUTPUT_DIR
    / "copernicus_chlorophyll_enrichment.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR
    / "copernicus_chlorophyll_enrichment_summary.txt"
)


DATASET_ID = (
    "cmems_obs-oc_glo_bgc-plankton_my_l4-gapfree-multi-4km_P1D"
)

VARIABLE = "CHL"

DATASET_START = pd.Timestamp("1997-09-06")

DATASET_END = pd.Timestamp("2026-12-15")

UNIT = "mg m-3"

GRID_RESOLUTION = "4 km"


# ============================================================
# EXECUTION CONTROL
# ============================================================

# Start with 100 new requests.
# Run the script again to continue with the next 100.
# Set to None only when you are ready to process everything.

MAX_NEW_REQUESTS = 100

CHECKPOINT_INTERVAL = 10

MAX_RETRIES = 3

REQUEST_DELAY = 1.0

RANDOM_SEED = 42


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def normalize_date(value):

    return pd.Timestamp(value).normalize()


def create_cache_key(latitude, longitude, observation_date):

    date_value = normalize_date(
        observation_date
    ).strftime("%Y-%m-%d")

    return (
        f"{date_value}|"
        f"{float(latitude):.6f}|"
        f"{float(longitude):.6f}"
    )


def safe_float(value):

    try:

        value = float(value)

        if np.isfinite(value):
            return value

        return np.nan

    except (TypeError, ValueError):

        return np.nan


# ============================================================
# LOAD INPUT DATA
# ============================================================

print("\n========== LOADING INPUT DATA ==========")

if not INPUT_FILE.exists():

    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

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
        f"Missing columns: {missing_columns}"
    )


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
).dt.tz_convert(None).dt.normalize()


df = df.dropna(
    subset=[
        "observation_id",
        "latitude",
        "longitude",
        "observation_date"
    ]
).copy()


df = df[
    df["latitude"].between(-90, 90)
    & df["longitude"].between(-180, 360)
].copy()


df["longitude"] = (
    (df["longitude"] + 180) % 360
) - 180


print("Total valid targets:", len(df))


# ============================================================
# TEMPORAL FILTERING
# ============================================================

print("\n========== TEMPORAL FILTERING ==========")

before_coverage = df[
    df["observation_date"] < DATASET_START
]

after_coverage = df[
    df["observation_date"] > DATASET_END
]

eligible = df[
    df["observation_date"].between(
        DATASET_START,
        DATASET_END
    )
].copy()


print("Before coverage:", len(before_coverage))

print("After coverage:", len(after_coverage))

print("Eligible observations:", len(eligible))


# ============================================================
# CREATE CACHE
# ============================================================

print("\n========== LOADING EXISTING CACHE ==========")

cache = {}


def add_to_cache(record):

    key = create_cache_key(
        record["latitude"],
        record["longitude"],
        record["observation_date"]
    )

    cache[key] = record


# Load previous checkpoint.

if CHECKPOINT_FILE.exists():

    checkpoint_df = pd.read_csv(
        CHECKPOINT_FILE
    )

    checkpoint_df["observation_date"] = pd.to_datetime(
        checkpoint_df["observation_date"],
        errors="coerce"
    )

    for _, row in checkpoint_df.iterrows():

        add_to_cache(row.to_dict())

    print(
        "Checkpoint records loaded:",
        len(checkpoint_df)
    )


# Load the earlier 60-observation test results.

if TEST_FILE.exists():

    test_df = pd.read_csv(TEST_FILE)

    test_df["observation_date"] = pd.to_datetime(
        test_df["observation_date"],
        errors="coerce"
    )

    for _, row in test_df.iterrows():

        if pd.notna(row.get("observation_date")):

            add_to_cache(row.to_dict())

    print(
        "Coverage-test records loaded:",
        len(test_df)
    )


print("Total cached unique locations:", len(cache))


# ============================================================
# IDENTIFY PENDING OBSERVATIONS
# ============================================================

print("\n========== IDENTIFYING PENDING TARGETS ==========")

eligible["cache_key"] = eligible.apply(

    lambda row: create_cache_key(
        row["latitude"],
        row["longitude"],
        row["observation_date"]
    ),

    axis=1
)


# Each unique location/date requires only one request.

unique_targets = eligible.drop_duplicates(
    subset=["cache_key"]
).copy()


pending = unique_targets[
    ~unique_targets["cache_key"].isin(cache.keys())
].copy()


print("Unique eligible targets:", len(unique_targets))

print("Already cached:", len(unique_targets) - len(pending))

print("Pending requests:", len(pending))


# ============================================================
# SELECT REQUEST BATCH
# ============================================================

pending = pending.sort_values(
    by="observation_date"
).reset_index(drop=True)


if MAX_NEW_REQUESTS is not None:

    request_batch = pending.head(
        MAX_NEW_REQUESTS
    ).copy()

else:

    request_batch = pending.copy()


print("\n========== REQUEST BATCH ==========")

print("Requests scheduled:", len(request_batch))


# ============================================================
# FETCH CHLOROPHYLL
# ============================================================

def fetch_chlorophyll(latitude, longitude, observation_date):

    date_string = normalize_date(
        observation_date
    ).strftime("%Y-%m-%d")


    for attempt in range(1, MAX_RETRIES + 1):

        try:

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
                    "status": "NO_DATA_RETURNED"
                }


            if VARIABLE not in result.columns:

                return {
                    "chlorophyll_a": np.nan,
                    "status": "VARIABLE_NOT_FOUND"
                }


            values = pd.to_numeric(
                result[VARIABLE],
                errors="coerce"
            )

            values = values[
                np.isfinite(values)
            ]


            if values.empty:

                return {
                    "chlorophyll_a": np.nan,
                    "status": "MISSING_GRID_VALUE"
                }


            value = float(
                values.iloc[0]
            )


            if value <= 0:

                return {
                    "chlorophyll_a": np.nan,
                    "status": "INVALID_NON_POSITIVE_VALUE"
                }


            return {
                "chlorophyll_a": value,
                "status": "SUCCESS"
            }


        except Exception as error:

            print(
                f"Attempt {attempt}/{MAX_RETRIES} failed:",
                str(error)[:250]
            )

            if attempt < MAX_RETRIES:

                time.sleep(
                    attempt * 5
                )

            else:

                return {
                    "chlorophyll_a": np.nan,
                    "status": "API_ERROR",
                    "error_message": str(error)[:500]
                }


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint():

    records = list(
        cache.values()
    )

    if not records:
        return

    checkpoint_df = pd.DataFrame(
        records
    )

    checkpoint_df.to_csv(
        CHECKPOINT_FILE,
        index=False
    )

    print(
        "\nCheckpoint saved:",
        len(checkpoint_df),
        "records"
    )


# ============================================================
# PROCESS REQUESTS
# ============================================================

print("\n========== PROCESSING REQUESTS ==========")

successful_requests = 0

missing_requests = 0

failed_requests = 0


for index, row in request_batch.iterrows():

    print(
        f"\nRequest {index + 1}/{len(request_batch)}"
    )

    observation_id = row["observation_id"]

    latitude = row["latitude"]

    longitude = row["longitude"]

    observation_date = row["observation_date"]


    print("Observation ID:", observation_id)

    print("Date:", observation_date.date())

    print(
        f"Coordinates: {latitude:.5f}, {longitude:.5f}"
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

        "source": "Copernicus Marine",

        "dataset": DATASET_ID,

        "variable": VARIABLE,

        "grid_resolution": GRID_RESOLUTION,

        "status": response["status"],

        "error_message": response.get(
            "error_message",
            ""
        )

    }


    add_to_cache(record)


    if response["status"] == "SUCCESS":

        successful_requests += 1

        print(
            "CHL:",
            response["chlorophyll_a"],
            UNIT
        )

    elif response["status"] in [
        "MISSING_GRID_VALUE",
        "NO_DATA_RETURNED"
    ]:

        missing_requests += 1

        print(
            "Status:",
            response["status"]
        )

    else:

        failed_requests += 1

        print(
            "Status:",
            response["status"]
        )


    # Save progress regularly.

    if (index + 1) % CHECKPOINT_INTERVAL == 0:

        save_checkpoint()


    time.sleep(
        REQUEST_DELAY
    )


# Final checkpoint.

save_checkpoint()


# ============================================================
# BUILD FINAL OBSERVATION-LEVEL DATASET
# ============================================================

print("\n========== BUILDING FINAL DATASET ==========")


cache_df = pd.DataFrame(
    list(cache.values())
)


if not cache_df.empty:

    cache_df["cache_key"] = cache_df.apply(

        lambda row: create_cache_key(
            row["latitude"],
            row["longitude"],
            row["observation_date"]
        ),

        axis=1
    )


lookup = cache_df.set_index(
    "cache_key"
).to_dict("index")


final_records = []


for _, row in eligible.iterrows():

    key = row["cache_key"]

    record = lookup.get(key)


    if record is None:

        status = "NOT_YET_PROCESSED"

        chlorophyll = np.nan

    else:

        status = record["status"]

        chlorophyll = safe_float(
            record["chlorophyll_a"]
        )


    final_records.append({

        "observation_id": row["observation_id"],

        "latitude": row["latitude"],

        "longitude": row["longitude"],

        "observation_date": row["observation_date"],

        "chlorophyll_a": chlorophyll,

        "unit": UNIT,

        "source": "Copernicus Marine",

        "dataset": DATASET_ID,

        "variable": VARIABLE,

        "grid_resolution": GRID_RESOLUTION,

        "quality_flag": status

    })


final_df = pd.DataFrame(
    final_records
)


# Include observations outside dataset temporal coverage.

outside_records = []


for _, row in pd.concat(
    [before_coverage, after_coverage]
).iterrows():

    outside_records.append({

        "observation_id": row["observation_id"],

        "latitude": row["latitude"],

        "longitude": row["longitude"],

        "observation_date": row["observation_date"],

        "chlorophyll_a": np.nan,

        "unit": UNIT,

        "source": "Copernicus Marine",

        "dataset": DATASET_ID,

        "variable": VARIABLE,

        "grid_resolution": GRID_RESOLUTION,

        "quality_flag": "OUTSIDE_TEMPORAL_COVERAGE"

    })


if outside_records:

    final_df = pd.concat(
        [
            final_df,
            pd.DataFrame(outside_records)
        ],
        ignore_index=True
    )


# ============================================================
# SAVE FINAL OUTPUT
# ============================================================

final_df.to_csv(
    FINAL_FILE,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")


total_records = len(final_df)

successful = (
    final_df["quality_flag"] == "SUCCESS"
).sum()

missing = final_df["quality_flag"].isin([
    "MISSING_GRID_VALUE",
    "NO_DATA_RETURNED"
]).sum()

not_processed = (
    final_df["quality_flag"] == "NOT_YET_PROCESSED"
).sum()

outside = (
    final_df["quality_flag"] == "OUTSIDE_TEMPORAL_COVERAGE"
).sum()

api_errors = (
    final_df["quality_flag"] == "API_ERROR"
).sum()


coverage = (
    successful / len(eligible) * 100
    if len(eligible) > 0
    else 0
)


summary = f"""
===========================================================
BLUEFIN COPERNICUS CHLOROPHYLL ENRICHMENT REPORT
===========================================================

Dataset:
{DATASET_ID}

Variable:
{VARIABLE}

Resolution:
{GRID_RESOLUTION}

Unit:
{UNIT}

-----------------------------------------------------------
INPUT
-----------------------------------------------------------

Total valid enrichment targets:
{len(df)}

Eligible observations:
{len(eligible)}

Outside temporal coverage:
{outside}

-----------------------------------------------------------
PROCESSING
-----------------------------------------------------------

Requests scheduled this run:
{len(request_batch)}

Successful requests this run:
{successful_requests}

Missing requests this run:
{missing_requests}

Failed requests this run:
{failed_requests}

Total cached unique locations:
{len(cache)}

-----------------------------------------------------------
CURRENT DATASET STATUS
-----------------------------------------------------------

Total output observations:
{total_records}

Successful CHL observations:
{successful}

Missing CHL observations:
{missing}

API errors:
{api_errors}

Not yet processed:
{not_processed}

Outside temporal coverage:
{outside}

Current eligible-target coverage:
{coverage:.2f}%

-----------------------------------------------------------
OUTPUT FILES
-----------------------------------------------------------

Checkpoint:
{CHECKPOINT_FILE}

Final dataset:
{FINAL_FILE}

Summary:
{SUMMARY_FILE}

===========================================================
NOTE:
Coverage is calculated against all eligible observations.
Unprocessed records are not counted as successful.
Missing measurements are not imputed.
===========================================================
"""


print(summary)


with open(
    SUMMARY_FILE,
    "w",
    encoding="utf-8"
) as file:

    file.write(summary)


print("\nCOPERNICUS ENRICHMENT RUN COMPLETED.")