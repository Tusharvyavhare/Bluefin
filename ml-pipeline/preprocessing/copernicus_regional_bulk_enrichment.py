import pandas as pd
import numpy as np
import xarray as xr
import copernicusmarine

from pathlib import Path
from datetime import datetime
import time
import warnings

warnings.filterwarnings("ignore")


# ============================================================
# BLUEFIN MONTHLY REGIONAL CHLOROPHYLL ENRICHMENT
# ============================================================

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
    / "environmental_enrichment"
)

OLD_CHECKPOINT = (
    OUTPUT_DIR / "copernicus_chlorophyll_checkpoint.csv"
)

REGIONAL_CHECKPOINT = (
    OUTPUT_DIR / "copernicus_chlorophyll_regional_checkpoint.csv"
)

OUTPUT_FILE = (
    OUTPUT_DIR / "copernicus_chlorophyll_monthly_enrichment.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR / "copernicus_chlorophyll_monthly_summary.txt"
)

FAILED_FILE = (
    OUTPUT_DIR / "copernicus_monthly_failed_batches.csv"
)


# ============================================================
# COPERNICUS CONFIGURATION
# ============================================================

DATASET_ID = (
    "cmems_obs-oc_glo_bgc-plankton_my_l4-gapfree-multi-4km_P1D"
)

DATASET_VERSION = "202611"

VARIABLE = "CHL"

UNIT = "mg m-3"

START_COVERAGE = pd.Timestamp("1997-09-06")

END_COVERAGE = pd.Timestamp("2026-12-15")


# ============================================================
# PROCESSING CONFIGURATION
# ============================================================

TILE_SIZE = 5.0

MARGIN = 0.08

MAX_RETRIES = 3

RETRY_DELAY = 5

REQUEST_DELAY = 0.5

# None = process all pending batches.
# For a limited test, set this to 5.
MAX_BATCHES_PER_RUN = None


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


print("\n" + "=" * 70)
print("BLUEFIN MONTHLY REGIONAL CHLOROPHYLL ENRICHMENT")
print("=" * 70)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def normalize_longitude(values):

    return ((values + 180) % 360) - 180


def make_key(date, latitude, longitude):

    return (
        pd.Timestamp(date).strftime("%Y-%m-%d"),
        round(float(latitude), 6),
        round(float(longitude), 6)
    )


def identify_column(df, candidates):

    lookup = {
        str(column).lower().strip(): column
        for column in df.columns
    }

    for candidate in candidates:

        if candidate.lower() in lookup:

            return lookup[candidate.lower()]

    return None


def is_valid_value(value):

    try:

        return (
            pd.notna(value)
            and np.isfinite(float(value))
            and float(value) > 0
        )

    except (TypeError, ValueError):

        return False


# ============================================================
# LOAD EXISTING CHECKPOINTS
# ============================================================

def load_cache():

    cache = {}

    checkpoint_files = [
        OLD_CHECKPOINT,
        REGIONAL_CHECKPOINT
    ]

    for file in checkpoint_files:

        if not file.exists():

            print("\nCheckpoint not found:", file.name)

            continue

        print("\nLoading checkpoint:", file.name)

        raw = pd.read_csv(file)

        date_col = identify_column(
            raw,
            [
                "observation_date",
                "measurement_date",
                "date",
                "time"
            ]
        )

        lat_col = identify_column(
            raw,
            [
                "latitude",
                "lat"
            ]
        )

        lon_col = identify_column(
            raw,
            [
                "longitude",
                "lon"
            ]
        )

        value_col = identify_column(
            raw,
            [
                "chlorophyll_a",
                "copernicus_chlorophyll_a",
                "chl",
                "value"
            ]
        )

        quality_col = identify_column(
            raw,
            [
                "quality_flag",
                "status"
            ]
        )

        if not all([
            date_col,
            lat_col,
            lon_col,
            value_col
        ]):

            print(
                "Incompatible checkpoint format:",
                file.name
            )

            continue

        raw[date_col] = pd.to_datetime(
            raw[date_col],
            errors="coerce",
            utc=True
        ).dt.tz_convert(None).dt.normalize()

        raw[lat_col] = pd.to_numeric(
            raw[lat_col],
            errors="coerce"
        )

        raw[lon_col] = pd.to_numeric(
            raw[lon_col],
            errors="coerce"
        )

        raw[lon_col] = normalize_longitude(
            raw[lon_col]
        )

        raw[value_col] = pd.to_numeric(
            raw[value_col],
            errors="coerce"
        )

        raw = raw.dropna(
            subset=[
                date_col,
                lat_col,
                lon_col
            ]
        )

        for _, row in raw.iterrows():

            key = make_key(
                row[date_col],
                row[lat_col],
                row[lon_col]
            )

            value = row[value_col]

            quality = (
                str(row[quality_col])
                if quality_col and pd.notna(row[quality_col])
                else "UNKNOWN"
            )

            record = {

                "observation_date": key[0],

                "latitude": key[1],

                "longitude": key[2],

                "chlorophyll_a": value,

                "quality_flag": quality,

                "dataset_id": DATASET_ID,

                "dataset_version": DATASET_VERSION,

                "unit": UNIT,

                "fetched_at": datetime.now().isoformat()

            }

            if key not in cache:

                cache[key] = record

            else:

                previous = cache[key]["chlorophyll_a"]

                previous_valid = is_valid_value(previous)

                new_valid = is_valid_value(value)

                # Never replace a valid value with a missing value.
                if new_valid and not previous_valid:

                    cache[key] = record

    print(
        "\nTotal cached records:",
        len(cache)
    )

    return cache


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(cache):

    if not cache:

        return

    checkpoint_df = pd.DataFrame(
        list(cache.values())
    )

    checkpoint_df.to_csv(
        REGIONAL_CHECKPOINT,
        index=False
    )


# ============================================================
# LOAD OBSERVATIONS
# ============================================================

print("\n========== LOADING OBSERVATIONS ==========")

source_df = pd.read_csv(INPUT_FILE)

print(
    "Original observations:",
    len(source_df)
)

source_df["observation_date"] = pd.to_datetime(
    source_df["observation_date"],
    errors="coerce",
    utc=True
).dt.tz_convert(None).dt.normalize()

source_df["latitude"] = pd.to_numeric(
    source_df["latitude"],
    errors="coerce"
)

source_df["longitude"] = pd.to_numeric(
    source_df["longitude"],
    errors="coerce"
)

source_df["longitude"] = normalize_longitude(
    source_df["longitude"]
)

valid_coordinates = source_df.dropna(
    subset=[
        "observation_date",
        "latitude",
        "longitude"
    ]
).copy()

eligible = valid_coordinates[
    valid_coordinates["observation_date"].between(
        START_COVERAGE,
        END_COVERAGE
    )
].copy()

print(
    "Valid observations:",
    len(valid_coordinates)
)

print(
    "Eligible observations:",
    len(eligible)
)


# ============================================================
# PREPARE UNIQUE TARGETS
# ============================================================

print("\n========== PREPARING UNIQUE TARGETS ==========")

targets = eligible[
    [
        "observation_date",
        "latitude",
        "longitude"
    ]
].drop_duplicates().copy()

targets["cache_key"] = targets.apply(
    lambda row: make_key(
        row["observation_date"],
        row["latitude"],
        row["longitude"]
    ),
    axis=1
)

targets = targets.drop_duplicates(
    subset=["cache_key"]
).copy()

print(
    "Unique targets:",
    len(targets)
)


# ============================================================
# LOAD CHECKPOINTS AND IDENTIFY PENDING TARGETS
# ============================================================

print("\n========== LOADING CHECKPOINTS ==========")

cache = load_cache()

pending = targets[
    ~targets["cache_key"].isin(
        cache.keys()
    )
].copy()

print(
    "Cached targets:",
    len(targets) - len(pending)
)

print(
    "Pending targets:",
    len(pending)
)


# ============================================================
# MONTHLY BATCH PLANNING
# ============================================================

print("\n========== MONTHLY BATCH PLANNING ==========")

pending["latitude_tile"] = np.floor(
    pending["latitude"] / TILE_SIZE
).astype(int)

pending["longitude_tile"] = np.floor(
    pending["longitude"] / TILE_SIZE
).astype(int)

pending["year_month"] = (
    pending["observation_date"].dt.strftime("%Y-%m")
)

groups = list(
    pending.groupby(
        [
            "latitude_tile",
            "longitude_tile",
            "year_month"
        ],
        sort=False
    )
)

# Process larger batches first.
groups.sort(
    key=lambda item: len(item[1]),
    reverse=True
)

total_batches = len(groups)

print(
    "Monthly batches:",
    total_batches
)

print(
    "Spatial tile:",
    TILE_SIZE,
    "degrees"
)

print("Temporal grouping: Monthly")


# ============================================================
# REGIONAL COPERNICUS EXTRACTION
# ============================================================

def extract_batch(selected):

    lat_tile = int(
        selected["latitude_tile"].iloc[0]
    )

    lon_tile = int(
        selected["longitude_tile"].iloc[0]
    )

    month = selected["year_month"].iloc[0]

    period = pd.Period(
        month,
        freq="M"
    )

    start_date = max(
        period.start_time,
        START_COVERAGE
    )

    end_date = min(
        period.end_time.normalize(),
        END_COVERAGE
    )

    min_lat = max(
        -90,
        lat_tile * TILE_SIZE - MARGIN
    )

    max_lat = min(
        90,
        (lat_tile + 1) * TILE_SIZE + MARGIN
    )

    min_lon = max(
        -180,
        lon_tile * TILE_SIZE - MARGIN
    )

    max_lon = min(
        180,
        (lon_tile + 1) * TILE_SIZE + MARGIN
    )

    ds = None

    try:

        ds = copernicusmarine.open_dataset(

            dataset_id=DATASET_ID,

            dataset_version=DATASET_VERSION,

            variables=[VARIABLE],

            minimum_longitude=min_lon,

            maximum_longitude=max_lon,

            minimum_latitude=min_lat,

            maximum_latitude=max_lat,

            start_datetime=start_date.strftime("%Y-%m-%d"),

            end_datetime=end_date.strftime("%Y-%m-%d"),

            coordinates_selection_method="nearest"

        )

        if VARIABLE not in ds.data_vars:

            raise ValueError(
                f"{VARIABLE} variable not found."
            )

        time_name = "time"

        lat_name = (
            "latitude"
            if "latitude" in ds.coords
            else "lat"
        )

        lon_name = (
            "longitude"
            if "longitude" in ds.coords
            else "lon"
        )

        if not all(
            name in ds.coords
            for name in [
                time_name,
                lat_name,
                lon_name
            ]
        ):

            raise ValueError(
                "Dataset coordinate identification failed."
            )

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

        extracted = ds[VARIABLE].sel(

            {
                time_name: times,

                lat_name: latitudes,

                lon_name: longitudes

            },

            method="nearest"

        )

        values = extracted.compute().values

        values = np.asarray(
            values,
            dtype=float
        ).reshape(-1)

        if len(values) != len(selected):

            raise ValueError(
                "Extracted values do not match requested points."
            )

        results = []

        for (_, row), value in zip(
            selected.iterrows(),
            values
        ):

            valid = is_valid_value(value)

            results.append({

                "observation_date": row["observation_date"],

                "latitude": row["latitude"],

                "longitude": row["longitude"],

                "chlorophyll_a": (
                    float(value)
                    if valid
                    else np.nan
                ),

                "quality_flag": (
                    "VALID"
                    if valid
                    else "MISSING_GRID_VALUE"
                ),

                "dataset_id": DATASET_ID,

                "dataset_version": DATASET_VERSION,

                "unit": UNIT,

                "fetched_at": datetime.now().isoformat()

            })

        return results, None

    except Exception as error:

        return None, str(error)

    finally:

        if ds is not None:

            try:

                ds.close()

            except Exception:

                pass


# ============================================================
# PROCESS MONTHLY BATCHES
# ============================================================

print("\n" + "=" * 70)

print("STARTING MONTHLY REGIONAL EXTRACTION")

print("=" * 70)

successful_batches = 0

failed_batches = 0

missing_values = 0

valid_values = 0

failed_records = []

start_time = time.time()

for batch_number, (group_key, selected) in enumerate(
    groups,
    start=1
):

    if (
        MAX_BATCHES_PER_RUN is not None
        and batch_number > MAX_BATCHES_PER_RUN
    ):

        print("\nBatch limit reached.")

        break

    lat_tile, lon_tile, month = group_key

    print("\n" + "-" * 65)

    print(
        f"BATCH {batch_number}/{total_batches}"
    )

    print("Month:", month)

    print(
        "Spatial tile:",
        lat_tile,
        lon_tile
    )

    print(
        "Points:",
        len(selected)
    )

    results = None

    last_error = None

    for attempt in range(
        1,
        MAX_RETRIES + 1
    ):

        print(
            f"Attempt {attempt}/{MAX_RETRIES}"
        )

        results, last_error = extract_batch(
            selected
        )

        if results is not None:

            break

        print(
            "Extraction error:",
            last_error
        )

        if attempt < MAX_RETRIES:

            wait_time = RETRY_DELAY * attempt

            print(
                "Retrying after",
                wait_time,
                "seconds..."
            )

            time.sleep(wait_time)

    if results is not None:

        batch_valid = 0

        batch_missing = 0

        for record in results:

            key = make_key(

                record["observation_date"],

                record["latitude"],

                record["longitude"]

            )

            # Preserve existing valid measurements.
            if (
                key not in cache
                or (
                    is_valid_value(record["chlorophyll_a"])
                    and not is_valid_value(
                        cache[key]["chlorophyll_a"]
                    )
                )
            ):

                cache[key] = record

            if record["quality_flag"] == "VALID":

                batch_valid += 1

            else:

                batch_missing += 1

        successful_batches += 1

        valid_values += batch_valid

        missing_values += batch_missing

        print(
            "Valid values:",
            batch_valid
        )

        print(
            "Missing values:",
            batch_missing
        )

    else:

        failed_batches += 1

        print("BATCH FAILED")

        failed_records.append({

            "latitude_tile": lat_tile,

            "longitude_tile": lon_tile,

            "year_month": month,

            "points": len(selected),

            "error": str(last_error)

        })

    # Save progress after every batch.
    save_checkpoint(cache)

    elapsed = (
        time.time() - start_time
    ) / 60

    print(
        "Checkpoint records:",
        len(cache)
    )

    print(
        "Elapsed minutes:",
        round(elapsed, 2)
    )

    print(
        "Completed batches:",
        batch_number,
        "/",
        total_batches
    )

    time.sleep(REQUEST_DELAY)


# ============================================================
# FINAL CHECKPOINT
# ============================================================

save_checkpoint(cache)


# ============================================================
# BUILD FINAL OUTPUT
# ============================================================

print("\n========== BUILDING FINAL DATASET ==========")

cache_df = pd.DataFrame(
    list(cache.values())
)

if not cache_df.empty:

    cache_df["cache_key"] = cache_df.apply(

        lambda row: make_key(

            row["observation_date"],

            row["latitude"],

            row["longitude"]

        ),

        axis=1

    )

    cache_df = cache_df.drop_duplicates(
        subset=["cache_key"],
        keep="last"
    )

    lookup = cache_df.set_index(
        "cache_key"
    )

    source_df["cache_key"] = source_df.apply(

        lambda row: (

            make_key(

                row["observation_date"],

                row["latitude"],

                row["longitude"]

            )

            if (

                pd.notna(row["observation_date"])

                and pd.notna(row["latitude"])

                and pd.notna(row["longitude"])

            )

            else None

        ),

        axis=1

    )

    source_df["copernicus_chlorophyll_a"] = (
        source_df["cache_key"].map(
            lookup["chlorophyll_a"]
        )
    )

    source_df["chlorophyll_quality_flag"] = (
        source_df["cache_key"]
        .map(lookup["quality_flag"])
        .fillna("NOT_PROCESSED")
    )

else:

    source_df["copernicus_chlorophyll_a"] = np.nan

    source_df["chlorophyll_quality_flag"] = (
        "NOT_PROCESSED"
    )


# Mark records outside temporal coverage.
outside_mask = (

    source_df["observation_date"].isna()

    | ~source_df["observation_date"].between(

        START_COVERAGE,

        END_COVERAGE

    )

)

source_df.loc[
    outside_mask,
    "chlorophyll_quality_flag"
] = "OUTSIDE_TEMPORAL_COVERAGE"


source_df["chlorophyll_unit"] = UNIT

source_df["chlorophyll_dataset"] = DATASET_ID

source_df["chlorophyll_dataset_version"] = DATASET_VERSION


source_df.to_csv(

    OUTPUT_FILE,

    index=False

)


# ============================================================
# SUMMARY
# ============================================================

total = len(source_df)

valid = int(

    (

        source_df["chlorophyll_quality_flag"]

        == "VALID"

    ).sum()

)

missing = int(

    (

        source_df["chlorophyll_quality_flag"]

        == "MISSING_GRID_VALUE"

    ).sum()

)

not_processed = int(

    (

        source_df["chlorophyll_quality_flag"]

        == "NOT_PROCESSED"

    ).sum()

)

outside = int(

    (

        source_df["chlorophyll_quality_flag"]

        == "OUTSIDE_TEMPORAL_COVERAGE"

    ).sum()

)

eligible_count = total - outside

coverage = (

    valid / eligible_count * 100

    if eligible_count > 0

    else 0

)

elapsed = (
    time.time() - start_time
) / 60


summary = f"""

=================================================================
BLUEFIN MONTHLY CHLOROPHYLL ENRICHMENT SUMMARY
=================================================================

Dataset: {DATASET_ID}

Version: {DATASET_VERSION}

Variable: {VARIABLE}

Unit: {UNIT}

Spatial tile: {TILE_SIZE} degrees

Temporal grouping: Monthly

Original observations: {total}

Unique cache records: {len(cache)}

Total monthly batches: {total_batches}

Successful batches: {successful_batches}

Failed batches: {failed_batches}

Valid chlorophyll observations: {valid}

Missing grid values: {missing}

Not processed: {not_processed}

Outside temporal coverage: {outside}

Coverage: {coverage:.2f}%

Execution time: {elapsed:.2f} minutes

Final output:
{OUTPUT_FILE}

Checkpoint:
{REGIONAL_CHECKPOINT}

"""


print(summary)

SUMMARY_FILE.write_text(
    summary,
    encoding="utf-8"
)


# ============================================================
# FAILED BATCH REPORT
# ============================================================

if failed_records:

    pd.DataFrame(
        failed_records
    ).to_csv(
        FAILED_FILE,
        index=False
    )

    print(
        "\nFailed batch report:",
        FAILED_FILE
    )


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 70)

print("MONTHLY REGIONAL ENRICHMENT RUN COMPLETED")

print("=" * 70)

print(
    "Final output:",
    OUTPUT_FILE
)

print(
    "Checkpoint:",
    REGIONAL_CHECKPOINT
)

print(
    "Summary:",
    SUMMARY_FILE
)

print(
    "Valid coverage:",
    round(coverage, 2),
    "%"
)

print(
    "Successful batches:",
    successful_batches
)

print(
    "Failed batches:",
    failed_batches
)