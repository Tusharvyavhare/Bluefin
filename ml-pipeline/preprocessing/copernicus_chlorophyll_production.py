"""
BLUEFIN PRODUCTION COPERNICUS CHLOROPHYLL ENRICHMENT

Features:
1. Copernicus Marine regional NetCDF downloads.
2. Adaptive consecutive-month batching.
3. 5-degree spatial tiles.
4. Local Xarray vectorized extraction.
5. Checkpoint recovery.
6. Duplicate target handling.
7. Observation-level output for all original records.
8. Failed batch reporting.

Run:
python .\ml-pipeline\preprocessing\copernicus_chlorophyll_production.py
"""

from __future__ import annotations

import calendar
import time
import traceback
from datetime import datetime
from pathlib import Path

import copernicusmarine
import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "ml-pipeline" / "data"

ENRICHMENT_DIR = DATA_DIR / "environmental_enrichment"

DOWNLOAD_DIR = ENRICHMENT_DIR / "copernicus_production_downloads"

INPUT_FILE = DATA_DIR / "bluefin_environmental_enrichment_targets.csv"

# Existing checkpoints are read-only.
OLD_CHECKPOINT = (
    ENRICHMENT_DIR / "copernicus_chlorophyll_checkpoint.csv"
)

REGIONAL_CHECKPOINT = (
    ENRICHMENT_DIR / "copernicus_chlorophyll_regional_checkpoint.csv"
)

# New production files.
PRODUCTION_CHECKPOINT = (
    ENRICHMENT_DIR / "copernicus_chlorophyll_production_checkpoint.csv"
)

OUTPUT_FILE = (
    ENRICHMENT_DIR / "copernicus_chlorophyll_production_enriched.csv"
)

SUMMARY_FILE = (
    ENRICHMENT_DIR / "copernicus_chlorophyll_production_summary.txt"
)

FAILED_FILE = (
    ENRICHMENT_DIR / "copernicus_chlorophyll_production_failed_batches.csv"
)

DATASET_ID = (
    "cmems_obs-oc_glo_bgc-plankton_my_l4-gapfree-multi-4km_P1D"
)

DATASET_VERSION = "202611"

VARIABLE = "CHL"

UNIT = "mg m-3"

START_COVERAGE = pd.Timestamp("1997-09-06")

END_COVERAGE = pd.Timestamp("2026-12-18")

TILE_SIZE = 5.0

MARGIN = 0.08

MAX_RETRIES = 3

RETRY_DELAY_SECONDS = 8

REQUEST_DELAY_SECONDS = 0.5

# First test with 2 batches.
# Change to None after verifying the trial.
MAX_BATCHES_PER_RUN = 2

KEEP_NETCDF_FILES = True


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def normalize_longitude(value):

    return ((float(value) + 180.0) % 360.0) - 180.0


def make_key(date_value, latitude, longitude):

    date_value = pd.Timestamp(date_value).strftime("%Y-%m-%d")

    return (
        date_value,
        round(float(latitude), 6),
        round(normalize_longitude(longitude), 6),
    )


def valid_chl(value):

    try:

        value = float(value)

        return np.isfinite(value) and value > 0

    except (TypeError, ValueError):

        return False


def find_column(df, candidates):

    lookup = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    for candidate in candidates:

        if candidate.lower() in lookup:

            return lookup[candidate.lower()]

    return None


def atomic_write_csv(df, path):

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_name(
        path.stem + ".tmp" + path.suffix
    )

    df.to_csv(temporary, index=False)

    temporary.replace(path)


def month_start(year, month):

    return pd.Timestamp(
        year=year,
        month=month,
        day=1
    )


def month_end(year, month):

    last_day = calendar.monthrange(year, month)[1]

    return pd.Timestamp(
        year=year,
        month=month,
        day=last_day,
        hour=23,
        minute=59,
        second=59
    )


# ============================================================
# 3. CHECKPOINT LOADING
# ============================================================

def load_checkpoint_file(path, cache):

    if not path.exists():

        print(
            f"Checkpoint not found: {path.name}"
        )

        return 0

    try:

        df = pd.read_csv(path)

    except Exception as exc:

        print(
            f"WARNING: Could not read {path.name}: {exc}"
        )

        return 0

    date_col = find_column(
        df,
        ["observation_date", "date", "time"]
    )

    lat_col = find_column(
        df,
        ["latitude", "lat"]
    )

    lon_col = find_column(
        df,
        ["longitude", "lon", "long"]
    )

    value_col = find_column(
        df,
        ["chlorophyll_a", "chl", "CHL", "value"]
    )

    if not all([
        date_col,
        lat_col,
        lon_col,
        value_col
    ]):

        print(
            f"Required columns missing in {path.name}"
        )

        return 0

    quality_col = find_column(
        df,
        ["quality_flag", "status"]
    )

    dataset_col = find_column(
        df,
        ["dataset_id", "dataset"]
    )

    version_col = find_column(
        df,
        ["dataset_version", "version"]
    )

    unit_col = find_column(
        df,
        ["unit", "units"]
    )

    fetched_col = find_column(
        df,
        ["fetched_at"]
    )

    loaded = 0

    for _, row in df.iterrows():

        try:

            date_value = pd.to_datetime(
                row[date_col],
                utc=True,
                errors="coerce"
            )

            if pd.isna(date_value):

                continue

            date_value = (
                date_value
                .tz_convert(None)
                .normalize()
            )

            lat = float(row[lat_col])

            lon = normalize_longitude(
                row[lon_col]
            )

            if not (
                -90 <= lat <= 90
                and -180 <= lon <= 180
            ):

                continue

            value = pd.to_numeric(
                row[value_col],
                errors="coerce"
            )

            is_valid = valid_chl(value)

            quality = (
                str(row[quality_col])
                if quality_col and pd.notna(row[quality_col])
                else (
                    "VALID"
                    if is_valid
                    else "MISSING_GRID_VALUE"
                )
            )

            record = {

                "observation_date":
                    date_value.strftime("%Y-%m-%d"),

                "latitude": lat,

                "longitude": lon,

                "chlorophyll_a":
                    float(value) if is_valid else np.nan,

                "quality_flag":
                    "VALID" if is_valid else quality,

                "dataset_id":
                    str(row[dataset_col])
                    if dataset_col and pd.notna(row[dataset_col])
                    else DATASET_ID,

                "dataset_version":
                    str(row[version_col])
                    if version_col and pd.notna(row[version_col])
                    else DATASET_VERSION,

                "unit":
                    str(row[unit_col])
                    if unit_col and pd.notna(row[unit_col])
                    else UNIT,

                "fetched_at":
                    str(row[fetched_col])
                    if fetched_col and pd.notna(row[fetched_col])
                    else "",
            }

            key = make_key(
                date_value,
                lat,
                lon
            )

            previous = cache.get(key)

            # Valid measurements take priority.
            if previous is None or (
                is_valid
                and not valid_chl(
                    previous.get("chlorophyll_a")
                )
            ):

                cache[key] = record

            loaded += 1

        except Exception:

            continue

    print(
        f"Loaded {loaded:,} rows from {path.name}"
    )

    return loaded


def save_production_checkpoint(cache):

    rows = list(cache.values())

    columns = [
        "observation_date",
        "latitude",
        "longitude",
        "chlorophyll_a",
        "quality_flag",
        "dataset_id",
        "dataset_version",
        "unit",
        "fetched_at",
    ]

    df = pd.DataFrame(
        rows,
        columns=columns
    )

    if not df.empty:

        df = df.drop_duplicates(
            subset=[
                "observation_date",
                "latitude",
                "longitude"
            ],
            keep="last"
        )

    atomic_write_csv(
        df,
        PRODUCTION_CHECKPOINT
    )


# ============================================================
# 4. LOAD ORIGINAL OBSERVATIONS
# ============================================================

def load_targets():

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    source = pd.read_csv(INPUT_FILE)

    required = [
        "latitude",
        "longitude",
        "observation_date"
    ]

    missing = [
        col for col in required
        if col not in source.columns
    ]

    if missing:

        raise ValueError(
            f"Missing input columns: {missing}"
        )

    source["observation_date"] = pd.to_datetime(
        source["observation_date"],
        utc=True,
        errors="coerce"
    ).dt.tz_convert(None).dt.normalize()

    source["latitude"] = pd.to_numeric(
        source["latitude"],
        errors="coerce"
    )

    source["longitude"] = pd.to_numeric(
        source["longitude"],
        errors="coerce"
    )

    source["longitude"] = source["longitude"].apply(
        lambda x: normalize_longitude(x)
        if pd.notna(x)
        else np.nan
    )

    valid_coordinates = (
        source["latitude"].between(-90, 90)
        & source["longitude"].between(-180, 180)
    )

    valid_dates = (
        source["observation_date"].notna()
    )

    source["_eligible"] = (
        valid_coordinates
        & valid_dates
        & source["observation_date"].between(
            START_COVERAGE,
            END_COVERAGE
        )
    )

    eligible = source[
        source["_eligible"]
    ].copy()

    eligible["_cache_key"] = eligible.apply(
        lambda row: make_key(
            row["observation_date"],
            row["latitude"],
            row["longitude"]
        ),
        axis=1
    )

    # Extract only once per unique daily coordinate.
    unique_targets = eligible.drop_duplicates(
        subset=["_cache_key"],
        keep="first"
    ).copy()

    unique_targets["year"] = (
        unique_targets["observation_date"].dt.year
    )

    unique_targets["month"] = (
        unique_targets["observation_date"].dt.month
    )

    unique_targets["lat_tile"] = (
        np.floor(
            unique_targets["latitude"] / TILE_SIZE
        ) * TILE_SIZE
    )

    unique_targets["lon_tile"] = (
        np.floor(
            unique_targets["longitude"] / TILE_SIZE
        ) * TILE_SIZE
    )

    return source, unique_targets


# ============================================================
# 5. ADAPTIVE BATCH GENERATION
# ============================================================

def build_adaptive_batches(pending):

    batches = []

    if pending.empty:

        return batches

    group_columns = [
        "lat_tile",
        "lon_tile",
        "year"
    ]

    for (
        lat_tile,
        lon_tile,
        year
    ), tile_df in pending.groupby(
        group_columns,
        sort=False
    ):

        months = sorted(
            tile_df["month"].unique().tolist()
        )

        runs = []

        current = []

        for month in months:

            if (
                not current
                or month == current[-1] + 1
            ):

                current.append(month)

            else:

                runs.append(current)

                current = [month]

        if current:

            runs.append(current)

        for run_months in runs:

            selected = tile_df[
                tile_df["month"].isin(run_months)
            ].copy()

            batches.append({

                "lat_tile": float(lat_tile),

                "lon_tile": float(lon_tile),

                "year": int(year),

                "months": run_months,

                "selected": selected,

            })

    # Process larger batches first.
    batches.sort(
        key=lambda item: len(item["selected"]),
        reverse=True
    )

    return batches


# ============================================================
# 6. COPERNICUS NETCDF EXTRACTION
# ============================================================

def coordinate_name(ds, candidates):

    for candidate in candidates:

        if candidate in ds.coords:

            return candidate

        if candidate in ds.variables:

            return candidate

    raise KeyError(
        f"Coordinate not found: {candidates}"
    )


def extract_batch(batch, batch_number):

    selected = batch["selected"]

    lat_tile = batch["lat_tile"]

    lon_tile = batch["lon_tile"]

    year = batch["year"]

    months = batch["months"]

    start_date = month_start(
        year,
        min(months)
    )

    end_date = month_end(
        year,
        max(months)
    )

    min_lat = max(
        -90.0,
        lat_tile - MARGIN
    )

    max_lat = min(
        90.0,
        lat_tile + TILE_SIZE + MARGIN
    )

    min_lon = max(
        -180.0,
        lon_tile - MARGIN
    )

    max_lon = min(
        180.0,
        lon_tile + TILE_SIZE + MARGIN
    )

    DOWNLOAD_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    month_label = (
        f"{min(months):02d}-{max(months):02d}"
    )

    filename = (
        f"chl_{year}_{month_label}_"
        f"lat{lat_tile:g}_"
        f"lon{lon_tile:g}_"
        f"{batch_number:05d}.nc"
    )

    output_path = DOWNLOAD_DIR / filename

    if output_path.exists():

        output_path.unlink()

    # Proven subset() signature from the successful benchmark.
    copernicusmarine.subset(

        dataset_id=DATASET_ID,

        dataset_version=DATASET_VERSION,

        variables=[VARIABLE],

        minimum_longitude=min_lon,

        maximum_longitude=max_lon,

        minimum_latitude=min_lat,

        maximum_latitude=max_lat,

        start_datetime=start_date.strftime(
            "%Y-%m-%dT00:00:00"
        ),

        end_datetime=end_date.strftime(
            "%Y-%m-%dT23:59:59"
        ),

        output_directory=str(DOWNLOAD_DIR),

        output_filename=output_path.name,

        file_format="netcdf",

        overwrite=True,

        disable_progress_bar=False

    )

    if not output_path.exists():

        raise FileNotFoundError(
            f"NetCDF file not found: {output_path}"
        )

    results = []

    with xr.open_dataset(output_path) as ds:

        if VARIABLE not in ds.variables:

            raise KeyError(
                f"{VARIABLE} missing from NetCDF."
            )

        time_name = coordinate_name(
            ds,
            ["time", " TIME"]
        )

        lat_name = coordinate_name(
            ds,
            ["latitude", "lat", "LATITUDE"]
        )

        lon_name = coordinate_name(
            ds,
            ["longitude", "lon", "LONGITUDE"]
        )

        requested_times = pd.to_datetime(
            selected["observation_date"]
        ).to_numpy(
            dtype="datetime64[ns]"
        )

        requested_lats = (
            selected["latitude"].to_numpy(dtype=float)
        )

        requested_lons = (
            selected["longitude"].to_numpy(dtype=float)
        )

        point_dim = "bluefin_point"

        extracted = ds[VARIABLE].sel(

            {

                time_name: xr.DataArray(
                    requested_times,
                    dims=point_dim
                ),

                lat_name: xr.DataArray(
                    requested_lats,
                    dims=point_dim
                ),

                lon_name: xr.DataArray(
                    requested_lons,
                    dims=point_dim
                ),

            },

            method="nearest"

        )

        values = np.asarray(
            extracted.compute().values,
            dtype=float
        ).reshape(-1)

        if len(values) != len(selected):

            raise ValueError(
                f"Expected {len(selected)} values, "
                f"received {len(values)}"
            )

        fetched_at = datetime.now().isoformat(
            timespec="seconds"
        )

        for (_, row), value in zip(
            selected.iterrows(),
            values
        ):

            is_valid = valid_chl(value)

            results.append({

                "observation_date":
                    row["observation_date"].strftime(
                        "%Y-%m-%d"
                    ),

                "latitude":
                    float(row["latitude"]),

                "longitude":
                    float(row["longitude"]),

                "chlorophyll_a":
                    float(value)
                    if is_valid
                    else np.nan,

                "quality_flag":
                    "VALID"
                    if is_valid
                    else "MISSING_GRID_VALUE",

                "dataset_id": DATASET_ID,

                "dataset_version": DATASET_VERSION,

                "unit": UNIT,

                "fetched_at": fetched_at,

            })

    if not KEEP_NETCDF_FILES:

        output_path.unlink(missing_ok=True)

    return results, str(output_path)


# ============================================================
# 7. MAIN PRODUCTION PIPELINE
# ============================================================

def main():

    ENRICHMENT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    DOWNLOAD_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 75)

    print(
        "BLUEFIN PRODUCTION COPERNICUS CHLOROPHYLL ENRICHMENT"
    )

    print("=" * 75)

    print("Dataset:", DATASET_ID)

    print("Version:", DATASET_VERSION)

    print("Variable:", VARIABLE)

    print("Spatial tile:", TILE_SIZE, "degrees")

    print("Batch strategy: Adaptive consecutive months")

    print(
        "Production checkpoint:",
        PRODUCTION_CHECKPOINT
    )

    run_started = time.time()

    # --------------------------------------------------------
    # LOAD OBSERVATIONS
    # --------------------------------------------------------

    source_df, unique_targets = load_targets()

    print("\nOriginal observations:", len(source_df))

    print(
        "Unique eligible targets:",
        len(unique_targets)
    )

    # --------------------------------------------------------
    # LOAD CHECKPOINTS
    # --------------------------------------------------------

    cache = {}

    load_checkpoint_file(
        OLD_CHECKPOINT,
        cache
    )

    load_checkpoint_file(
        REGIONAL_CHECKPOINT,
        cache
    )

    load_checkpoint_file(
        PRODUCTION_CHECKPOINT,
        cache
    )

    valid_cache_count = sum(
        1
        for record in cache.values()
        if valid_chl(
            record.get("chlorophyll_a")
        )
    )

    print(
        "\nMerged unique cache targets:",
        len(cache)
    )

    print(
        "Valid cached values:",
        valid_cache_count
    )

    # --------------------------------------------------------
    # FIND PENDING TARGETS
    # --------------------------------------------------------

    unique_targets["_cache_key"] = (
        unique_targets.apply(
            lambda row: make_key(
                row["observation_date"],
                row["latitude"],
                row["longitude"]
            ),
            axis=1
        )
    )

    valid_keys = {

        key

        for key, record in cache.items()

        if valid_chl(
            record.get("chlorophyll_a")
        )

    }

    pending = unique_targets[
        ~unique_targets["_cache_key"].isin(
            valid_keys
        )
    ].copy()

    print(
        "Targets requiring extraction:",
        len(pending)
    )

    # --------------------------------------------------------
    # CREATE ADAPTIVE BATCHES
    # --------------------------------------------------------

    batches = build_adaptive_batches(
        pending
    )

    total_batches = len(batches)

    print(
        "Adaptive batches:",
        total_batches
    )

    successful_batches = 0

    failed_batches = 0

    newly_valid = 0

    newly_missing = 0

    failed_records = []

    # --------------------------------------------------------
    # PROCESS BATCHES
    # --------------------------------------------------------

    for batch_number, batch in enumerate(
        batches,
        start=1
    ):

        if (
            MAX_BATCHES_PER_RUN is not None
            and batch_number > MAX_BATCHES_PER_RUN
        ):

            print(
                "\nConfigured batch limit reached."
            )

            break

        selected = batch["selected"]

        months = batch["months"]

        print("\n" + "=" * 75)

        print(
            f"BATCH {batch_number}/{total_batches}"
        )

        print(
            f"Latitude tile: {batch['lat_tile']} "
            f"to {batch['lat_tile'] + TILE_SIZE}"
        )

        print(
            f"Longitude tile: {batch['lon_tile']} "
            f"to {batch['lon_tile'] + TILE_SIZE}"
        )

        print(
            f"Period: {batch['year']}-"
            f"{min(months):02d} to "
            f"{batch['year']}-{max(months):02d}"
        )

        print(
            "Targets:",
            len(selected)
        )

        batch_results = None

        last_error = None

        downloaded_file = None

        # ----------------------------------------------------
        # RETRIES
        # ----------------------------------------------------

        for attempt in range(
            1,
            MAX_RETRIES + 1
        ):

            print(
                f"\nAttempt {attempt}/{MAX_RETRIES}"
            )

            try:

                batch_results, downloaded_file = (
                    extract_batch(
                        batch,
                        batch_number
                    )
                )

                last_error = None

                break

            except Exception as exc:

                last_error = (
                    f"{type(exc).__name__}: {exc}"
                )

                print(
                    "Batch error:",
                    last_error
                )

                if attempt < MAX_RETRIES:

                    wait_seconds = (
                        RETRY_DELAY_SECONDS * attempt
                    )

                    print(
                        f"Retrying in {wait_seconds} seconds..."
                    )

                    time.sleep(wait_seconds)

        # ----------------------------------------------------
        # UPDATE CACHE
        # ----------------------------------------------------

        if batch_results is not None:

            batch_valid = 0

            batch_missing = 0

            for record in batch_results:

                key = make_key(
                    record["observation_date"],
                    record["latitude"],
                    record["longitude"]
                )

                existing = cache.get(key)

                incoming_valid = valid_chl(
                    record["chlorophyll_a"]
                )

                existing_valid = (
                    existing is not None
                    and valid_chl(
                        existing.get("chlorophyll_a")
                    )
                )

                # Never overwrite valid data with missing data.
                if (
                    not existing_valid
                    or incoming_valid
                ):

                    cache[key] = record

                if incoming_valid:

                    batch_valid += 1

                else:

                    batch_missing += 1

            successful_batches += 1

            newly_valid += batch_valid

            newly_missing += batch_missing

            print(
                "\nValid CHL values:",
                batch_valid
            )

            print(
                "Missing grid values:",
                batch_missing
            )

            print(
                "Downloaded file:",
                downloaded_file
            )

        else:

            failed_batches += 1

            failed_records.append({

                "batch_number": batch_number,

                "latitude_tile": batch["lat_tile"],

                "longitude_tile": batch["lon_tile"],

                "year": batch["year"],

                "months": ",".join(
                    map(str, months)
                ),

                "points": len(selected),

                "error": last_error,

            })

            print(
                "\nBATCH FAILED. It remains pending for retry."
            )

        # ----------------------------------------------------
        # SAVE CHECKPOINT AFTER EVERY BATCH
        # ----------------------------------------------------

        save_production_checkpoint(
            cache
        )

        elapsed = (
            time.time() - run_started
        ) / 60

        print(
            "\nCheckpoint targets:",
            len(cache)
        )

        print(
            "Elapsed minutes:",
            round(elapsed, 2)
        )

        time.sleep(
            REQUEST_DELAY_SECONDS
        )

    # Final checkpoint.
    save_production_checkpoint(
        cache
    )

    # ========================================================
    # 8. MAP RESULTS TO ALL ORIGINAL OBSERVATIONS
    # ========================================================

    print(
        "\nBuilding final observation-level dataset..."
    )

    output = source_df.copy()

    output["_cache_key"] = None

    valid_rows = (
        output["observation_date"].notna()
        & output["latitude"].notna()
        & output["longitude"].notna()
    )

    output.loc[
        valid_rows,
        "_cache_key"
    ] = output.loc[
        valid_rows
    ].apply(
        lambda row: make_key(
            row["observation_date"],
            row["latitude"],
            row["longitude"]
        ),
        axis=1
    )

    cache_df = pd.DataFrame(
        list(cache.values())
    )

    if not cache_df.empty:

        cache_df["_cache_key"] = (
            cache_df.apply(
                lambda row: make_key(
                    row["observation_date"],
                    row["latitude"],
                    row["longitude"]
                ),
                axis=1
            )
        )

        cache_df = cache_df.drop_duplicates(
            subset=["_cache_key"],
            keep="last"
        )

        cache_lookup = cache_df.set_index(
            "_cache_key"
        )

        output["copernicus_chlorophyll_a"] = (
            output["_cache_key"].map(
                cache_lookup["chlorophyll_a"]
            )
        )

        output["chlorophyll_quality_flag"] = (
            output["_cache_key"]
            .map(cache_lookup["quality_flag"])
            .fillna("NOT_PROCESSED")
        )

        output["chlorophyll_fetched_at"] = (
            output["_cache_key"].map(
                cache_lookup["fetched_at"]
            )
        )

    else:

        output["copernicus_chlorophyll_a"] = np.nan

        output["chlorophyll_quality_flag"] = (
            "NOT_PROCESSED"
        )

        output["chlorophyll_fetched_at"] = np.nan

    # --------------------------------------------------------
    # QUALITY FLAGS
    # --------------------------------------------------------

    outside_mask = (
        output["observation_date"].isna()
        | ~output["observation_date"].between(
            START_COVERAGE,
            END_COVERAGE
        )
    )

    output.loc[
        outside_mask,
        "chlorophyll_quality_flag"
    ] = "OUTSIDE_TEMPORAL_COVERAGE"

    invalid_coordinate_mask = (
        output["latitude"].isna()
        | output["longitude"].isna()
        | ~output["latitude"].between(-90, 90)
        | ~output["longitude"].between(-180, 180)
    )

    output.loc[
        invalid_coordinate_mask,
        "chlorophyll_quality_flag"
    ] = "INVALID_COORDINATES"

    output["chlorophyll_unit"] = UNIT

    output["chlorophyll_dataset"] = DATASET_ID

    output["chlorophyll_dataset_version"] = (
        DATASET_VERSION
    )

    # Remove internal helper columns.
    output.drop(
        columns=["_eligible", "_cache_key"],
        errors="ignore",
        inplace=True
    )

    atomic_write_csv(
        output,
        OUTPUT_FILE
    )

    # ========================================================
    # 9. SUMMARY
    # ========================================================

    total = len(output)

    valid_count = int(
        (
            output["chlorophyll_quality_flag"]
            == "VALID"
        ).sum()
    )

    missing_count = int(
        (
            output["chlorophyll_quality_flag"]
            == "MISSING_GRID_VALUE"
        ).sum()
    )

    not_processed_count = int(
        (
            output["chlorophyll_quality_flag"]
            == "NOT_PROCESSED"
        ).sum()
    )

    outside_count = int(
        (
            output["chlorophyll_quality_flag"]
            == "OUTSIDE_TEMPORAL_COVERAGE"
        ).sum()
    )

    invalid_coordinate_count = int(
        (
            output["chlorophyll_quality_flag"]
            == "INVALID_COORDINATES"
        ).sum()
    )

    eligible_count = (
        total
        - outside_count
        - invalid_coordinate_count
    )

    coverage = (
        valid_count / eligible_count * 100
        if eligible_count > 0
        else 0.0
    )

    elapsed_minutes = (
        time.time() - run_started
    ) / 60

    summary = f"""
========================================================================
BLUEFIN PRODUCTION CHLOROPHYLL ENRICHMENT SUMMARY
========================================================================

Dataset: {DATASET_ID}
Version: {DATASET_VERSION}
Variable: {VARIABLE}
Unit: {UNIT}

Spatial tile size: {TILE_SIZE} degrees
Batching: Adaptive consecutive active months

Original observation rows: {total}

Unique eligible targets: {len(unique_targets)}

Merged cache targets: {len(cache)}

Valid cached CHL targets: {
    sum(
        1 for record in cache.values()
        if valid_chl(record.get("chlorophyll_a"))
    )
}

Adaptive batches planned: {total_batches}

Successful batches this run: {successful_batches}

Failed batches this run: {failed_batches}

New valid values extracted this run: {newly_valid}

New missing grid values this run: {newly_missing}

Observation-level valid CHL rows: {valid_count}

Observation-level missing grid rows: {missing_count}

Not processed rows: {not_processed_count}

Outside temporal coverage rows: {outside_count}

Invalid coordinate rows: {invalid_coordinate_count}

Eligible observation rows: {eligible_count}

Valid coverage: {coverage:.2f}%

Execution time: {elapsed_minutes:.2f} minutes

Production checkpoint:
{PRODUCTION_CHECKPOINT}

Final enriched output:
{OUTPUT_FILE}

Summary:
{SUMMARY_FILE}

Failed batches:
{FAILED_FILE}

========================================================================
"""

    SUMMARY_FILE.write_text(
        summary,
        encoding="utf-8"
    )

    if failed_records:

        atomic_write_csv(
            pd.DataFrame(failed_records),
            FAILED_FILE
        )

    elif FAILED_FILE.exists():

        FAILED_FILE.unlink()

    print(summary)

    print(
        "Production enrichment run finished."
    )


# ============================================================
# 10. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print(
            "\nInterrupted. Completed batches remain checkpointed."
        )

        raise

    except Exception:

        print(
            "\nFATAL ERROR:"
        )

        traceback.print_exc()

        raise