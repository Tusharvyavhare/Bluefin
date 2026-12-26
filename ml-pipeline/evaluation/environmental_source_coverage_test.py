import time
import requests
import pandas as pd

from io import StringIO
from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ============================================================
# BLUEFIN ENVIRONMENTAL SOURCE COVERAGE TEST
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "ml-pipeline" / "data"

INPUT_FILE = (
    DATA_DIR / "bluefin_environmental_enrichment_targets.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "evaluation"
    / "environmental_source_test"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "noaa_sst_coverage_test.csv"

SUMMARY_FILE = (
    OUTPUT_DIR / "environmental_source_coverage_summary.txt"
)


# ============================================================
# CONFIGURATION
# ============================================================

SAMPLE_SIZE = 100

TIMEOUT = 40

# Conservative starting date for this test.
NOAA_START_DATE = pd.Timestamp("1982-01-01", tz="UTC")

NOAA_BASE_URL = (
    "https://upwell.pfeg.noaa.gov/"
    "erddap/griddap/oisst_rclone"
)

NOAA_URL = NOAA_BASE_URL + ".csv"

DATASET_NAME = "NOAA OISST Version 2.1"

DATASET_RESOLUTION = "0.25 degree"

DATASET_UNIT = "degree_C"


# ============================================================
# HTTP SESSION
# ============================================================

session = requests.Session()

retry_strategy = Retry(
    total=3,
    backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"]
)

adapter = HTTPAdapter(max_retries=retry_strategy)

session.mount("https://", adapter)

session.headers.update({
    "User-Agent": "Bluefin-Environmental-Research/1.0"
})


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_section(title):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def normalize_longitude(longitude):

    """
    Convert longitude into 0-360 format.
    """

    return longitude % 360


def validate_coordinates(latitude, longitude):

    if not -90 <= latitude <= 90:
        return False

    if not -180 <= longitude <= 180:
        return False

    return True


# ============================================================
# NOAA SST RETRIEVAL
# ============================================================

def fetch_noaa_sst(latitude, longitude, observation_date):

    """
    Fetch daily NOAA OISST for a specific location.

    Returns:
        SST value and retrieval status.
    """

    try:

        latitude = float(latitude)
        longitude = float(longitude)

        observation_date = pd.Timestamp(
            observation_date
        )

        if observation_date.tzinfo is None:
            observation_date = observation_date.tz_localize("UTC")
        else:
            observation_date = observation_date.tz_convert("UTC")

        # Reject observations outside the test coverage period.
        if observation_date < NOAA_START_DATE:

            return None, "OUTSIDE_TEMPORAL_COVERAGE"

        if not validate_coordinates(latitude, longitude):

            return None, "INVALID_COORDINATES"

        longitude = normalize_longitude(longitude)

        # NOAA daily observation timestamp.
        date_string = observation_date.strftime(
            "%Y-%m-%dT12:00:00Z"
        )

        # ERDDAP four-dimensional query:
        # time, depth, latitude, longitude

        query = (
            f"sst"
            f"[({date_string})]"
            f"[(0.0)]"
            f"[({latitude:.4f})]"
            f"[({longitude:.4f})]"
        )

        request_url = NOAA_URL + "?" + query

        response = session.get(
            request_url,
            timeout=TIMEOUT
        )

        response.raise_for_status()

        # Read ERDDAP CSV response.
        data = pd.read_csv(
            StringIO(response.text),
            skiprows=[1]
        )

        if data.empty:

            return None, "NO_DATA"

        if "sst" not in data.columns:

            return None, "PARSE_ERROR"

        value = data["sst"].iloc[0]

        if pd.isna(value):

            return None, "MISSING_VALUE"

        value = float(value)

        if not -3 <= value <= 45:

            return None, "INVALID_VALUE"

        return value, "SUCCESS"

    except requests.exceptions.Timeout:

        return None, "TIMEOUT"

    except requests.exceptions.HTTPError as error:

        status_code = (
            error.response.status_code
            if error.response is not None
            else "UNKNOWN"
        )

        return None, f"HTTP_{status_code}"

    except requests.exceptions.RequestException:

        return None, "REQUEST_ERROR"

    except (
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        pd.errors.ParserError
    ):

        return None, "PARSE_ERROR"


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset():

    print_section("LOADING ENRICHMENT TARGET DATASET")

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print("Total observations:", len(df))

    required_columns = [
        "observation_id",
        "latitude",
        "longitude",
        "observation_date"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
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
    )

    df = df.dropna(
        subset=[
            "latitude",
            "longitude",
            "observation_date"
        ]
    ).copy()

    df = df[
        df.apply(
            lambda row: validate_coordinates(
                row["latitude"],
                row["longitude"]
            ),
            axis=1
        )
    ].copy()

    print(
        "Observations with valid coordinates and dates:",
        len(df)
    )

    return df


# ============================================================
# SELECT NOAA-ELIGIBLE SAMPLE
# ============================================================

def select_sample(df):

    print_section("SELECTING NOAA-ELIGIBLE TEST SAMPLE")

    df = df.copy()

    # Separate observations before NOAA test coverage.
    historical_records = df[
        df["observation_date"] < NOAA_START_DATE
    ].copy()

    # Keep observations from January 1982 onward.
    eligible_df = df[
        df["observation_date"] >= NOAA_START_DATE
    ].copy()

    print(
        "Observations before 1982:",
        len(historical_records)
    )

    print(
        "NOAA-eligible observations:",
        len(eligible_df)
    )

    if eligible_df.empty:

        raise ValueError(
            "No NOAA-eligible observations found."
        )

    sample_size = min(
        SAMPLE_SIZE,
        len(eligible_df)
    )

    eligible_df["year"] = (
        eligible_df["observation_date"].dt.year
    )

    # --------------------------------------------------------
    # YEAR-BASED STRATIFIED SAMPLING
    # --------------------------------------------------------

    years = sorted(
        eligible_df["year"].unique()
    )

    print("Available years:", len(years))

    print(
        "Eligible date range:",
        eligible_df["observation_date"].min(),
        "to",
        eligible_df["observation_date"].max()
    )

    samples = []

    # Select at least one record per year when possible.
    for year in years:

        year_df = eligible_df[
            eligible_df["year"] == year
        ]

        if len(samples) < sample_size:

            selected = year_df.sample(
                n=1,
                random_state=42
            )

            samples.append(selected)

    sample = pd.concat(
        samples,
        ignore_index=True
    )

    # Fill remaining sample slots.
    if len(sample) < sample_size:

        remaining = eligible_df[
            ~eligible_df["observation_id"].isin(
                sample["observation_id"]
            )
        ]

        additional_count = min(
            sample_size - len(sample),
            len(remaining)
        )

        if additional_count > 0:

            additional = remaining.sample(
                n=additional_count,
                random_state=42
            )

            sample = pd.concat(
                [sample, additional],
                ignore_index=True
            )

    sample = sample.drop_duplicates(
        subset=["observation_id"]
    )

    sample = sample.sort_values(
        "observation_date"
    ).reset_index(drop=True)

    print("Selected sample:", len(sample))

    print(
        "Sample year range:",
        sample["year"].min(),
        "to",
        sample["year"].max()
    )

    print("\nSample year distribution:")

    print(
        sample["year"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    return sample, len(historical_records), len(eligible_df)


# ============================================================
# TEST NOAA SST
# ============================================================

def test_noaa_coverage(sample):

    print_section("TESTING NOAA OISST DATA AVAILABILITY")

    results = []

    for index, row in sample.iterrows():

        observation_id = row["observation_id"]

        latitude = row["latitude"]

        longitude = row["longitude"]

        observation_date = row["observation_date"]

        print(
            f"[{index + 1}/{len(sample)}] "
            f"Observation ID: {observation_id}",
            end=" | "
        )

        sst, status = fetch_noaa_sst(
            latitude,
            longitude,
            observation_date
        )

        results.append({

            "observation_id": observation_id,

            "latitude": latitude,

            "longitude": longitude,

            "observation_date": observation_date,

            "sea_surface_temperature": sst,

            "sst_unit": DATASET_UNIT,

            "sst_source": "NOAA",

            "sst_dataset": DATASET_NAME,

            "sst_grid_resolution": DATASET_RESOLUTION,

            "sst_status": status

        })

        if status == "SUCCESS":

            print(
                f"SST: {sst:.2f} °C"
            )

        else:

            print(
                f"Status: {status}"
            )

        # Small delay between requests.
        time.sleep(0.3)

    return pd.DataFrame(results)


# ============================================================
# GENERATE REPORT
# ============================================================

def generate_report(
    result_df,
    historical_count,
    eligible_count
):

    print_section("GENERATING COVERAGE REPORT")

    total = len(result_df)

    successful = (
        result_df["sst_status"] == "SUCCESS"
    ).sum()

    missing = (
        result_df["sst_status"].isin([
            "NO_DATA",
            "MISSING_VALUE"
        ])
    ).sum()

    outside_coverage = (
        result_df["sst_status"]
        == "OUTSIDE_TEMPORAL_COVERAGE"
    ).sum()

    errors = (
        total
        - successful
        - missing
        - outside_coverage
    )

    coverage = (
        successful / total * 100
        if total > 0 else 0
    )

    status_counts = (
        result_df["sst_status"]
        .value_counts()
    )

    lines = [

        "BLUEFIN ENVIRONMENTAL SOURCE COVERAGE REPORT",

        "=" * 60,

        "",

        f"Total NOAA-eligible observations: {eligible_count}",

        f"Observations before 1982: {historical_count}",

        f"Sample size: {total}",

        f"Successful SST retrievals: {successful}",

        f"Missing SST values: {missing}",

        f"Outside temporal coverage: {outside_coverage}",

        f"Other errors: {errors}",

        f"SST sample coverage: {coverage:.2f}%",

        "",

        "STATUS BREAKDOWN",

        "-" * 40

    ]

    for status, count in status_counts.items():

        lines.append(
            f"{status}: {count}"
        )

    lines.extend([

        "",

        "DATA SOURCE",

        "-" * 40,

        "Source: NOAA",

        f"Dataset: {DATASET_NAME}",

        f"Resolution: {DATASET_RESOLUTION}",

        "Temporal resolution: Daily",

        "Variable: sst",

        f"Unit: {DATASET_UNIT}",

        "",

        "TEMPORAL FILTER",

        "-" * 40,

        "Start date: 1982-01-01",

        "Pre-1982 observations are excluded from NOAA testing.",

        "",

        "NOTE",

        "This report represents only the selected sample.",

        "It does not represent complete dataset coverage.",

        "Missing values are not replaced with estimated values."

    ])

    report = "\n".join(lines)

    SUMMARY_FILE.write_text(
        report,
        encoding="utf-8"
    )

    print(report)


# ============================================================
# MAIN
# ============================================================

def main():

    print_section(
        "BLUEFIN ENVIRONMENTAL SOURCE COVERAGE TEST"
    )

    print("Input:", INPUT_FILE)

    print("Output:", OUTPUT_DIR)

    print("NOAA endpoint:", NOAA_URL)

    print("NOAA test start date:", NOAA_START_DATE)

    try:

        df = load_dataset()

        if df.empty:

            print("No valid observations available.")

            return

        sample, historical_count, eligible_count = (
            select_sample(df)
        )

        result_df = test_noaa_coverage(sample)

        # Save detailed results.
        result_df.to_csv(
            OUTPUT_FILE,
            index=False
        )

        generate_report(
            result_df,
            historical_count,
            eligible_count
        )

        print_section("FILES GENERATED")

        print(OUTPUT_FILE)

        print(SUMMARY_FILE)

        print_section("TEST COMPLETED SUCCESSFULLY")

    except Exception as error:

        print_section("PROGRAM ERROR")

        print(
            type(error).__name__,
            ":",
            error
        )


if __name__ == "__main__":

    main()