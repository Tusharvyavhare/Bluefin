import importlib
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Add Bluefin project root to Python import path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DATA_DIR = PROJECT_ROOT / "ml-pipeline" / "data"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "evaluation"
    / "data_availability"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DB_MODULE = "backend.app.db_connection"


# ============================================================
# DATABASE CONNECTION DISCOVERY
# ============================================================

def get_database_engine():

    print("\n========== DATABASE CONNECTION ==========")

    try:
        db_module = importlib.import_module(DB_MODULE)

        for name, obj in vars(db_module).items():

            if isinstance(obj, Engine):
                print("Database engine discovered successfully.")
                return obj

        raise RuntimeError(
            "No SQLAlchemy Engine found in db_connection.py"
        )

    except Exception as error:

        print("Database connection discovery failed.")
        print("Error:", error)

        return None


# ============================================================
# DATABASE SCHEMA INSPECTION
# ============================================================

def inspect_database(engine):

    print("\n========== DATABASE SCHEMA ==========")

    inspector = inspect(engine)

    tables = inspector.get_table_names()

    print("\nAvailable tables:")

    for table in tables:
        print("-", table)

    schema_data = []

    for table in tables:

        columns = inspector.get_columns(table)

        for column in columns:

            schema_data.append({
                "table": table,
                "column": column["name"],
                "data_type": str(column["type"])
            })

    schema_df = pd.DataFrame(schema_data)

    schema_df.to_csv(
        OUTPUT_DIR / "database_schema.csv",
        index=False
    )

    return inspector, tables


# ============================================================
# ENVIRONMENTAL MEASUREMENT ANALYSIS
# ============================================================

def analyze_environmental_measurements(engine, tables):

    print("\n========== ENVIRONMENTAL MEASUREMENTS ==========")

    if "environmental_measurements" not in tables:

        print("environmental_measurements table not found.")
        return None

    query = text("""
        SELECT
            parameter,
            COUNT(*) AS total_records,
            COUNT(value) AS valid_values,
            COUNT(DISTINCT fish_observation_id)
                AS linked_observations,
            COUNT(DISTINCT CASE
                WHEN value IS NOT NULL
                THEN fish_observation_id
            END) AS observations_with_valid_values,
            COUNT(DISTINCT unit) AS number_of_units,
            MIN(measurement_date) AS first_measurement,
            MAX(measurement_date) AS last_measurement

        FROM environmental_measurements

        GROUP BY parameter

        ORDER BY parameter
    """)

    try:

        df = pd.read_sql(query, engine)

        if df.empty:
            print("No environmental measurements found.")

        else:
            print(df.to_string(index=False))

        df.to_csv(
            OUTPUT_DIR / "environmental_parameter_availability.csv",
            index=False
        )

        return df

    except Exception as error:

        print("Environmental measurement analysis failed:")
        print(error)

        return None


# ============================================================
# FISH OBSERVATION ANALYSIS
# ============================================================

def analyze_fish_observations(engine, tables):

    print("\n========== FISH OBSERVATIONS ==========")

    if "fish_observations" not in tables:

        print("fish_observations table not found.")
        return None

    query = text("""
        SELECT
            COUNT(*) AS total_observations,

            COUNT(latitude) AS valid_latitude,

            COUNT(longitude) AS valid_longitude,

            COUNT(depth_m) AS valid_depth,

            COUNT(observation_date) AS valid_observation_dates

        FROM fish_observations
    """)

    try:

        df = pd.read_sql(query, engine)

        print(df.to_string(index=False))

        df.to_csv(
            OUTPUT_DIR / "fish_observation_availability.csv",
            index=False
        )

        return df

    except Exception as error:

        print("Fish observation analysis failed:")
        print(error)

        return None


# ============================================================
# ENVIRONMENTAL COVERAGE PER FISH OBSERVATION
# ============================================================

def analyze_matched_observations(engine, tables):

    print("\n========== MATCHED ENVIRONMENTAL DATA ==========")

    required_tables = {
        "fish_observations",
        "environmental_measurements"
    }

    if not required_tables.issubset(set(tables)):

        print("Required tables are missing.")
        return None

    query = text("""
        SELECT
            em.parameter,

            COUNT(DISTINCT fo.id)
                AS total_linked_observations,

            COUNT(DISTINCT CASE
                WHEN em.value IS NOT NULL
                THEN fo.id
            END) AS observations_with_valid_values

        FROM fish_observations fo

        LEFT JOIN environmental_measurements em
            ON fo.id = em.fish_observation_id

        GROUP BY em.parameter

        ORDER BY em.parameter
    """)

    try:

        df = pd.read_sql(query, engine)

        print(df.to_string(index=False))

        df.to_csv(
            OUTPUT_DIR / "matched_observation_coverage.csv",
            index=False
        )

        return df

    except Exception as error:

        print("Matched observation analysis failed:")
        print(error)

        return None


# ============================================================
# EXISTING CSV DATASET ANALYSIS
# ============================================================

def analyze_csv_datasets():

    print("\n========== EXISTING CSV DATASETS ==========")

    if not DATA_DIR.exists():

        print("Data directory not found.")
        return

    csv_files = list(DATA_DIR.rglob("*.csv"))

    if not csv_files:

        print("No CSV files found.")
        return

    dataset_summary = []
    feature_summary = []

    for file_path in csv_files:

        try:

            if file_path.stat().st_size > 100 * 1024 * 1024:

                print("\nSkipping large file:", file_path.name)
                continue

            df = pd.read_csv(file_path)

            print(f"\nFile: {file_path.name}")
            print("Rows:", len(df))
            print("Columns:", len(df.columns))

            dataset_summary.append({
                "file": str(file_path.relative_to(DATA_DIR)),
                "rows": len(df),
                "columns": len(df.columns),
                "size_mb": round(
                    file_path.stat().st_size / (1024 * 1024), 2
                )
            })

            for column in df.columns:

                series = df[column]

                valid_count = int(series.notna().sum())

                row = {
                    "file": str(file_path.relative_to(DATA_DIR)),
                    "feature": column,
                    "data_type": str(series.dtype),
                    "total_rows": len(df),
                    "valid_values": valid_count,
                    "missing_values": int(series.isna().sum()),
                    "missing_percentage": round(
                        series.isna().mean() * 100, 2
                    ),
                    "unique_values": int(series.nunique())
                }

                if pd.api.types.is_numeric_dtype(series):

                    row["minimum"] = series.min()
                    row["maximum"] = series.max()
                    row["mean"] = series.mean()

                else:

                    row["minimum"] = None
                    row["maximum"] = None
                    row["mean"] = None

                feature_summary.append(row)

        except Exception as error:

            print("Could not analyze:", file_path.name)
            print(error)

    pd.DataFrame(dataset_summary).to_csv(
        OUTPUT_DIR / "csv_dataset_summary.csv",
        index=False
    )

    pd.DataFrame(feature_summary).to_csv(
        OUTPUT_DIR / "csv_feature_availability.csv",
        index=False
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 65)
    print("BLUEFIN ENVIRONMENTAL FEATURE AVAILABILITY ANALYSIS")
    print("=" * 65)

    engine = get_database_engine()

    if engine is not None:

        inspector, tables = inspect_database(engine)

        analyze_environmental_measurements(
            engine,
            tables
        )

        analyze_fish_observations(
            engine,
            tables
        )

        analyze_matched_observations(
            engine,
            tables
        )

    else:

        print("\nDatabase analysis skipped.")

    analyze_csv_datasets()

    print("\n========== ANALYSIS COMPLETED ==========")

    print("\nReports saved inside:")

    print(OUTPUT_DIR)

    print("\nGenerated reports:")

    for file in OUTPUT_DIR.glob("*.csv"):
        print("-", file.name)


if __name__ == "__main__":
    main()