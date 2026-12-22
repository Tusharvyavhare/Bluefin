import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db_connection import engine

DATA_DIR = PROJECT_ROOT / "ml-pipeline" / "data"

OUTPUT_FILE = DATA_DIR / "temporal_depth_validation.csv"


def main():

    print("\n========== BLUEFIN DATE & DEPTH VALIDATION ==========")

    query = text("""
        SELECT
            fo.id::text AS observation_id,
            fs.scientific_name,
            ds.source_name,
            fo.observation_date,
            fo.depth_m
        FROM fish_observations fo
        JOIN fish_species fs ON fo.species_id = fs.id
        JOIN data_sources ds ON fo.source_id = ds.id
    """)

    with engine.connect() as conn:
        df = pd.read_sql_query(query, conn)

    total = len(df)

    # Date validation
    df["observation_date"] = pd.to_datetime(
        df["observation_date"],
        utc=True,
        errors="coerce"
    )

    now = pd.Timestamp.now(tz="UTC")

    df["date_status"] = "VALID_DATE"

    df.loc[
        df["observation_date"].isna(),
        "date_status"
    ] = "MISSING_OR_INVALID_DATE"

    df.loc[
        df["observation_date"] > now,
        "date_status"
    ] = "FUTURE_DATE_REVIEW"

    # Depth validation
    df["depth_m"] = pd.to_numeric(
        df["depth_m"],
        errors="coerce"
    )

    df["depth_status"] = "VALID_RECORDED_DEPTH"

    df.loc[
        df["depth_m"].isna(),
        "depth_status"
    ] = "MISSING_DEPTH"

    df.loc[
        df["depth_m"] < 0,
        "depth_status"
    ] = "NEGATIVE_DEPTH_REVIEW"

    df.loc[
        df["depth_m"] > 1000,
        "depth_status"
    ] = "DEEP_WATER_REVIEW"

    # Report
    print("\nTotal observations:", total)

    print("\nDate validation:")
    print(df["date_status"].value_counts().to_string())

    print("\nDepth validation:")
    print(df["depth_status"].value_counts().to_string())

    print("\nDepth statistics:")
    print(df["depth_m"].describe().to_string())

    print("\nSource-wise date issues:")
    print(
        df[df["date_status"] != "VALID_DATE"]
        .groupby("source_name")
        .size()
        .to_string()
    )

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nReport saved:", OUTPUT_FILE)

    print("\n========== VALIDATION COMPLETED ==========")


if __name__ == "__main__":
    main()