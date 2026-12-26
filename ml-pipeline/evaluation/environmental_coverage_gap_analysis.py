
import importlib
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "evaluation"
    / "data_availability"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# DATABASE ENGINE
# ============================================================

def get_database_engine():

    module = importlib.import_module(
        "backend.app.db_connection"
    )

    for obj in vars(module).values():

        if isinstance(obj, Engine):
            return obj

    raise RuntimeError(
        "SQLAlchemy engine not found."
    )


# ============================================================
# OBSERVATION-LEVEL COVERAGE
# ============================================================

def analyze_coverage(engine):

    print("\n========== ENVIRONMENTAL COVERAGE GAP ANALYSIS ==========")

    query = text("""
        WITH environmental_coverage AS (

            SELECT
                fish_observation_id,

                MAX(
                    CASE
                        WHEN UPPER(parameter) = 'SST'
                        AND value IS NOT NULL
                        THEN 1 ELSE 0
                    END
                ) AS has_sst,

                MAX(
                    CASE
                        WHEN UPPER(parameter) = 'CHLOROPHYLL_A'
                        AND value IS NOT NULL
                        THEN 1 ELSE 0
                    END
                ) AS has_chlorophyll

            FROM environmental_measurements

            GROUP BY fish_observation_id
        )

        SELECT

            fo.id AS observation_id,

            fo.latitude,
            fo.longitude,
            fo.observation_date,
            fo.depth_m,

            COALESCE(ec.has_sst, 0) AS has_sst,

            COALESCE(
                ec.has_chlorophyll, 0
            ) AS has_chlorophyll

        FROM fish_observations fo

        LEFT JOIN environmental_coverage ec

            ON fo.id = ec.fish_observation_id

        ORDER BY fo.id
    """)

    df = pd.read_sql(query, engine)

    # --------------------------------------------------------
    # FEATURE FLAGS
    # --------------------------------------------------------

    df["has_depth"] = df["depth_m"].notna().astype(int)

    df["has_observation_date"] = (
        df["observation_date"].notna().astype(int)
    )

    df["has_both_environmental"] = (
        (df["has_sst"] == 1)
        & (df["has_chlorophyll"] == 1)
    ).astype(int)

    df["has_any_environmental"] = (
        (df["has_sst"] == 1)
        | (df["has_chlorophyll"] == 1)
    ).astype(int)

    df["missing_both_environmental"] = (
        (df["has_sst"] == 0)
        & (df["has_chlorophyll"] == 0)
    ).astype(int)

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    total = len(df)

    features = [
        "has_sst",
        "has_chlorophyll",
        "has_both_environmental",
        "has_any_environmental",
        "missing_both_environmental",
        "has_depth",
        "has_observation_date"
    ]

    print("\nTotal fish observations:", total)

    print("\nFeature availability:")

    summary = []

    for feature in features:

        count = int(df[feature].sum())

        percentage = (
            count / total * 100
            if total else 0
        )

        summary.append({
            "feature": feature,
            "available_observations": count,
            "missing_observations": total - count,
            "availability_percentage": round(
                percentage, 2
            )
        })

        print(
            f"{feature}: {count} "
            f"({percentage:.2f}%)"
        )

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        OUTPUT_DIR / "environmental_coverage_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # COVERAGE COMBINATIONS
    # --------------------------------------------------------

    combinations = (
        df.groupby(
            [
                "has_sst",
                "has_chlorophyll",
                "has_depth"
            ]
        )
        .size()
        .reset_index(name="observations")
    )

    print("\n========== COVERAGE COMBINATIONS ==========")

    print(combinations.to_string(index=False))

    combinations.to_csv(
        OUTPUT_DIR / "environmental_coverage_combinations.csv",
        index=False
    )

    # --------------------------------------------------------
    # DETAILED OBSERVATION REPORT
    # --------------------------------------------------------

    df.to_csv(
        OUTPUT_DIR / "observation_environmental_coverage.csv",
        index=False
    )

    # --------------------------------------------------------
    # MISSING ENVIRONMENTAL DATA
    # --------------------------------------------------------

    missing_df = df[
        df["missing_both_environmental"] == 1
    ].copy()

    missing_df.to_csv(
        OUTPUT_DIR / "observations_missing_environmental.csv",
        index=False
    )

    print("\nObservations missing both environmental features:",
          len(missing_df))

    print("\nReports saved to:")
    print(OUTPUT_DIR)

    print("\n========== ANALYSIS COMPLETED ==========")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    engine = get_database_engine()

    analyze_coverage(engine)