import sys
from pathlib import Path
from sqlalchemy import text

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db_connection import engine

# NOAA OISST historical coverage
NOAA_START_DATE = "1981-09-01"

print("\n========== BLUEFIN NOAA DATE COMPATIBILITY ==========\n")

# ==========================================
# 1. OBSERVATION DATE COMPATIBILITY
# ==========================================

query = text("""
    SELECT
        COUNT(*) AS total_observations,

        COUNT(*) FILTER (
            WHERE observation_date IS NOT NULL
        ) AS observations_with_dates,

        COUNT(*) FILTER (
            WHERE observation_date IS NULL
        ) AS missing_dates,

        COUNT(*) FILTER (
            WHERE (observation_date AT TIME ZONE 'UTC')::date
                >= DATE '1981-09-01'
        ) AS noaa_compatible,

        COUNT(*) FILTER (
            WHERE (observation_date AT TIME ZONE 'UTC')::date
                < DATE '1981-09-01'
        ) AS historical_records

    FROM fish_observations;
""")

with engine.connect() as connection:

    result = connection.execute(query).fetchone()

    print("TOTAL DATABASE OBSERVATIONS")
    print("--------------------------------")

    print("Total:", result[0])
    print("With dates:", result[1])
    print("Missing dates:", result[2])

    print("\nNOAA COMPATIBILITY")
    print("--------------------------------")

    print("Compatible observations:", result[3])
    print("Before NOAA coverage:", result[4])


# ==========================================
# 2. YEAR-WISE OBSERVATION DISTRIBUTION
# ==========================================

year_query = text("""
    SELECT
        EXTRACT(
            YEAR FROM (observation_date AT TIME ZONE 'UTC')
        )::INTEGER AS observation_year,

        COUNT(*) AS total_observations

    FROM fish_observations

    WHERE observation_date IS NOT NULL

    GROUP BY observation_year

    ORDER BY observation_year;
""")

with engine.connect() as connection:

    results = connection.execute(year_query).fetchall()

    print("\nYEAR-WISE OBSERVATION DISTRIBUTION")
    print("--------------------------------")

    for row in results:

        print(f"{row[0]} : {row[1]} observations")


print("\n========================================")
print("NOAA COMPATIBILITY CHECK COMPLETED")
print("========================================")