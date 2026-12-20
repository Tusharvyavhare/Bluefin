from fastapi import APIRouter, Depends
from sqlalchemy import text

from backend.app.db_connection import engine
from backend.app.dependencies import get_current_user

router = APIRouter(
    prefix="/api/v1/dashboard",
    tags=["Dashboard"]
)


@router.get("/stats")
def get_dashboard_stats(
    current_user: dict = Depends(get_current_user)
):

    query = text("""
        SELECT

            (
                SELECT COUNT(*)
                FROM fish_observations
            ) AS total_observations,

            (
                SELECT COUNT(*)
                FROM fish_species
            ) AS total_species,

            (
                SELECT COUNT(DISTINCT (latitude, longitude))
                FROM fish_observations
                WHERE latitude IS NOT NULL
                  AND longitude IS NOT NULL
            ) AS total_locations,

            (
                SELECT COUNT(*)
                FROM environmental_measurements
            ) AS total_environmental_records

    """)

    with engine.connect() as connection:
        result = connection.execute(query).mappings().one()

    return {
        "message": "Dashboard statistics retrieved successfully",
        "user": current_user["full_name"],
        "statistics": {
            "total_observations": result["total_observations"],
            "total_species": result["total_species"],
            "total_locations": result["total_locations"],
            "total_environmental_records": result["total_environmental_records"]
        }
    }
@router.get("/species-analytics")
def get_species_analytics(
    current_user: dict = Depends(get_current_user)
):
    query = text("""
        SELECT
            COALESCE(
                NULLIF(fs.common_name, ''),
                fs.scientific_name
            ) AS species_name,
            COUNT(fo.id) AS observation_count
        FROM fish_species fs
        INNER JOIN fish_observations fo
            ON fs.id = fo.species_id
        GROUP BY
            fs.id,
            fs.common_name,
            fs.scientific_name
        ORDER BY observation_count DESC
        LIMIT 8
    """)

    with engine.connect() as connection:
        results = connection.execute(query).mappings().all()

    return {
        "message": "Species analytics retrieved successfully",
        "species": [
            {
                "species_name": row["species_name"],
                "observation_count": row["observation_count"]
            }
            for row in results
        ]
    }

    # ==========================================
# RECENT FISH OBSERVATIONS
# ==========================================

@router.get("/recent-observations")
def get_recent_observations(
    current_user: dict = Depends(get_current_user)
):

    query = text("""
        SELECT
            COALESCE(
                NULLIF(fs.common_name, ''),
                fs.scientific_name
            ) AS species_name,

            fs.scientific_name,
            fo.latitude,
            fo.longitude,
            fo.observation_date,
            fo.depth_m,
            fo.occurrence_status

        FROM fish_observations fo

        INNER JOIN fish_species fs
            ON fo.species_id = fs.id

        ORDER BY fo.observation_date DESC NULLS LAST

        LIMIT 10
    """)

    with engine.connect() as connection:
        results = connection.execute(query).mappings().all()

    return {
        "message": "Recent observations retrieved successfully",

        "observations": [
            {
                "species_name": row["species_name"],
                "scientific_name": row["scientific_name"],
                "latitude": row["latitude"],
                "longitude": row["longitude"],
                "observation_date": row["observation_date"],
                "depth_m": row["depth_m"],
                "occurrence_status": row["occurrence_status"]
            }
            for row in results
        ]
    }
# ==========================================
# RECENT FISH OBSERVATIONS
# ==========================================

@router.get("/recent-observations")
def get_recent_observations(
    current_user: dict = Depends(get_current_user)
):

    query = text("""
        SELECT
            COALESCE(
                NULLIF(fs.common_name, ''),
                fs.scientific_name
            ) AS species_name,
            fs.scientific_name,
            fo.latitude,
            fo.longitude,
            fo.observation_date,
            fo.depth_m,
            fo.occurrence_status

        FROM fish_observations fo

        INNER JOIN fish_species fs
            ON fo.species_id = fs.id

        ORDER BY fo.observation_date DESC NULLS LAST

        LIMIT 10
    """)

    with engine.connect() as connection:
        results = connection.execute(query).mappings().all()

    return {
        "message": "Recent observations retrieved successfully",
        "observations": [
            {
                "species_name": row["species_name"],
                "scientific_name": row["scientific_name"],
                "latitude": row["latitude"],
                "longitude": row["longitude"],
                "observation_date": row["observation_date"],
                "depth_m": row["depth_m"],
                "occurrence_status": row["occurrence_status"]
            }
            for row in results
        ]
    }