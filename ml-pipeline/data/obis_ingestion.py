from pathlib import Path
import os
import requests

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)

# PostgreSQL connection
database_url = URL.create(
    "postgresql+psycopg",
    username=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST", "localhost"),
    port=int(os.getenv("DB_PORT", "5432")),
    database=os.getenv("DB_NAME", "bluefin_db")
)

engine = create_engine(database_url, pool_pre_ping=True)

OBIS_API = "https://api.obis.org/v3/occurrence"

SPECIES = "Thunnus albacares"
RECORD_LIMIT = 20


def get_obis_source_id(connection):
    result = connection.execute(
        text("""
            SELECT id
            FROM data_sources
            WHERE LOWER(source_name) = 'obis'
        """)
    ).scalar_one_or_none()

    if result is None:
        raise ValueError("OBIS source not found in data_sources table.")

    return result


def get_species_id(connection):
    result = connection.execute(
        text("""
            SELECT id
            FROM fish_species
            WHERE scientific_name = :name
        """),
        {"name": SPECIES}
    ).scalar_one_or_none()

    if result is None:
        raise ValueError(f"{SPECIES} not found in fish_species.")

    return result


def fetch_obis_records():
    params = {
        "scientificname": SPECIES,
        "size": RECORD_LIMIT,
        "marine": "true"
    }

    response = requests.get(
        OBIS_API,
        params=params,
        timeout=60
    )

    response.raise_for_status()

    data = response.json()

    return data.get("results", [])


def validate_record(record):

    if record.get("marine") is not True:
        return False

    if record.get("absence") is True:
        return False

    if "ON_LAND" in record.get("flags", []):
        return False

    latitude = record.get("decimalLatitude")
    longitude = record.get("decimalLongitude")

    if latitude is None or longitude is None:
        return False

    if not (-90 <= latitude <= 90):
        return False

    if not (-180 <= longitude <= 180):
        return False

    return True


def import_records():

    print("Connecting to OBIS...")
    records = fetch_obis_records()

    print("Records received:", len(records))

    inserted = 0
    skipped = 0

    with engine.begin() as connection:

        source_id = get_obis_source_id(connection)
        species_id = get_species_id(connection)

        for record in records:

            if not validate_record(record):
                skipped += 1
                continue

            external_id = record.get("id")

            if not external_id:
                skipped += 1
                continue

            latitude = float(record["decimalLatitude"])
            longitude = float(record["decimalLongitude"])

            existing = connection.execute(
                text("""
                    SELECT 1
                    FROM fish_observations
                    WHERE source_id = :source_id
                    AND external_record_id = :external_id
                """),
                {
                    "source_id": source_id,
                    "external_id": external_id
                }
            ).first()

            if existing:
                skipped += 1
                continue

            connection.execute(
                text("""
                    INSERT INTO fish_observations (
                        species_id,
                        source_id,
                        external_record_id,
                        latitude,
                        longitude,
                        observation_date,
                        depth_m,
                        occurrence_status,
                        data_quality
                    )
                    VALUES (
                        :species_id,
                        :source_id,
                        :external_id,
                        :latitude,
                        :longitude,
                        :observation_date,
                        :depth,
                        'present',
                        :quality
                    )
                """),
                {
                    "species_id": species_id,
                    "source_id": source_id,
                    "external_id": external_id,
                    "latitude": latitude,
                    "longitude": longitude,
                    "observation_date": record.get("eventDate"),
                    "depth": record.get("depth"),
                    "quality": "OBIS; marine=true; ON_LAND excluded"
                }
            )

            inserted += 1

    print("\nOBIS ingestion completed!")
    print("Inserted:", inserted)
    print("Skipped:", skipped)


if __name__ == "__main__":

    try:
        import_records()

    except Exception as error:
        print("\nOBIS ingestion failed:", error)