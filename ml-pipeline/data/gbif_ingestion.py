import os
import time
from pathlib import Path
from datetime import datetime, timezone

import requests

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# ==========================================
# 1. LOAD DATABASE CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env", override=True)

database_url = URL.create(
    drivername="postgresql+psycopg",
    username=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST", "localhost"),
    port=int(os.getenv("DB_PORT", "5432")),
    database=os.getenv("DB_NAME", "bluefin_db")
)

engine = create_engine(database_url, pool_pre_ping=True)


# ==========================================
# 2. GBIF API CONFIGURATION
# ==========================================

GBIF_BASE_URL = "https://api.gbif.org/v1"

HEADERS = {
    "User-Agent": "Bluefin-Fish-Mapping-System/1.0"
}

RECORD_LIMIT = 100

# First test: use the three species already registered.
TEST_SPECIES = [
    "Thunnus albacares",
    "Katsuwonus pelamis",
    "Sardinella longiceps"
]


# ==========================================
# 3. GET GBIF TAXON KEY
# ==========================================

def get_taxon_key(scientific_name):

    url = f"{GBIF_BASE_URL}/species/match"

    params = {
        "name": scientific_name,
        "strict": "true"
    }

    response = requests.get(
        url,
        params=params,
        headers=HEADERS,
        timeout=30
    )

    response.raise_for_status()

    data = response.json()

    if not data.get("usageKey"):
        print("Taxon not found:", scientific_name)
        return None

    if data.get("rank") != "SPECIES":
        print("Not a species-level match:", scientific_name)
        return None

    return data["usageKey"]


# ==========================================
# 4. FETCH OCCURRENCE RECORDS
# ==========================================

def fetch_occurrences(taxon_key):

    url = f"{GBIF_BASE_URL}/occurrence/search"

    params = {
        "taxonKey": taxon_key,
        "hasCoordinate": "true",
        "hasGeospatialIssue": "false",
        "occurrenceStatus": "PRESENT",
        "limit": RECORD_LIMIT,
        "offset": 0
    }

    response = requests.get(
        url,
        params=params,
        headers=HEADERS,
        timeout=60
    )

    response.raise_for_status()

    return response.json().get("results", [])


# ==========================================
# 5. VALIDATE COORDINATES
# ==========================================

def validate_coordinates(latitude, longitude):

    if latitude is None or longitude is None:
        return False

    if not (-90 <= latitude <= 90):
        return False

    if not (-180 <= longitude <= 180):
        return False

    return True


# ==========================================
# 6. PARSE OBSERVATION DATE
# ==========================================

def parse_observation_date(event_date):

    if not event_date:
        return None

    try:
        date_value = event_date.split("/")[0]

        parsed_date = datetime.fromisoformat(
            date_value.replace("Z", "+00:00")
        )

        if parsed_date.tzinfo is None:
            parsed_date = parsed_date.replace(
                tzinfo=timezone.utc
            )

        return parsed_date

    except ValueError:
        return None


# ==========================================
# 7. GET GBIF SOURCE ID
# ==========================================

def get_gbif_source_id(connection):

    query = text("""
        SELECT id
        FROM data_sources
        WHERE LOWER(source_name) = 'gbif'
        LIMIT 1
    """)

    source_id = connection.execute(query).scalar()

    if source_id is None:
        raise ValueError(
            "GBIF source not found in data_sources table."
        )

    return source_id


# ==========================================
# 8. REGISTER OR FIND FISH SPECIES
# ==========================================

def get_or_create_species(connection, record):

    scientific_name = (
        record.get("species")
        or record.get("scientificName")
    )

    if not scientific_name:
        return None

    scientific_name = scientific_name.strip()

    family = record.get("family")
    genus = record.get("genus")

    query = text("""
        INSERT INTO fish_species (
            scientific_name,
            family,
            genus
        )
        VALUES (
            :scientific_name,
            :family,
            :genus
        )
        ON CONFLICT (scientific_name)
        DO UPDATE SET
            family = COALESCE(
                fish_species.family,
                EXCLUDED.family
            ),
            genus = COALESCE(
                fish_species.genus,
                EXCLUDED.genus
            )
        RETURNING id
    """)

    return connection.execute(
        query,
        {
            "scientific_name": scientific_name,
            "family": family,
            "genus": genus
        }
    ).scalar_one()


# ==========================================
# 9. INSERT OBSERVATION
# ==========================================

def insert_observation(connection, record, source_id):

    latitude = record.get("decimalLatitude")
    longitude = record.get("decimalLongitude")

    if latitude is None or longitude is None:
        return "invalid"

    latitude = float(latitude)
    longitude = float(longitude)

    if not validate_coordinates(latitude, longitude):
        return "invalid"

    gbif_id = record.get("key")

    if gbif_id is None:
        return "invalid"

    external_record_id = str(gbif_id)

    species_id = get_or_create_species(
        connection,
        record
    )

    if species_id is None:
        return "invalid"

    # Prevent duplicate GBIF records.
    duplicate_query = text("""
        SELECT EXISTS (
            SELECT 1
            FROM fish_observations
            WHERE source_id = :source_id
            AND external_record_id = :external_record_id
        )
    """)

    duplicate = connection.execute(
        duplicate_query,
        {
            "source_id": source_id,
            "external_record_id": external_record_id
        }
    ).scalar()

    if duplicate:
        return "duplicate"

    depth = record.get("depth")

    if depth is not None:
        depth = float(depth)

        if depth < 0:
            return "invalid"

    observation_date = parse_observation_date(
        record.get("eventDate")
    )

    insert_query = text("""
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
            :external_record_id,
            :latitude,
            :longitude,
            :observation_date,
            :depth_m,
            'present',
            :data_quality
        )
    """)

    connection.execute(
        insert_query,
        {
            "species_id": species_id,
            "source_id": source_id,
            "external_record_id": external_record_id,
            "latitude": latitude,
            "longitude": longitude,
            "observation_date": observation_date,
            "depth_m": depth,
            "data_quality": (
                "GBIF record; coordinates supplied; "
                "GBIF geospatial issues absent"
            )
        }
    )

    return "inserted"


# ==========================================
# 10. MAIN INGESTION PIPELINE
# ==========================================

def run_ingestion():

    total_inserted = 0
    total_duplicates = 0
    total_invalid = 0

    print("\n===================================")
    print("       BLUEFIN DATA INGESTION")
    print("===================================\n")

    try:

        with engine.begin() as connection:

            source_id = get_gbif_source_id(connection)

            for scientific_name in TEST_SPECIES:

                print("\nProcessing:", scientific_name)

                taxon_key = get_taxon_key(
                    scientific_name
                )

                if taxon_key is None:
                    continue

                print("GBIF Taxon Key:", taxon_key)

                records = fetch_occurrences(taxon_key)

                print("Records received:", len(records))

                for record in records:

                    result = insert_observation(
                        connection,
                        record,
                        source_id
                    )

                    if result == "inserted":
                        total_inserted += 1

                    elif result == "duplicate":
                        total_duplicates += 1

                    else:
                        total_invalid += 1

                time.sleep(0.5)

        print("\n===================================")
        print("       INGESTION COMPLETED")
        print("===================================")

        print("New observations:", total_inserted)
        print("Duplicate records:", total_duplicates)
        print("Invalid records:", total_invalid)

        print("\nBluefin database updated successfully!")

    except requests.RequestException as error:

        print("\nGBIF API error:", error)

    except Exception as error:

        print("\nIngestion failed:", error)

        raise

    finally:
        engine.dispose()


# ==========================================
# 11. PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":
    run_ingestion()