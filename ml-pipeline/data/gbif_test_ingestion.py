from pathlib import Path
from datetime import datetime, timezone
import os
import time
import requests

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env", override=True)

GBIF_API = "https://api.gbif.org/v1"

RECORD_LIMIT = 100

MAX_RECORDS_PER_SPECIES = 300

MAX_RETRIES = 3

REQUEST_TIMEOUT = 60

REQUEST_DELAY = 1


# ==========================================
# 2. DATABASE CONNECTION
# ==========================================

database_url = URL.create(
    "postgresql+psycopg",
    username=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST", "localhost"),
    port=int(os.getenv("DB_PORT", "5432")),
    database=os.getenv("DB_NAME", "bluefin_db")
)

engine = create_engine(
    database_url,
    pool_pre_ping=True
)


# ==========================================
# 3. HTTP SESSION
# ==========================================

session = requests.Session()

session.headers.update({
    "User-Agent": "Bluefin-Fish-Mapping-System/2.0"
})


# ==========================================
# 4. API REQUEST WITH AUTOMATIC RETRIES
# ==========================================

def api_request(url, params=None):

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            response = session.get(
                url,
                params=params,
                timeout=REQUEST_TIMEOUT
            )

            response.raise_for_status()

            return response.json()

        except requests.RequestException as error:

            print(
                f"Request failed "
                f"({attempt}/{MAX_RETRIES}): {error}"
            )

            if attempt < MAX_RETRIES:

                wait_time = 2 ** attempt

                print(f"Retrying in {wait_time} seconds...")

                time.sleep(wait_time)

            else:

                raise


# ==========================================
# 5. GET GBIF SOURCE ID
# ==========================================

def get_source_id(connection):

    result = connection.execute(
        text("""
            SELECT id
            FROM data_sources
            WHERE LOWER(source_name) = 'gbif'
        """)
    ).scalar_one_or_none()

    if result is None:

        raise ValueError("GBIF source not found.")

    return result


# ==========================================
# 6. GET ALL MARINE SPECIES
# ==========================================

def get_all_species(connection):

    result = connection.execute(
        text("""
            SELECT
                id,
                scientific_name
            FROM fish_species
            WHERE is_marine = TRUE
            ORDER BY scientific_name
        """)
    ).mappings().all()

    return result


# ==========================================
# 7. GET EXISTING OBSERVATION COUNT
# ==========================================

def get_existing_count(connection, species_id, source_id):

    result = connection.execute(
        text("""
            SELECT COUNT(*)
            FROM fish_observations
            WHERE species_id = :species_id
              AND source_id = :source_id
        """),
        {
            "species_id": species_id,
            "source_id": source_id
        }
    ).scalar_one()

    return result


# ==========================================
# 8. GET GBIF TAXON KEY
# ==========================================

def get_taxon_key(scientific_name):

    data = api_request(
        f"{GBIF_API}/species/match",
        params={
            "name": scientific_name,
            "strict": "true"
        }
    )

    if not data.get("usageKey"):

        print("GBIF taxon not found.")

        return None

    if data.get("rank") != "SPECIES":

        print("Not a species-level match.")

        return None

    if data.get("status") != "ACCEPTED":

        print("GBIF taxon is not accepted.")

        return None

    return data["usageKey"]


# ==========================================
# 9. FETCH GBIF OCCURRENCES
# ==========================================

def fetch_occurrences(taxon_key):

    records = []

    offset = 0

    while len(records) < MAX_RECORDS_PER_SPECIES:

        remaining = (
            MAX_RECORDS_PER_SPECIES - len(records)
        )

        current_limit = min(
            RECORD_LIMIT,
            remaining
        )

        data = api_request(
            f"{GBIF_API}/occurrence/search",
            params={
                "taxonKey": taxon_key,
                "hasCoordinate": "true",
                "hasGeospatialIssue": "false",
                "occurrenceStatus": "PRESENT",
                "limit": current_limit,
                "offset": offset
            }
        )

        page_records = data.get("results", [])

        if not page_records:

            break

        records.extend(page_records)

        print(
            f"Fetched {len(records)} / "
            f"{MAX_RECORDS_PER_SPECIES}"
        )

        offset += len(page_records)

        if len(page_records) < current_limit:

            break

        time.sleep(0.5)

    return records


# ==========================================
# 10. VALIDATE COORDINATES
# ==========================================

def validate_coordinates(latitude, longitude):

    if latitude is None or longitude is None:

        return False

    try:

        latitude = float(latitude)
        longitude = float(longitude)

    except (ValueError, TypeError):

        return False

    if not (-90 <= latitude <= 90):

        return False

    if not (-180 <= longitude <= 180):

        return False

    return True


# ==========================================
# 11. PARSE OBSERVATION DATE
# ==========================================

def parse_observation_date(event_date):

    if not event_date:

        return None

    try:

        date_value = event_date.split("/")[0]

        parsed = datetime.fromisoformat(
            date_value.replace("Z", "+00:00")
        )

        if parsed.tzinfo is None:

            parsed = parsed.replace(
                tzinfo=timezone.utc
            )

        return parsed

    except (ValueError, TypeError):

        return None


# ==========================================
# 12. INSERT OBSERVATION
# ==========================================

def insert_observation(
    connection,
    record,
    species_id,
    source_id,
    taxon_key,
    scientific_name
):

    latitude = record.get("decimalLatitude")

    longitude = record.get("decimalLongitude")

    if not validate_coordinates(latitude, longitude):

        return "invalid"

    # Verify species identity.

    species_key = record.get("speciesKey")

    if species_key is not None:

        try:

            if int(species_key) != int(taxon_key):

                return "invalid"

        except (ValueError, TypeError):

            return "invalid"

    else:

        record_species = record.get("species")

        if (
            not record_species
            or record_species.strip().casefold()
            != scientific_name.strip().casefold()
        ):

            return "invalid"

    # Validate GBIF record ID.

    gbif_id = record.get("key")

    if gbif_id is None:

        return "invalid"

    # Validate depth.

    depth = record.get("depth")

    if depth is not None:

        try:

            depth = float(depth)

        except (ValueError, TypeError):

            return "invalid"

        if depth < 0:

            return "invalid"

    # Insert into PostgreSQL.

    result = connection.execute(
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
            ON CONFLICT (
                source_id,
                external_record_id
            )
            WHERE external_record_id IS NOT NULL
            DO NOTHING
            RETURNING id
        """),
        {
            "species_id": species_id,
            "source_id": source_id,
            "external_id": str(gbif_id),
            "latitude": float(latitude),
            "longitude": float(longitude),
            "observation_date": parse_observation_date(
                record.get("eventDate")
            ),
            "depth": depth,
            "quality": (
                "GBIF; coordinates validated; "
                "geospatial issues absent"
            )
        }
    ).scalar_one_or_none()

    if result:

        return "inserted"

    return "duplicate"


# ==========================================
# 13. PROCESS ONE SPECIES
# ==========================================

def process_species(species, source_id):

    scientific_name = species["scientific_name"]

    species_id = species["id"]

    print("\n--------------------------------------")

    print("Processing:", scientific_name)

    print("--------------------------------------")

    result = {
        "species": scientific_name,
        "fetched": 0,
        "inserted": 0,
        "duplicates": 0,
        "invalid": 0,
        "status": "FAILED"
    }

    # Check existing database records.

    with engine.connect() as connection:

        existing_count = get_existing_count(
            connection,
            species_id,
            source_id
        )

    print("Existing GBIF observations:", existing_count)

    if existing_count >= MAX_RECORDS_PER_SPECIES:

        print("Target already reached. Skipping.")

        result["status"] = "SKIPPED"

        return result

    # Resolve GBIF taxonomy.

    taxon_key = get_taxon_key(scientific_name)

    if taxon_key is None:

        result["status"] = "TAXON_NOT_FOUND"

        return result

    print("GBIF Taxon Key:", taxon_key)

    # Fetch occurrences.

    records = fetch_occurrences(taxon_key)

    result["fetched"] = len(records)

    print("Total records received:", len(records))

    # Insert records.

    with engine.begin() as connection:

        for record in records:

            status = insert_observation(
                connection,
                record,
                species_id,
                source_id,
                taxon_key,
                scientific_name
            )

            if status == "inserted":

                result["inserted"] += 1

            elif status == "duplicate":

                result["duplicates"] += 1

            else:

                result["invalid"] += 1

    result["status"] = "COMPLETED"

    return result


# ==========================================
# 14. MAIN COLLECTION ENGINE
# ==========================================

def run_ingestion():

    results = []

    print("\n======================================")

    print(" BLUEFIN GLOBAL SPECIES COLLECTION")

    print(" VERSION 2.0")

    print("======================================")

    try:

        with engine.connect() as connection:

            source_id = get_source_id(connection)

            species_list = get_all_species(connection)

        print("\nTotal marine species:", len(species_list))

        for index, species in enumerate(
            species_list,
            start=1
        ):

            print(
                f"\nSpecies progress: "
                f"{index}/{len(species_list)}"
            )

            try:

                result = process_species(
                    species,
                    source_id
                )

                results.append(result)

                print("\nSpecies result:")

                print("Fetched:", result["fetched"])

                print("Inserted:", result["inserted"])

                print("Duplicates:", result["duplicates"])

                print("Invalid:", result["invalid"])

                print("Status:", result["status"])

            except requests.RequestException as error:

                print(
                    "\nAPI failed for:",
                    species["scientific_name"]
                )

                print("Error:", error)

                results.append({
                    "species": species["scientific_name"],
                    "fetched": 0,
                    "inserted": 0,
                    "duplicates": 0,
                    "invalid": 0,
                    "status": "API_FAILED"
                })

            except Exception as error:

                print(
                    "\nSpecies processing failed:",
                    species["scientific_name"]
                )

                print("Error:", error)

                results.append({
                    "species": species["scientific_name"],
                    "fetched": 0,
                    "inserted": 0,
                    "duplicates": 0,
                    "invalid": 0,
                    "status": "FAILED"
                })

            time.sleep(REQUEST_DELAY)

        # ==================================
        # FINAL REPORT
        # ==================================

        total_fetched = sum(
            item["fetched"] for item in results
        )

        total_inserted = sum(
            item["inserted"] for item in results
        )

        total_duplicates = sum(
            item["duplicates"] for item in results
        )

        total_invalid = sum(
            item["invalid"] for item in results
        )

        completed = sum(
            item["status"] == "COMPLETED"
            for item in results
        )

        skipped = sum(
            item["status"] == "SKIPPED"
            for item in results
        )

        failed = len(results) - completed - skipped

        print("\n======================================")

        print(" BLUEFIN COLLECTION REPORT")

        print("======================================")

        print("Species processed:", len(results))

        print("Completed:", completed)

        print("Skipped:", skipped)

        print("Failed:", failed)

        print("--------------------------------------")

        print("Total fetched:", total_fetched)

        print("Total inserted:", total_inserted)

        print("Total duplicates:", total_duplicates)

        print("Total invalid:", total_invalid)

        print("======================================")

        print(" COLLECTION FINISHED")

        print("======================================")

        print("\nFailed species:")

        for item in results:

            if item["status"] not in (
                "COMPLETED",
                "SKIPPED"
            ):

                print(
                    item["species"],
                    "-",
                    item["status"]
                )

    finally:

        session.close()

        engine.dispose()


# ==========================================
# 15. PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":

    run_ingestion()