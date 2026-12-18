from pathlib import Path
import os
import csv
import time
import requests

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env", override=True)

OBIS_API = "https://api.obis.org/v3/occurrence"

WORMS_API = (
    "https://www.marinespecies.org/rest/"
    "AphiaRecordByAphiaID"
)

PARAMS = {
    "size": 100,
    "marine": "true",
    "taxonid": 10194
}

REJECTION_FILE = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "obis_species_rejections.csv"
)


# ==================================================
# 2. DATABASE CONNECTION
# ==================================================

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


# ==================================================
# 3. HTTP SESSION
# ==================================================

session = requests.Session()

session.headers.update({
    "User-Agent": "BluefinMarineResearch/1.0"
})


# ==================================================
# 4. FETCH OBIS OCCURRENCES
# ==================================================

def fetch_obis_records():

    print("\nFetching marine fish records from OBIS...")

    response = session.get(
        OBIS_API,
        params=PARAMS,
        timeout=60
    )

    response.raise_for_status()

    records = response.json().get("results", [])

    print("OBIS records received:", len(records))

    return records


# ==================================================
# 5. VALIDATE TAXON USING WORMS
# ==================================================

def validate_with_worms(aphia_id):

    url = f"{WORMS_API}/{aphia_id}"

    try:

        response = session.get(
            url,
            params={"marine_only": "true"},
            timeout=30
        )

        response.raise_for_status()

        record = response.json()

        if not isinstance(record, dict):
            return None, "Invalid WoRMS response"

        rank = str(record.get("rank") or "").strip().lower()

        status = str(record.get("status") or "").strip().lower()

        is_marine = record.get("isMarine")

        if rank != "species":
            return None, f"Rejected taxonomic rank: {rank}"

        if status != "accepted":
            return None, f"Rejected taxonomic status: {status}"

        if is_marine != 1:
            return None, "Taxon is not confirmed marine"

        accepted_name = record.get("valid_name")
        valid_aphia_id = record.get("valid_AphiaID")

        if not accepted_name or not valid_aphia_id:
            return None, "Missing accepted name or Aphia ID"

        # Ensure the accepted Aphia ID is also a species.
        # If it differs from the original ID, validate it too.
        if int(valid_aphia_id) != int(aphia_id):

            return validate_with_worms(int(valid_aphia_id))

        return {
            "scientific_name": accepted_name,
            "aphia_id": int(valid_aphia_id),
            "taxon_rank": "Species",
            "family": record.get("family"),
            "genus": record.get("genus")
        }, None

    except requests.RequestException as error:

        return None, f"WoRMS API error: {error}"

    except (ValueError, TypeError) as error:

        return None, f"Invalid taxonomic data: {error}"


# ==================================================
# 6. DISCOVER UNIQUE SPECIES
# ==================================================

def discover_species(records):

    discovered = {}
    rejected = []

    unique_ids = {}

    for record in records:

        name = record.get("scientificName")
        aphia_id = record.get("aphiaID")

        if not name or not aphia_id:
            rejected.append({
                "obis_name": name,
                "aphia_id": aphia_id,
                "reason": "Missing scientific name or Aphia ID",
                "worms_name": "",
                "worms_rank": ""
            })
            continue

        try:
            aphia_id = int(aphia_id)
        except (ValueError, TypeError):
            rejected.append({
                "obis_name": name,
                "aphia_id": aphia_id,
                "reason": "Invalid Aphia ID",
                "worms_name": "",
                "worms_rank": ""
            })
            continue

        unique_ids[aphia_id] = name

    print("Unique Aphia IDs:", len(unique_ids))

    for aphia_id, obis_name in unique_ids.items():

        print("Validating:", obis_name, "| Aphia ID:", aphia_id)

        details, reason = validate_with_worms(aphia_id)

        if details is None:

            rejected.append({
                "obis_name": obis_name,
                "aphia_id": aphia_id,
                "reason": reason,
                "worms_name": "",
                "worms_rank": ""
            })

            print("  REJECTED:", reason)

        else:

            accepted_name = details["scientific_name"]

            discovered[accepted_name] = details

            print("  VERIFIED:", accepted_name)

        # Avoid sending requests too quickly.
        time.sleep(0.2)

    return discovered, rejected


# ==================================================
# 7. SAVE REJECTED RECORDS
# ==================================================

def save_rejections(rejected):

    with open(
        REJECTION_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "obis_name",
                "aphia_id",
                "reason",
                "worms_name",
                "worms_rank"
            ]
        )

        writer.writeheader()
        writer.writerows(rejected)

    print("\nRejection report saved:")
    print(REJECTION_FILE)


# ==================================================
# 8. REGISTER VERIFIED SPECIES
# ==================================================

def register_species(species):

    inserted = 0
    updated = 0
    conflicts = 0

    with engine.begin() as connection:

        for name, details in species.items():

            existing = connection.execute(
                text("""
                    SELECT id, aphia_id
                    FROM fish_species
                    WHERE scientific_name = :name
                """),
                {"name": name}
            ).mappings().first()

            if existing:

                old_aphia_id = existing["aphia_id"]

                if (
                    old_aphia_id is not None
                    and int(old_aphia_id) != details["aphia_id"]
                ):

                    print(
                        "CONFLICT:",
                        name,
                        "Existing Aphia ID:",
                        old_aphia_id,
                        "New Aphia ID:",
                        details["aphia_id"]
                    )

                    conflicts += 1
                    continue

                connection.execute(
                    text("""
                        UPDATE fish_species
                        SET
                            aphia_id = :aphia_id,
                            taxon_rank = :taxon_rank,
                            family = :family,
                            genus = :genus
                        WHERE id = :id
                    """),
                    {
                        "id": existing["id"],
                        "aphia_id": details["aphia_id"],
                        "taxon_rank": details["taxon_rank"],
                        "family": details["family"],
                        "genus": details["genus"]
                    }
                )

                updated += 1

            else:

                connection.execute(
                    text("""
                        INSERT INTO fish_species (
                            scientific_name,
                            family,
                            genus,
                            aphia_id,
                            taxon_rank
                        )
                        VALUES (
                            :name,
                            :family,
                            :genus,
                            :aphia_id,
                            :taxon_rank
                        )
                        ON CONFLICT (scientific_name)
                        DO NOTHING
                    """),
                    {
                        "name": name,
                        "family": details["family"],
                        "genus": details["genus"],
                        "aphia_id": details["aphia_id"],
                        "taxon_rank": details["taxon_rank"]
                    }
                )

                inserted += 1

                print("REGISTERED:", name)

    print("\n========== REGISTRATION SUMMARY ==========")
    print("New species registered:", inserted)
    print("Existing species updated:", updated)
    print("Aphia ID conflicts:", conflicts)


# ==================================================
# 9. MAIN FUNCTION
# ==================================================

def main():

    records = fetch_obis_records()

    species, rejected = discover_species(records)

    print("\nVerified species discovered:", len(species))
    print("Rejected records:", len(rejected))

    register_species(species)

    save_rejections(rejected)

    print("\nBluefin species registration completed!")


if __name__ == "__main__":

    try:
        main()

    except requests.RequestException as error:
        print("\nAPI connection failed:", error)

    except Exception as error:
        print("\nRegistration failed:", error)