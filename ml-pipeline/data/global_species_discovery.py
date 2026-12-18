from pathlib import Path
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

OBIS_API = "https://api.obis.org/v3/checklist"

WORMS_API = (
    "https://www.marinespecies.org/rest/"
    "AphiaRecordByAphiaID"
)

PARAMS = {
    "scientificname": "Actinopterygii"
}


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

engine = create_engine(database_url, pool_pre_ping=True)

session = requests.Session()

session.headers.update({
    "User-Agent": "BluefinMarineResearch/1.0"
})


# ==========================================
# 3. FETCH OBIS CHECKLIST
# ==========================================

def fetch_checklist():

    print("Fetching OBIS fish checklist...")

    response = session.get(
        OBIS_API,
        params=PARAMS,
        timeout=60
    )

    response.raise_for_status()

    data = response.json()

    records = data.get("results", [])

    print("Records received:", len(records))
    print("Total reported by OBIS:", data.get("total"))

    return records


# ==========================================
# 4. VALIDATE WITH WORMS
# ==========================================

def validate_worms(aphia_id):

    url = f"{WORMS_API}/{aphia_id}"

    response = session.get(
        url,
        params={"marine_only": "true"},
        timeout=30
    )

    response.raise_for_status()

    record = response.json()

    if not isinstance(record, dict):
        return None

    if str(record.get("rank", "")).lower() != "species":
        return None

    if str(record.get("status", "")).lower() != "accepted":
        return None

    if record.get("isMarine") != 1:
        return None

    valid_id = record.get("valid_AphiaID")

    if not valid_id:
        return None

    # Do not accept a taxon with an unverified replacement ID.
    if int(valid_id) != int(aphia_id):
        return None

    return {
        "scientific_name": record.get("scientificname"),
        "aphia_id": int(valid_id),
        "taxon_rank": "Species",
        "family": record.get("family"),
        "genus": record.get("genus")
    }


# ==========================================
# 5. REGISTER SPECIES
# ==========================================

def register_species(species):

    inserted = 0
    existing = 0

    with engine.begin() as connection:

        for item in species:

            result = connection.execute(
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
                        :rank
                    )
                    ON CONFLICT (scientific_name)
                    DO NOTHING
                    RETURNING id
                """),
                {
                    "name": item["scientific_name"],
                    "family": item["family"],
                    "genus": item["genus"],
                    "aphia_id": item["aphia_id"],
                    "rank": item["taxon_rank"]
                }
            ).scalar_one_or_none()

            if result:
                inserted += 1
                print("REGISTERED:", item["scientific_name"])
            else:
                existing += 1

    print("\nRegistration summary")
    print("New species:", inserted)
    print("Already existing:", existing)


# ==========================================
# 6. MAIN FUNCTION
# ==========================================

def main():

    records = fetch_checklist()

    verified_species = {}

    for record in records:

        name = record.get("scientificName")

        rank = str(record.get("taxonRank", "")).lower()

        status = str(record.get("taxonomicStatus", "")).lower()

        aphia_id = record.get("taxonID")

        # Accept species-level taxa only.
        if rank != "species":
            continue

        if status != "accepted":
            continue

        if not aphia_id:
            continue

        print("\nChecking:", name)

        try:

            details = validate_worms(aphia_id)

            if details:

                verified_species[details["scientific_name"]] = details

                print("VERIFIED:", details["scientific_name"])

            else:
                print("REJECTED:", name)

        except requests.RequestException as error:

            print("API error:", name, error)

        time.sleep(0.2)

    print("\nVerified species:", len(verified_species))

    register_species(list(verified_species.values()))

    print("\nBluefin global discovery test completed!")


if __name__ == "__main__":

    try:
        main()

    except Exception as error:
        print("Discovery failed:", error)