import requests
import pandas as pd
import time
from pathlib import Path

# =====================================================
# BLUEFIN: ORIGINAL GBIF OCCURRENCE VERIFICATION
# Read-only audit. Does not modify PostgreSQL.
# =====================================================

RECORD_IDS = [
    "6506043416", "6506128415", "6506151428",
    "6506152417", "6506180412", "6506505413",
    "6506812403", "6506984438", "6507019421",
    "6507047416", "6507092405", "6506065409",
    "6506239428", "6506266417", "6506517415",
    "6506612417", "6506045426", "6506239427",
    "6506252410", "6506294429", "6506386435",
    "6506309406", "6506147403", "6506168412",
    "6506017418", "6506031412", "6506029428",
    "6506039417", "6506049406", "6506051432",
    "6506129419", "6506137435", "6506236415",
    "6506652428"
]

OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "model_evaluation"
    / "gbif_provenance_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "gbif_original_occurrence_records.csv"

FIELDS = [
    "key",
    "scientificName",
    "acceptedScientificName",
    "taxonKey",
    "acceptedTaxonKey",
    "kingdom",
    "phylum",
    "class",
    "order",
    "family",
    "genus",
    "species",
    "decimalLatitude",
    "decimalLongitude",
    "coordinateUncertaintyInMeters",
    "geodeticDatum",
    "eventDate",
    "verbatimEventDate",
    "year",
    "month",
    "day",
    "depth",
    "minimumDepthInMeters",
    "maximumDepthInMeters",
    "eventID",
    "parentEventID",
    "samplingProtocol",
    "eventRemarks",
    "occurrenceRemarks",
    "occurrenceStatus",
    "basisOfRecord",
    "recordedBy",
    "identifiedBy",
    "institutionCode",
    "collectionCode",
    "catalogNumber",
    "datasetKey",
    "datasetName",
    "publishingOrgKey",
    "country",
    "locality",
    "verbatimLocality",
    "lastCrawled",
    "lastInterpreted"
]

session = requests.Session()

session.headers.update({
    "User-Agent": "Bluefin-GBIF-Provenance-Audit/1.0"
})

results = []

print("=" * 65)
print("BLUEFIN GBIF ORIGINAL RECORD AUDIT")
print("=" * 65)

print("Total IDs:", len(RECORD_IDS))

for index, record_id in enumerate(RECORD_IDS, start=1):

    url = f"https://api.gbif.org/v1/occurrence/{record_id}"

    print(f"[{index}/{len(RECORD_IDS)}] Checking {record_id}")

    try:
        response = session.get(url, timeout=30)

        if response.status_code == 200:

            original = response.json()

            row = {
                field: original.get(field)
                for field in FIELDS
            }

            row["audit_status"] = "FOUND"
            row["requested_id"] = record_id

            results.append(row)

        else:

            results.append({
                "requested_id": record_id,
                "audit_status": f"HTTP_{response.status_code}"
            })

    except requests.RequestException as error:

        results.append({
            "requested_id": record_id,
            "audit_status": "REQUEST_ERROR",
            "error": str(error)
        })

    time.sleep(0.2)

df = pd.DataFrame(results)

df.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 65)
print("AUDIT SUMMARY")
print("=" * 65)

print("Total requested:", len(RECORD_IDS))
print("Records found:", (df["audit_status"] == "FOUND").sum())
print("Records not found:", (df["audit_status"] != "FOUND").sum())

if "scientificName" in df.columns:
    print("\nScientific names:")
    print(df["scientificName"].value_counts(dropna=False))

if "eventDate" in df.columns:
    print("\nOriginal event dates:")
    print(df["eventDate"].value_counts(dropna=False).head(15))

if "depth" in df.columns:
    print("\nOriginal depth values:")
    print(df["depth"].value_counts(dropna=False))

if "eventID" in df.columns:
    print("\nUnique event IDs:", df["eventID"].nunique(dropna=True))

if "parentEventID" in df.columns:
    print(
        "Unique parent event IDs:",
        df["parentEventID"].nunique(dropna=True)
    )

print("\nCSV saved to:")
print(OUTPUT_FILE)

print("\nAUDIT COMPLETED")