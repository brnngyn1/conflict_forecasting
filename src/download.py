"""Download raw datasets into data/raw/.

UCDP GED is fetched automatically. The other sources need an account or a
manual download; see the instructions printed by `python -m src.download`.
"""
import zipfile

import requests

from src.config import GED_URL, GED_VERSION, RAW_DIR

MANUAL_SOURCES = """
Manual downloads (save into data/raw/):
  ACLED  - acleddata.com (free account) "Africa aggregated data" .xlsx
           -> data/raw/acled/
  ICEWS  - Harvard Dataverse, "ICEWS Coded Event Data" (doi:10.7910/DVN/28075),
           "Download all" -> data/raw/icews/dataverse_files.zip
  REIGN  - https://jonathanmpowell.com/coups/ regimelist.xlsx, leaderlist.xlsx,
           electionlist.xlsx -> data/raw/reign2026/
  Coups  - same page, Powell & Thyne coup CSV -> data/raw/coups/
  Borders - https://correlatesofwar.org/data-sets/direct-contiguity/ v3.2 zip,
           unzipped -> data/raw/contiguity/
"""


def ged_csv_path():
    return RAW_DIR / f"GEDEvent_v{GED_VERSION[:2]}_{GED_VERSION[2:]}.csv"


def download_ged(force=False):
    """Fetch and unzip UCDP GED. Returns the path to the CSV."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / f"ged{GED_VERSION}-csv.zip"
    if force or not zip_path.exists():
        print(f"Downloading {GED_URL}")
        with requests.get(GED_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(zip_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
    with zipfile.ZipFile(zip_path) as z:
        csv_names = [n for n in z.namelist() if n.endswith(".csv")]
        z.extract(csv_names[0], RAW_DIR)
        extracted = RAW_DIR / csv_names[0]
    if extracted != ged_csv_path():
        extracted.replace(ged_csv_path())
    print(f"GED saved to {ged_csv_path()}")
    return ged_csv_path()


if __name__ == "__main__":
    download_ged()
    print(MANUAL_SOURCES)
