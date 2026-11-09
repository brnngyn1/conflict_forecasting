"""Project-wide settings: paths, study design, and the country list."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

# --- Study design -----------------------------------------------------------
STUDY_START = "1995-01"
STUDY_END = "2023-12"
TRAIN_END_YEAR = 2014          # first training window: 1995-2014
TEST_YEARS = range(2015, 2024)  # rolling evaluation, one test year at a time

ONSET_DEATHS = 25      # deaths in a month that count as conflict
PEACE_MONTHS = int(os.environ.get("PEACE_MONTHS", 12))  # months below ONSET_DEATHS required before an onset
# Non-default peace windows write their own targets file so the main run is untouched,
# e.g. PEACE_MONTHS=6 python -m src.target  ->  targets_peace6.parquet
PEACE_SUFFIX = "" if PEACE_MONTHS == 12 else f"_peace{PEACE_MONTHS}"
TARGETS_FILE = f"targets{PEACE_SUFFIX}.parquet"
# UCDP GED violence types that can produce an onset. Each type is coded
# separately (ONSET_DEATHS after PEACE_MONTHS below it, for that type), and an
# onset of any type counts; see target.py.
#   sb_deaths intrastate state-based, is_deaths interstate,
#   ns_deaths non-state, os_deaths one-sided (against civilians).
# Use ["sb_deaths"] for intrastate armed conflict only.
ONSET_VIOLENCE = ["sb_deaths", "is_deaths", "ns_deaths", "os_deaths"]
HORIZONS = range(1, 7)  # forecast 1..6 months ahead
COST_RATIOS = [1, 2, 5, 10, 20]  # cost of a missed onset relative to a false alarm

# UCDP GED: version 25.1 covers 1989-2024. The earlier years give the
# 12-month peace history needed for 1995 onsets.
GED_VERSION = "251"
GED_URL = f"https://ucdp.uu.se/downloads/ged/ged{GED_VERSION}-csv.zip"

# --- Sub-Saharan Africa, Gleditsch-Ward codes (GED's country_id) ------------
# Sudan is included following the World Bank definition; drop 625 to follow
# the UN definition instead. South Sudan exists from July 2011.
SSA_COUNTRIES = {
    402: "Cape Verde", 403: "Sao Tome and Principe", 404: "Guinea-Bissau",
    411: "Equatorial Guinea", 420: "Gambia", 432: "Mali", 433: "Senegal",
    434: "Benin", 435: "Mauritania", 436: "Niger", 437: "Ivory Coast",
    438: "Guinea", 439: "Burkina Faso", 450: "Liberia", 451: "Sierra Leone",
    452: "Ghana", 461: "Togo", 471: "Cameroon", 475: "Nigeria", 481: "Gabon",
    482: "Central African Republic", 483: "Chad", 484: "Congo",
    490: "DR Congo", 500: "Uganda", 501: "Kenya", 510: "Tanzania",
    516: "Burundi", 517: "Rwanda", 520: "Somalia", 522: "Djibouti",
    530: "Ethiopia", 531: "Eritrea", 540: "Angola", 541: "Mozambique",
    551: "Zambia", 552: "Zimbabwe", 553: "Malawi", 560: "South Africa",
    565: "Namibia", 570: "Lesotho", 571: "Botswana", 572: "Eswatini",
    580: "Madagascar", 581: "Comoros", 590: "Mauritius", 591: "Seychelles",
    625: "Sudan", 626: "South Sudan",
}

# North Africa: added to the panel so models can *train* on more onsets.
# Evaluation is always on SSA_COUNTRIES only (see evaluate.py --train-region).
NORTH_AFRICA = {600: "Morocco", 615: "Algeria", 616: "Tunisia", 620: "Libya", 651: "Egypt"}

# Every country the data pipeline builds (panel, features, targets).
PANEL_COUNTRIES = SSA_COUNTRIES | NORTH_AFRICA

# Countries that did not exist for the whole period: first month in the panel.
COUNTRY_START = {626: "2011-07"}

# Country names used by other datasets that differ from PANEL_COUNTRIES.
# (REIGN uses COW codes, which equal GW codes for every SSA country.)
NAME_ALIASES = {
    "Democratic Republic of Congo": 490, "Congo, The Democratic Republic of the": 490,
    "Republic of Congo": 484, "Cote d'Ivoire": 437, "Côte d'Ivoire": 437,
    "eSwatini": 572, "Swaziland": 572, "Tanzania, United Republic of": 510,
    "Gambia, The": 420, "Cabo Verde": 402,
}


def name_to_gwcode(names):
    """Map a Series of country names to GW codes (NaN if not in the panel)."""
    lookup = {name: gw for gw, name in PANEL_COUNTRIES.items()} | NAME_ALIASES
    return names.map(lookup)
