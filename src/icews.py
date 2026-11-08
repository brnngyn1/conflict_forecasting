"""ICEWS coded event data -> country-month counts by CAMEO quad class.

Input: data/raw/icews/dataverse_files.zip, the full Harvard Dataverse
download (yearly files 1995-2022 plus weekly 2023 updates, some nested
zips). Files are read straight from the archive; nothing is unpacked.

Events are assigned to the country where they took place. Weekly update
files repeat some events, so rows are de-duplicated by Event ID.

CAMEO quad classes by root code:
    01-05 verbal cooperation    06-09 material cooperation
    10-14 verbal conflict       15-20 material conflict
Protests (root 14) are also counted separately.
"""
import io
import re
import zipfile

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, RAW_DIR, name_to_gwcode

ICEWS_ZIP = RAW_DIR / "icews" / "dataverse_files.zip"
COLUMNS = ["Event ID", "Event Date", "CAMEO Code", "Intensity", "Country"]
EVENT_FILE = re.compile(r"(events\.\d{4}|\d{8}-icews-events)", re.IGNORECASE)


def cameo_root(code):
    """Two-digit CAMEO root from a code whose leading zero may be lost.

    Codes are 3 digits ("190", "010") or 4 ("1043", "0841"). If a leading
    zero was dropped, "010" becomes "10" and "0841" becomes "841"; roots
    never exceed 20, so a 3-digit code starting above 20 lost its zero.
    """
    code = code.str.strip().str.replace(r"\.0$", "", regex=True)
    first2 = pd.to_numeric(code.str[:2], errors="coerce")
    root = pd.Series(np.nan, index=code.index)
    root[code.str.len() >= 4] = first2
    three = code.str.len() == 3
    root[three & (first2 <= 20)] = first2
    root[three & (first2 > 20)] = pd.to_numeric(code.str[0], errors="coerce")
    root[code.str.len() <= 2] = pd.to_numeric(code.str[0], errors="coerce")
    return root


def read_events(raw):
    df = pd.read_csv(raw, sep="\t", dtype=str, encoding_errors="replace",
                     usecols=lambda c: c.lstrip("﻿") in COLUMNS)
    df.columns = [c.lstrip("﻿") for c in df.columns]
    df["gwcode"] = name_to_gwcode(df["Country"])
    return df.dropna(subset=["gwcode"])


def iter_event_tables(archive):
    """Yield (name, events) for every event table, unpacking nested zips."""
    for name in archive.namelist():
        if not EVENT_FILE.search(name):
            continue
        if name.endswith(".zip"):
            inner = zipfile.ZipFile(io.BytesIO(archive.read(name)))
            yield from iter_event_tables(inner)
        else:
            with archive.open(name) as f:
                yield name, read_events(f)


def build():
    parts = []
    with zipfile.ZipFile(ICEWS_ZIP) as archive:
        for name, df in iter_event_tables(archive):
            print(f"  {name}: {len(df):,} panel-country events")
            parts.append(df)
    ev = pd.concat(parts, ignore_index=True).drop_duplicates("Event ID")
    ev["month"] = pd.to_datetime(ev["Event Date"], errors="coerce").dt.to_period("M")
    ev["root"] = cameo_root(ev["CAMEO Code"])
    ev["intensity"] = pd.to_numeric(ev["Intensity"], errors="coerce")
    ev = ev.dropna(subset=["month", "root"])

    quad = pd.cut(ev["root"], bins=[0, 5, 9, 14, 20],
                  labels=["verbal_coop", "material_coop", "verbal_conf", "material_conf"])
    ev = ev.assign(quad=quad, protest=(ev["root"] == 14).astype(int),
                   gwcode=ev["gwcode"].astype(int))
    counts = ev.pivot_table(index=["gwcode", "month"], columns="quad",
                            values="Event ID", aggfunc="count", fill_value=0,
                            observed=False)
    counts.columns = [f"icews_{c}" for c in counts.columns]
    g = ev.groupby(["gwcode", "month"])
    counts["icews_protest"] = g["protest"].sum()
    counts["icews_total"] = g.size()
    counts["icews_mean_intensity"] = g["intensity"].mean()
    out = counts.reset_index()
    print(f"ICEWS coverage: {ev['month'].min()}..{ev['month'].max()}")
    return out


if __name__ == "__main__":
    out = build()
    path = PROCESSED_DIR / "icews_cm.parquet"
    out.assign(month=out["month"].astype(str)).to_parquet(path, index=False)
    print(f"{len(out):,} country-months -> {path}")
