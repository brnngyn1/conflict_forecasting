"""ACLED weekly aggregated Africa data -> country-month event counts.

Input: the "Africa aggregated data" spreadsheet from acleddata.com, saved
under data/raw/acled/. Rows are admin1 x week x sub-event type.

Each week is assigned to the month in which it *ends*, so a month's
counts never include days from the following month (which could leak
the first days of an onset into a one-month-ahead forecast).

Coverage starts in 1997; earlier months are left missing.
"""
import pandas as pd

from src.config import PROCESSED_DIR, RAW_DIR, name_to_gwcode

ACLED_DIR = RAW_DIR / "acled"
EVENT_TYPES = {
    "Battles": "battles",
    "Explosions/Remote violence": "explosions",
    "Violence against civilians": "vac",
    "Protests": "protests",
    "Riots": "riots",
    "Strategic developments": "strategic",
}


def load_acled():
    cache = ACLED_DIR / "acled_africa_weekly.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    xlsx = sorted(ACLED_DIR.glob("*.xlsx"))[-1]
    df = pd.read_excel(xlsx)
    df.to_parquet(cache, index=False)  # reading the xlsx takes ~1 minute
    return df


def build():
    df = load_acled()
    df["gwcode"] = name_to_gwcode(df["COUNTRY"])
    df = df.dropna(subset=["gwcode"])
    df["gwcode"] = df["gwcode"].astype(int)
    df["month"] = (df["WEEK"] + pd.Timedelta(days=6)).dt.to_period("M")
    df["kind"] = df["EVENT_TYPE"].map(EVENT_TYPES)

    events = df.pivot_table(index=["gwcode", "month"], columns="kind",
                            values="EVENTS", aggfunc="sum", fill_value=0)
    events.columns = [f"acled_{c}" for c in events.columns]
    deaths = df[df["kind"].isin(["battles", "explosions", "vac"])].pivot_table(
        index=["gwcode", "month"], columns="kind", values="FATALITIES",
        aggfunc="sum", fill_value=0)
    deaths.columns = [f"acled_{c}_deaths" for c in deaths.columns]
    out = events.join(deaths, how="outer").fillna(0).astype(int).reset_index()
    out.attrs["first_month"] = str(df["month"].min())
    return out


if __name__ == "__main__":
    out = build()
    path = PROCESSED_DIR / "acled_cm.parquet"
    out.assign(month=out["month"].astype(str)).to_parquet(path, index=False)
    print(f"{len(out):,} country-months, {out['month'].min()}..{out['month'].max()} -> {path}")
