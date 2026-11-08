"""Violence in neighbouring countries -> country-month spillover features.

Inputs:
  UCDP GED (already downloaded), for every panel country (all of Africa)
  *and* any neighbours outside it (e.g. Israel for Egypt).
  COW Direct Contiguity v3.2 (data/raw/contiguity/), land borders only
  (conttype 1), from https://correlatesofwar.org/data-sets/direct-contiguity/.
  It ends in 2016; African land borders have not changed since, so dyads
  still open in December 2016 are extended to the end of the study.

All features use neighbours' violence in month t or earlier. Deaths are all
four GED types combined.
"""
import numpy as np
import pandas as pd

from src.build_panel import PANEL_START, load_ged, monthly_deaths
from src.config import ONSET_DEATHS, PROCESSED_DIR, RAW_DIR, PANEL_COUNTRIES, STUDY_END

CONTIGUITY_CSV = RAW_DIR / "contiguity" / "DirectContiguity320" / "contdir.csv"
COW_END = 201612  # last month in contiguity v3.2


def load_borders():
    """Land-border dyads as (gwcode, neighbour, begin, end) in both directions."""
    c = pd.read_csv(CONTIGUITY_CSV)
    c = c[c["conttype"] == 1]
    both = pd.concat([
        c.rename(columns={"statelno": "gwcode", "statehno": "neighbour"}),
        c.rename(columns={"statehno": "gwcode", "statelno": "neighbour"}),
    ])[["gwcode", "neighbour", "begin", "end"]]
    both = both[both["gwcode"].isin(PANEL_COUNTRIES)]
    to_period = lambda yyyymm: pd.Period(year=yyyymm // 100, month=yyyymm % 100, freq="M")
    both["begin"] = both["begin"].map(to_period)
    both["end"] = [pd.Period(STUDY_END, "M") if e == COW_END else to_period(e)
                   for e in both["end"]]
    return both.reset_index(drop=True)


def neighbour_features(deaths, borders, months):
    """Spillover features from neighbour deaths.

    deaths: DataFrame with gwcode, month, deaths (one row per country-month;
            missing months count as 0). borders: output of load_borders().
    """
    dyads = pd.DataFrame(
        [(b.gwcode, b.neighbour, m) for b in borders.itertuples()
         for m in months if b.begin <= m <= b.end],
        columns=["gwcode", "neighbour", "month"])

    d = deaths.set_index(["gwcode", "month"])["deaths"]
    full = d.reindex(pd.MultiIndex.from_product(
        [sorted(set(dyads["neighbour"])), months], names=["gwcode", "month"]), fill_value=0)
    full = full.to_frame().reset_index()
    g = full.groupby("gwcode", sort=False)["deaths"]
    full["sum12"] = g.transform(lambda s: s.rolling(12, min_periods=1).sum())
    full["active"] = (full["deaths"] >= ONSET_DEATHS).astype(int)
    full["active12"] = (full.groupby("gwcode", sort=False)["active"].transform(
        lambda s: s.rolling(12, min_periods=1).max()))

    nb = dyads.merge(full.rename(columns={"gwcode": "neighbour"}),
                     on=["neighbour", "month"], how="left")
    out = nb.groupby(["gwcode", "month"]).agg(
        nb_count=("neighbour", "size"),
        nb_deaths=("deaths", "sum"),
        nb_deaths_sum12=("sum12", "sum"),
        nb_max_deaths_sum12=("sum12", "max"),
        nb_active=("active", "sum"),
        nb_active_12m=("active12", "sum"),
    ).reset_index()
    for col in ["nb_deaths", "nb_deaths_sum12", "nb_max_deaths_sum12"]:
        out[f"{col}_log"] = np.log1p(out.pop(col))
    out["nb_active_12m_share"] = out["nb_active_12m"] / out["nb_count"]
    return out


def build():
    borders = load_borders()
    countries = set(PANEL_COUNTRIES) | set(borders["neighbour"])
    by_type = monthly_deaths(load_ged(countries=countries))
    deaths = by_type.sum(axis=1).rename("deaths").reset_index()
    months = pd.period_range(PANEL_START, STUDY_END, freq="M")
    return neighbour_features(deaths, borders, months)


if __name__ == "__main__":
    out = build()
    path = PROCESSED_DIR / "spillover_cm.parquet"
    out.assign(month=out["month"].astype(str)).to_parquet(path, index=False)
    print(f"{len(out):,} rows, {out['gwcode'].nunique()} countries -> {path}")
    print(out[(out["gwcode"] == 439) & out["month"].astype(str).isin(
        ["2012-01", "2015-01", "2018-01"])].T)
