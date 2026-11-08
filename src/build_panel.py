"""Turn UCDP GED events into a country-month panel of fatalities.

Output columns (one row per country in config.PANEL_COUNTRIES and month, 1989 on):
    gwcode, country, month, sb_deaths, is_deaths, ns_deaths, os_deaths

sb_deaths  state-based *intrastate* battle deaths (type 1, side B not a state)
is_deaths  state-based *interstate* battle deaths (type 1, side B a state)
ns_deaths  non-state conflict deaths (type 2)
os_deaths  one-sided violence against civilians (type 3)

config.ONSET_VIOLENCE picks which of these define the onset target.
"""
import pandas as pd

from src.config import COUNTRY_START, PROCESSED_DIR, PANEL_COUNTRIES
from src.download import ged_csv_path

GED_COLUMNS = ["type_of_violence", "country_id", "date_start", "best", "gwnob"]
PANEL_START = "1989-01"  # GED's first year; gives peace history before 1995


def load_ged(path=None, countries=PANEL_COUNTRIES):
    ged = pd.read_csv(path or ged_csv_path(), usecols=GED_COLUMNS,
                      dtype={"gwnob": "string"})
    ged = ged[ged["country_id"].isin(countries)]
    # Events spanning several months are assigned to the month they started.
    ged["month"] = pd.to_datetime(ged["date_start"]).dt.to_period("M")
    return ged


def monthly_deaths(ged):
    state_based = ged["type_of_violence"] == 1
    kind = pd.Series(pd.NA, index=ged.index, dtype="string")
    kind[state_based & ged["gwnob"].isna()] = "sb_deaths"
    kind[state_based & ged["gwnob"].notna()] = "is_deaths"
    kind[ged["type_of_violence"] == 2] = "ns_deaths"
    kind[ged["type_of_violence"] == 3] = "os_deaths"
    return (ged.assign(kind=kind).dropna(subset=["kind"])
            .pivot_table(index=["country_id", "month"], columns="kind",
                         values="best", aggfunc="sum", fill_value=0)
            .rename_axis(index=["gwcode", "month"], columns=None))


def empty_panel(end_month):
    """Every panel country-month, so months with no events become zeros."""
    months = pd.period_range(PANEL_START, end_month, freq="M")
    idx = pd.MultiIndex.from_product([sorted(PANEL_COUNTRIES), months],
                                     names=["gwcode", "month"])
    panel = pd.DataFrame(index=idx).reset_index()
    for gw, start in COUNTRY_START.items():
        too_early = (panel["gwcode"] == gw) & (panel["month"] < pd.Period(start, "M"))
        panel = panel[~too_early]
    return panel


def build_panel(ged):
    deaths = monthly_deaths(ged)
    panel = empty_panel(ged["month"].max()).merge(
        deaths.reset_index(), on=["gwcode", "month"], how="left")
    cols = ["sb_deaths", "is_deaths", "ns_deaths", "os_deaths"]
    for col in cols:
        if col not in panel:
            panel[col] = 0
    panel[cols] = panel[cols].fillna(0).astype(int)
    panel.insert(1, "country", panel["gwcode"].map(PANEL_COUNTRIES))
    return panel.sort_values(["gwcode", "month"]).reset_index(drop=True)


if __name__ == "__main__":
    panel = build_panel(load_ged())
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "panel_ged.parquet"
    panel.assign(month=panel["month"].astype(str)).to_parquet(out, index=False)
    print(f"{len(panel):,} country-months, {panel['gwcode'].nunique()} countries -> {out}")
