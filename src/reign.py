"""REIGN regime, leader and election lists -> country-month political features.

Inputs (data/raw/reign2026/): regimelist.xlsx, leaderlist.xlsx,
electionlist.xlsx, the April 2026 updates of the REIGN lists maintained at
https://jonathanmpowell.com/coups/. They use COW codes, which match GW codes
for SSA. (The original REIGN CSVs, which stop in mid-2021, are kept in
data/raw/reign/ for reference but no longer used.)

Open-ended regimes and leaders (no end date) run to the end of the study
period. Election coding for 2022-2023 is thinner than earlier years.

Election features use only information available at the forecast month,
except election_next_6m, which relies on regular elections being scheduled
in advance (only "Vote, As Scheduled" and "Upcoming, Scheduled" count).
"""
import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, RAW_DIR, PANEL_COUNTRIES, STUDY_END

REIGN_DIR = RAW_DIR / "reign2026"
CAP = 240  # cap durations at 20 years

REGIME_GROUPS = {
    "presidential": "democracy", "parliamentary": "democracy",
    "party-based": "party", "party-personal": "party", "party-military": "party",
    "party-personal-military": "party",
    "personal": "personal", "personalist": "personal",
    "military": "military", "military personal": "military",
    "indirect military": "military", "provisional military": "military",
}  # everything else (provisional, warlordism, monarchy, ...) -> "other"


def spells_to_months(spells, value_cols):
    """Expand [start, end] spells to one row per country-month.

    If spells overlap in a month, the one that started latest wins. The last
    spell of each country is extended to STUDY_END.
    """
    spells = spells.sort_values(["gwcode", "start"]).copy()
    spells["end"] = spells[["start", "end"]].max(axis=1)
    last = spells.groupby("gwcode")["start"].transform("max") == spells["start"]
    spells.loc[last, "end"] = pd.Period(STUDY_END, "M")
    rows = [(r.gwcode, m, r.start, *[getattr(r, c) for c in value_cols])
            for r in spells.itertuples()
            for m in pd.period_range(r.start, r.end, freq="M")]
    out = pd.DataFrame(rows, columns=["gwcode", "month", "spell_start", *value_cols])
    out = out.sort_values("spell_start").drop_duplicates(["gwcode", "month"], keep="last")
    return out.sort_values(["gwcode", "month"]).reset_index(drop=True)


def regime_features():
    r = pd.read_excel(REIGN_DIR / "regimelist.xlsx")
    r = r[r["cowcode"].isin(PANEL_COUNTRIES)].rename(columns={"cowcode": "gwcode"})
    # Start dates mix Excel dates and "m/d/Y" text; a blank end means ongoing.
    r["start"] = pd.to_datetime(r["gwf_startdate"], format="mixed").dt.to_period("M")
    r["end"] = (pd.to_datetime(r["gwf_enddate"]).dt.to_period("M")
                .fillna(pd.Period(STUDY_END, "M")))
    r["regime"] = (r["gwf_regimetype"].str.strip().str.lower()
                   .map(REGIME_GROUPS).fillna("other"))
    m = spells_to_months(r, ["regime"])
    m["regime_months"] = ((m["month"] - m["spell_start"]).apply(lambda d: d.n)).clip(upper=CAP)
    dummies = pd.get_dummies(m["regime"], prefix="regime", dtype=int)
    return pd.concat([m[["gwcode", "month", "regime_months"]], dummies], axis=1)


def leader_features():
    l = pd.read_excel(REIGN_DIR / "leaderlist.xlsx")
    l = l[l["ccode"].isin(PANEL_COUNTRIES)].rename(columns={"ccode": "gwcode"})
    l["start"] = pd.PeriodIndex.from_fields(year=l["syear"], month=l["smonth"], freq="M")
    # Leaders still in office have no end date; run them to the study end.
    ended = l["eyear"].notna() & l["emonth"].notna()
    l["end"] = [pd.Period(year=int(y), month=int(mo), freq="M") if e
                else pd.Period(STUDY_END, "M")
                for y, mo, e in zip(l["eyear"].fillna(0), l["emonth"].fillna(1), ended)]
    m = spells_to_months(l, ["birthyear", "militarycareer"])
    m["leader_tenure"] = (m["month"] - m["spell_start"]).apply(lambda d: d.n).clip(upper=CAP)
    m["leader_age"] = m["month"].dt.year - m["birthyear"]
    m["leader_military"] = m["militarycareer"]
    new_leader = (m["leader_tenure"] == 0).astype(float)
    m["leader_changes_12m"] = new_leader.groupby(m["gwcode"]).transform(
        lambda s: s.rolling(12, min_periods=1).sum())
    return m[["gwcode", "month", "leader_tenure", "leader_age",
              "leader_military", "leader_changes_12m"]]


def election_features(grid):
    e = pd.read_excel(REIGN_DIR / "electionlist.xlsx")
    e = e.dropna(subset=["ccode", "elec_year", "elec_month"])
    e = e[e["ccode"].isin(PANEL_COUNTRIES)].rename(columns={"ccode": "gwcode"})
    e["gwcode"] = e["gwcode"].astype(int)
    e["month"] = pd.PeriodIndex.from_fields(
        year=e["elec_year"].astype(int), month=e["elec_month"].astype(int), freq="M")
    event = e["event"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    flags = pd.DataFrame({
        "gwcode": e["gwcode"], "month": e["month"],
        "held": event.str.startswith("vote"),
        "scheduled": event.isin(["vote, as scheduled", "upcoming, scheduled"]),
        "irregular": event.str.contains("regime failure|voided|anulled|delay|not met"),
    }).groupby(["gwcode", "month"]).max().astype(int).reset_index()

    m = grid.merge(flags, on=["gwcode", "month"], how="left").fillna(
        {"held": 0, "scheduled": 0, "irregular": 0})
    g = m.groupby("gwcode", sort=False)
    pos = g.cumcount()
    last_held = pos.where(m["held"] == 1).groupby(m["gwcode"]).ffill()
    m["months_since_election"] = (pos - last_held).fillna(CAP).clip(upper=CAP)
    upcoming = sum(g["scheduled"].shift(-k).fillna(0) for k in range(1, 7))
    m["election_next_6m"] = (upcoming > 0).astype(int)
    m["election_irregular_12m"] = g["irregular"].transform(
        lambda s: s.rolling(12, min_periods=1).sum())
    return m[["gwcode", "month", "months_since_election",
              "election_next_6m", "election_irregular_12m"]]


def build():
    months = pd.period_range("1989-01", STUDY_END, freq="M")
    grid = pd.MultiIndex.from_product([sorted(PANEL_COUNTRIES), months],
                                      names=["gwcode", "month"]).to_frame(index=False)
    out = (grid.merge(regime_features(), on=["gwcode", "month"], how="left")
               .merge(leader_features(), on=["gwcode", "month"], how="left")
               .merge(election_features(grid), on=["gwcode", "month"], how="left"))
    regime_cols = [c for c in out if c.startswith("regime_") and c != "regime_months"]
    out[regime_cols] = out[regime_cols].fillna(0).astype(int)
    return out


if __name__ == "__main__":
    out = build()
    path = PROCESSED_DIR / "reign_cm.parquet"
    out.assign(month=out["month"].astype(str)).to_parquet(path, index=False)
    print(f"{len(out):,} rows -> {path}")
    print(out.drop(columns=["gwcode", "month"]).describe().T[["count", "mean", "min", "max"]])
