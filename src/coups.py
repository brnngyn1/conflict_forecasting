"""Powell & Thyne coup list -> country-month coup history features.

Input: data/raw/coups/pt_*.csv from https://jonathanmpowell.com/coups/
(one row per coup attempt; coup = 2 successful, 1 failed). Uses COW codes,
which equal GW codes for SSA. Unlike REIGN, this runs to the present, so it
covers the 2021-2023 coups in Guinea, Sudan, Burkina Faso, Niger and Gabon.

All features count coups in month t or earlier, so they are known at the
forecast origin.
"""
import pandas as pd

from src.config import PROCESSED_DIR, RAW_DIR, PANEL_COUNTRIES, STUDY_END

COUP_DIR = RAW_DIR / "coups"
CAP = 240


def load_coups():
    path = sorted(COUP_DIR.glob("pt_*.csv"))[-1]
    c = pd.read_csv(path, encoding="latin-1")
    c = c[c["ccode"].isin(PANEL_COUNTRIES)].rename(columns={"ccode": "gwcode"})
    c["month"] = pd.PeriodIndex.from_fields(year=c["year"], month=c["month"], freq="M")
    return c


def build():
    c = load_coups()
    monthly = (c.assign(attempt=1, success=(c["coup"] == 2).astype(int))
                .groupby(["gwcode", "month"])[["attempt", "success"]].sum())
    months = pd.period_range("1989-01", STUDY_END, freq="M")
    grid = pd.MultiIndex.from_product([sorted(PANEL_COUNTRIES), months],
                                      names=["gwcode", "month"])
    m = monthly.reindex(grid, fill_value=0).reset_index()
    g = m.groupby("gwcode", sort=False)

    pos = g.cumcount()
    for col, name in [("attempt", "coup_months_since_attempt"),
                      ("success", "coup_months_since_success")]:
        # Use history before 1989 too, so long-ago coups are not "never".
        last = pos.where(m[col] > 0).groupby(m["gwcode"]).ffill()
        prior = c[c["month"] < months[0]]
        if col == "success":
            prior = prior[prior["coup"] == 2]
        before = prior.groupby("gwcode")["month"].max()
        gap_before = m["gwcode"].map(lambda gw: (months[0] - before[gw]).n
                                     if gw in before else None)
        m[name] = (pos - last).fillna(pos + gap_before).fillna(CAP).clip(upper=CAP)

    for w in (12, 60):
        m[f"coup_attempts_{w}m"] = g["attempt"].transform(
            lambda s: s.rolling(w, min_periods=1).sum())
    # Regional contagion: attempts elsewhere in the panel (all of Africa) over
    # the last 12 months.
    region = m.groupby("month")["attempt"].transform("sum")
    m["coup_region_attempts_12m"] = (region - m["attempt"]).groupby(m["gwcode"]).transform(
        lambda s: s.rolling(12, min_periods=1).sum())
    return m.drop(columns=["attempt", "success"])


if __name__ == "__main__":
    out = build()
    path = PROCESSED_DIR / "coups_cm.parquet"
    out.assign(month=out["month"].astype(str)).to_parquet(path, index=False)
    print(f"{len(out):,} rows -> {path}")
    print(out[(out["gwcode"] == 436) & (out["month"].astype(str).between("2023-06", "2023-09"))]
          .to_string(index=False))
