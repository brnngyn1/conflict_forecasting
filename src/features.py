"""Predictors known at the end of month t (the forecast origin).

Every feature here uses months <= t only, so it is safe for any horizon
(the one exception, REIGN's election_next_6m, is explained in reign.py).
Features are computed on the full panel *before* filtering to at-risk rows,
so trailing windows see conflict months too.

Feature groups (select with feature_columns(panel, groups)):
  ged    UCDP GED fatalities: levels, trailing sums, time since violence
  acled  ACLED event counts by type (from 1997; earlier months missing)
  icews  ICEWS event counts by CAMEO quad class (ends April 2023; later
         months carry the last observed value forward)
  reign  REIGN regime type, leader tenure/age, elections (ends mid-2021;
         carried forward, see reign.py)
  coups  Powell & Thyne coup history, own and regional (to the present)
  spillover  GED violence in land neighbours (incl. Algeria, Libya, Egypt);
         island states get 0

Missing source tables are skipped with a warning, so the pipeline still
runs on GED alone.

"""
import warnings

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR

DEATH_COLS = ["sb_deaths", "is_deaths", "ns_deaths", "os_deaths"]
WINDOWS = [3, 6, 12]
MAX_GAP = 120  # cap "months since" at 10 years

FEATURE_GROUPS = {
    "ged": ("sb_deaths_", "is_deaths_", "ns_deaths_", "os_deaths_",
            "months_since_active", "months_since_any", "active_months_"),
    "acled": ("acled_",),
    "icews": ("icews_",),
    "reign": ("regime_", "leader_", "election_", "months_since_election"),
    "coups": ("coup_",),
    "spillover": ("nb_",),
}


def months_since(flag, group):
    """Months since flag was last True within each country (capped)."""
    pos = flag.groupby(group).cumcount()
    last = pos.where(flag).groupby(group).ffill()
    return (pos - last).fillna(MAX_GAP).clip(upper=MAX_GAP)


def rolling_sum(df, col, window):
    return df.groupby("gwcode", sort=False)[col].transform(
        lambda s: s.rolling(window, min_periods=1).sum())


def load_source(name):
    path = PROCESSED_DIR / f"{name}_cm.parquet"
    if not path.exists():
        warnings.warn(f"{path.name} not found; run `python -m src.{name}` to add it")
        return None
    df = pd.read_parquet(path)
    df["month"] = pd.PeriodIndex(df["month"], freq="M")
    return df


def ged_features(panel):
    for col in DEATH_COLS:
        panel[f"{col}_log"] = np.log1p(panel[col])
        for w in WINDOWS:
            panel[f"{col}_sum{w}_log"] = np.log1p(rolling_sum(panel, col, w))
    any_violence = panel[DEATH_COLS].sum(axis=1) > 0
    # "active" = a month at or above the onset threshold (see target.py).
    panel["months_since_active"] = months_since(panel["active"], panel["gwcode"])
    panel["months_since_any_violence"] = months_since(any_violence, panel["gwcode"])
    # Per-type history: e.g. ongoing violence against civilians may precede
    # an intrastate onset. active_<type> comes from target.add_onsets.
    for col in [c for c in panel if c.startswith("active_") and c != "active_months_60"]:
        panel[f"months_since_{col}"] = months_since(panel[col], panel["gwcode"])
    panel["active_months_60"] = rolling_sum(panel.assign(a=panel["active"].astype(float)), "a", 60)
    return panel


def acled_features(panel):
    acled = load_source("acled")
    if acled is None:
        return panel
    raw = [c for c in acled if c.startswith("acled_")]
    panel = panel.merge(acled, on=["gwcode", "month"], how="left")
    covered = panel["month"] >= acled["month"].min()
    panel.loc[covered, raw] = panel.loc[covered, raw].fillna(0)
    for col in raw:
        panel[f"{col}_log"] = np.log1p(panel[col])
        panel[f"{col}_sum3_log"] = np.log1p(rolling_sum(panel, col, 3))
    return panel.drop(columns=raw)


def icews_features(panel):
    icews = load_source("icews")
    if icews is None:
        return panel
    counts = [c for c in icews if c.startswith("icews_") and c != "icews_mean_intensity"]
    panel = panel.merge(icews, on=["gwcode", "month"], how="left")
    first, last = icews["month"].min(), icews["month"].max()
    covered = (panel["month"] >= first) & (panel["month"] <= last)
    panel.loc[covered, counts] = panel.loc[covered, counts].fillna(0)
    panel.loc[covered, "icews_mean_intensity"] = panel.loc[covered, "icews_mean_intensity"].fillna(0)
    # After ICEWS ends, carry each country's last month forward.
    after = panel["month"] > last
    cols = counts + ["icews_mean_intensity"]
    filled = panel[cols].where(~after).groupby(panel["gwcode"]).ffill()
    panel[cols] = panel[cols].where(~after, filled)

    total = panel["icews_total"]
    panel["icews_material_conf_share"] = (panel["icews_material_conf"] / total).where(total > 0, 0)
    panel["icews_verbal_conf_share"] = (panel["icews_verbal_conf"] / total).where(total > 0, 0)
    # ICEWS volume swings over time (about 10x growth to 2015, then a drop
    # after a coding change), so counts are scaled by that month's mean
    # across countries: 1 = a typical SSA country that month.
    for col in counts:
        rel = panel[col] / panel.groupby("month")[col].transform("mean").replace(0, np.nan)
        panel[f"{col}_rel"] = rel.fillna(0)
        panel[f"{col}_rel_log"] = np.log1p(panel[f"{col}_rel"])
        panel[f"{col}_rel_sum3_log"] = np.log1p(rolling_sum(panel, f"{col}_rel", 3))
    return panel.drop(columns=counts + [f"{c}_rel" for c in counts])


def reign_features(panel):
    reign = load_source("reign")
    if reign is None:
        return panel
    return panel.merge(reign, on=["gwcode", "month"], how="left")


def coup_features(panel):
    coups = load_source("coups")
    if coups is None:
        return panel
    return panel.merge(coups, on=["gwcode", "month"], how="left")


def spillover_features(panel):
    spill = load_source("spillover")
    if spill is None:
        return panel
    panel = panel.merge(spill, on=["gwcode", "month"], how="left")
    cols = [c for c in spill if c.startswith("nb_")]
    panel[cols] = panel[cols].fillna(0)  # no land neighbours
    return panel


def add_features(panel):
    panel = panel.sort_values(["gwcode", "month"]).reset_index(drop=True)
    panel = ged_features(panel)
    for add in (acled_features, icews_features, reign_features, coup_features,
                spillover_features):
        panel = add(panel).sort_values(["gwcode", "month"]).reset_index(drop=True)
    return panel


def feature_columns(panel, groups=tuple(FEATURE_GROUPS)):
    prefixes = tuple(p for g in groups for p in FEATURE_GROUPS[g])
    return [c for c in panel.columns if c.startswith(prefixes) and c not in DEATH_COLS]
