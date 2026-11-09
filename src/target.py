"""Code conflict onsets and the forecast targets for each horizon.

Onsets are coded separately for each GED violence type in ONSET_VIOLENCE
(intrastate, interstate, non-state, one-sided), then combined:

    active_c(t)   deaths of type c in month t >= ONSET_DEATHS
    at_risk_c(t)  no month in t-PEACE_MONTHS+1 .. t was active_c
    onset_c(t)    active_c(t) and at_risk_c(t-1): type c reaches the threshold
                  after PEACE_MONTHS months below it
    onset(t)      onset_c(t) for any type c; onset_type lists which

So an intrastate war that starts during ongoing violence against civilians
(e.g. Tigray 2020) is still an onset. Types are not summed: 15 battle deaths
plus 15 civilian deaths is not an onset.

Forecast rows are country-months where at least one type is at risk
(at_risk(t)); a country already active in every type is excluded. For each
horizon h:
    onset_within_{h}(t)  an onset of any type in months t+1 .. t+h
    onset_at_{h}(t)      an onset of any type exactly in month t+h
Targets are NaN when t+h runs past the end of the data.
"""
import numpy as np
import pandas as pd

from src.config import (HORIZONS, ONSET_DEATHS, ONSET_VIOLENCE, PEACE_MONTHS, PEACE_SUFFIX,
                        PROCESSED_DIR, TARGETS_FILE)

TYPE_LABELS = {"sb_deaths": "intrastate", "is_deaths": "interstate",
               "ns_deaths": "non-state", "os_deaths": "one-sided"}


def add_onsets(panel, types=ONSET_VIOLENCE):
    panel = panel.sort_values(["gwcode", "month"]).copy()
    onset_cols, risk_cols = [], []
    for col in types:
        kind = TYPE_LABELS[col].replace("-", "")
        active = panel[col] >= ONSET_DEATHS
        # min_periods means a full window of history is needed (e.g. South
        # Sudan is not at risk until 12 months after independence).
        active_last = active.astype(float).groupby(panel["gwcode"]).transform(
            lambda s: s.rolling(PEACE_MONTHS, min_periods=PEACE_MONTHS).sum())
        panel[f"active_{kind}"] = active
        panel[f"at_risk_{kind}"] = active_last == 0
        panel[f"onset_{kind}"] = active & panel.groupby("gwcode", sort=False)[
            f"at_risk_{kind}"].shift(1, fill_value=False)
        onset_cols.append(f"onset_{kind}")
        risk_cols.append(f"at_risk_{kind}")

    panel["active"] = panel[[f"active_{c[6:]}" for c in onset_cols]].any(axis=1)
    panel["at_risk"] = panel[risk_cols].any(axis=1)
    panel["onset"] = panel[onset_cols].any(axis=1)
    labels = pd.DataFrame({c: np.where(panel[c], c[6:], "") for c in onset_cols})
    panel["onset_type"] = labels.apply(lambda r: "+".join(x for x in r if x), axis=1)
    return panel


def add_targets(panel, horizons=HORIZONS):
    panel = panel.copy()
    g = panel.groupby("gwcode", sort=False)
    future_onset = {k: g["onset"].shift(-k) for k in range(1, max(horizons) + 1)}
    for h in horizons:
        window = pd.concat([future_onset[k] for k in range(1, h + 1)], axis=1)
        known = window.notna().all(axis=1)
        within = window.fillna(False).astype(bool).any(axis=1).astype(float)
        panel[f"onset_within_{h}"] = within.where(known, np.nan)
        at = future_onset[h]
        panel[f"onset_at_{h}"] = at.astype(float).where(at.notna(), np.nan)
    return panel


def forecast_rows(panel):
    """Rows usable for forecasting: at least one violence type is at risk."""
    return panel[panel["at_risk"]].reset_index(drop=True)


if __name__ == "__main__":
    from src.config import STUDY_END, STUDY_START

    panel = pd.read_parquet(PROCESSED_DIR / "panel_ged.parquet")
    panel["month"] = pd.PeriodIndex(panel["month"], freq="M")
    panel = add_targets(add_onsets(panel))
    study = panel[(panel["month"] >= pd.Period(STUDY_START, "M"))
                  & (panel["month"] <= pd.Period(STUDY_END, "M"))]

    onsets = study[study["onset"]]
    print(f"Onsets {STUDY_START}..{STUDY_END}: {len(onsets)} country-months "
          f"in {onsets['gwcode'].nunique()} countries")
    print("By type:", onsets["onset_type"].value_counts().to_dict())
    print(onsets.groupby(onsets["month"].dt.year).size().to_string())

    rows = forecast_rows(study)
    print(f"\nAt-risk forecast rows: {len(rows):,}")
    for h in HORIZONS:
        print(f"  h={h}: {int(rows[f'onset_within_{h}'].sum())} positive rows (within)")

    out = PROCESSED_DIR / TARGETS_FILE
    panel.assign(month=panel["month"].astype(str)).to_parquet(out, index=False)
    onsets[["gwcode", "country", "month", "onset_type", *ONSET_VIOLENCE]].to_csv(
        PROCESSED_DIR / f"onsets{PEACE_SUFFIX}.csv", index=False)
    print(f"\nSaved {out} and onsets{PEACE_SUFFIX}.csv")
