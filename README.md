# Forecasting intrastate conflict onset in Sub-Saharan Africa

Compares logistic regression, gradient-boosted trees, and a neural network
(plus a past-violence baseline) at forecasting onsets of political violence
(all UCDP types) 1-6 months ahead, 1995-2023, under missed-onset : false-alarm cost ratios from 1:1 to 20:1.

## Pipeline

Run from the project root (in PyCharm: open each file in `src/` and run it,
or use the terminal):

```bash
python -m src.download      # UCDP GED (auto) + instructions for ACLED/ICEWS/REIGN
python -m src.build_panel   # GED events -> country-month fatalities
python -m src.target        # onsets, at-risk rows, targets for h = 1..6
python -m src.acled         # data/raw/acled/*.xlsx -> acled_cm.parquet
python -m src.icews         # data/raw/icews/dataverse_files.zip -> icews_cm.parquet (~5 min)
python -m src.reign         # data/raw/reign2026/*.xlsx -> reign_cm.parquet
python -m src.coups         # data/raw/coups/pt_*.csv -> coups_cm.parquet
python -m src.spillover     # GED + COW contiguity -> spillover_cm.parquet
python -m src.evaluate --groups ged      # GED-only models -> results/metrics_ged.csv
python -m src.evaluate --tag all         # all sources     -> results/metrics_all.csv
python -m src.bootstrap --tag all                 # 95% CIs -> results/bootstrap_all.csv
python -m src.bootstrap --tag all --subset quiet  # same, quiet countries only
python -m src.export_map    # forecasts -> docs/risk.json for the risk map
pytest                      # checks onsets, CAMEO parsing, spillover, bootstrap
```

| File | Purpose |
|---|---|
| `src/config.py` | Paths, study period, thresholds, horizons, cost ratios, country list |
| `src/build_panel.py` | Country-month panel of intrastate, non-state and one-sided deaths |
| `src/target.py` | Per-type onset coding (>=25 deaths after 12 months below 25) and targets |
| `src/acled.py` | ACLED weekly aggregates -> monthly counts by event type (from 1997) |
| `src/icews.py` | ICEWS events -> monthly counts by CAMEO quad class (to April 2023) |
| `src/reign.py` | REIGN regime type, leader tenure/age, elections (April 2026 update) |
| `src/coups.py` | Powell & Thyne coups: time since last attempt/success, own and regional counts |
| `src/spillover.py` | Neighbour violence: deaths and active neighbours (COW land borders) |
| `src/bootstrap.py` | Country-cluster bootstrap CIs for PR-AUC, recall/precision and model differences |
| `src/features.py` | Merges all sources into predictors known at the forecast origin |
| `src/models.py` | Baseline, logit, gradient-boosted trees, MLP |
| `src/evaluate.py` | Rolling train/test by year, cost-ratio thresholds, pooled metrics |
| `src/export_map.py` | Exports forecasts and onsets for the interactive map in `docs/` |

## Risk map

`docs/` holds an interactive map of each model's out-of-sample risk rank for every
Sub-Saharan country, month by month from 2015 to 2023, with actual onsets marked.
GitHub Pages serves it from the `docs/` folder on `main`. To preview it locally:

```bash
python -m http.server --directory docs 8000   # then open http://localhost:8000
```

## Data coverage caveats

- **ACLED** starts in 1997: earlier months are missing (imputed + flagged for
  logit/MLP; trees handle missing values). Weeks are assigned to the month
  they end in, so no days from month t+1 leak into month t.
- **ICEWS** ends in April 2023; May-Dec 2023 carry each country's last month
  forward. Event volume changes a lot over time (coding changes around
  2016), so counts are scaled by the cross-country mean for each month.
- **REIGN** uses the April 2026 regime/leader/election lists from
  jonathanmpowell.com/coups, so the 2021-2023 coups and leader changes are
  covered. Election coding for 2022-2023 is thinner than earlier years.
  The 2026 list treats Chad after April 2021 as a continuation of Deby's
  personalist regime rather than a new military one.
- `election_next_6m` uses scheduled election dates, assuming regular
  elections are announced at least six months ahead.
