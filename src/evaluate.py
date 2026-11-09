"""Rolling out-of-sample evaluation under different cost ratios.

For each test year Y and horizon h:
  1. Training rows: forecast origins whose whole target window ends before
     Y (t + h <= December of Y-1), so no label peeks into the test year.
  2. Threshold: fit on training years up to Y-3, then for each cost ratio
     pick the threshold minimising ratio*FN + FP on years Y-2..Y-1.
  3. Refit on all training rows and score year Y with those thresholds.

Test predictions are pooled across years before computing metrics, because
a single year has only a handful of onsets.

Test and threshold-validation rows are always Sub-Saharan Africa only.
--train-region africa (default) also trains on North Africa for more onsets;
--train-region ssa trains on SSA only.

Usage:  python -m src.evaluate [--models logit gbt] [--horizons 1 3 6]
                                [--groups ged acled icews reign] [--tag name]
                                [--train-region africa|ssa]

Outputs go to results/metrics_<tag>.csv and predictions_<tag>.parquet.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from src.config import (COST_RATIOS, HORIZONS, PROCESSED_DIR, RESULTS_DIR,
                        TARGETS_FILE,
                        SSA_COUNTRIES, STUDY_START, TEST_YEARS)
from src.features import FEATURE_GROUPS, add_features, feature_columns
from src.models import MODELS
from src.target import forecast_rows

VALIDATION_YEARS = 2


def best_threshold(y, p, ratio):
    """Threshold on p minimising ratio*FN + FP (predict onset if p >= t)."""
    order = np.argsort(-p)
    y_sorted, p_sorted = y[order], p[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    fn = y_sorted.sum() - tp
    cost = ratio * fn + fp
    # Option of flagging nothing: cost = ratio * all positives.
    i = int(np.argmin(cost))
    if ratio * y_sorted.sum() <= cost[i]:
        return np.inf
    return p_sorted[i]


def fit_predict(name, train, test, features, target):
    model = MODELS[name]()
    model.fit(train[features], train[target].astype(int))
    return model.predict_proba(test[features])[:, 1]


def run(models, horizons, groups, train_region="africa"):
    panel = pd.read_parquet(PROCESSED_DIR / TARGETS_FILE)
    panel["month"] = pd.PeriodIndex(panel["month"], freq="M")
    panel = add_features(panel)
    features = feature_columns(panel, groups)
    print(f"{len(features)} features from {', '.join(groups)}")
    rows = forecast_rows(panel[panel["month"] >= pd.Period(STUDY_START, "M")])
    in_ssa = rows["gwcode"].isin(SSA_COUNTRIES)
    if train_region == "ssa":
        rows, in_ssa = rows[in_ssa], in_ssa[in_ssa]

    preds = []
    for h in horizons:
        target = f"onset_within_{h}"
        labelled = rows[rows[target].notna()]
        end_of_window = labelled["month"] + h
        for Y in TEST_YEARS:
            ssa = in_ssa.loc[labelled.index]
            train = labelled[end_of_window.dt.year < Y]
            fit_part = labelled[end_of_window.dt.year < Y - VALIDATION_YEARS]
            val_part = train[(train["month"].dt.year >= Y - VALIDATION_YEARS)
                             & ssa.loc[train.index]]
            test = labelled[(labelled["month"].dt.year == Y) & ssa]
            if test.empty:
                continue
            for name in models:
                p_val = fit_predict(name, fit_part, val_part, features, target)
                thresholds = {r: best_threshold(val_part[target].to_numpy(), p_val, r)
                              for r in COST_RATIOS}
                p_test = fit_predict(name, train, test, features, target)
                out = test[["gwcode", "country", "month", target]].rename(
                    columns={target: "y"}).assign(model=name, horizon=h,
                                                   test_year=Y, p=p_test)
                for r, t in thresholds.items():
                    out[f"flag_{r}"] = (p_test >= t).astype(int)
                preds.append(out)
            print(f"h={h} Y={Y}: train {len(train):,} rows "
                  f"({int(train[target].sum())} pos), test {int(test[target].sum())} pos")
    return pd.concat(preds, ignore_index=True)


def summarise(preds):
    records = []
    for (name, h), d in preds.groupby(["model", "horizon"]):
        y, p = d["y"].to_numpy(), d["p"].to_numpy()
        base = {"model": name, "horizon": h, "n": len(d), "positives": int(y.sum()),
                "pr_auc": average_precision_score(y, p),
                "brier": brier_score_loss(y, p) if name != "baseline" else np.nan}
        for r in COST_RATIOS:
            f = d[f"flag_{r}"].to_numpy()
            tp, fp = int((f & (y == 1)).sum()), int((f & (y == 0)).sum())
            fn = int(y.sum()) - tp
            records.append({**base, "cost_ratio": r, "tp": tp, "fp": fp, "fn": fn,
                            "precision": tp / (tp + fp) if tp + fp else np.nan,
                            "recall": tp / (tp + fn) if tp + fn else np.nan,
                            "cost": r * fn + fp})
    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS))
    parser.add_argument("--groups", nargs="+", default=list(FEATURE_GROUPS),
                        choices=list(FEATURE_GROUPS))
    parser.add_argument("--tag", default=None, help="suffix for output files")
    parser.add_argument("--train-region", choices=["africa", "ssa"], default="africa")
    args = parser.parse_args()

    preds = run(args.models, args.horizons, args.groups, args.train_region)
    tag = args.tag or "_".join(args.groups)
    metrics = summarise(preds)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    preds.assign(month=preds["month"].astype(str)).to_parquet(
        RESULTS_DIR / f"predictions_{tag}.parquet", index=False)
    metrics.to_csv(RESULTS_DIR / f"metrics_{tag}.csv", index=False)

    pd.set_option("display.width", 120)
    print("\nPR-AUC (pooled over test years):")
    print(metrics.drop_duplicates(["model", "horizon"])
          .pivot(index="horizon", columns="model", values="pr_auc").round(3))
    print("\nRecall / precision at 10:1 cost ratio:")
    print(metrics[metrics["cost_ratio"] == 10]
          .pivot(index="horizon", columns="model", values=["recall", "precision"]).round(2))
    print(f"\nSaved {RESULTS_DIR / f'metrics_{tag}.csv'} and predictions_{tag}.parquet")
