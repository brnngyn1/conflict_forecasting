"""Country-cluster bootstrap confidence intervals for the evaluation results.

Re-scores the saved test predictions (results/predictions_<tag>.parquet);
nothing is retrained. Each replicate draws the countries with replacement
and keeps all of a drawn country's test months, because months within a
country are strongly dependent (one onset makes up to h positive rows).

For each horizon it reports, with 95% percentile intervals:
  - PR-AUC of each model
  - recall and precision at each cost ratio
  - the PR-AUC difference between each pair of models, scored on the same
    replicate, and the share of replicates in which the first model wins

Usage:  python -m src.bootstrap --tag pertype_spill [--reps 1000] [--subset quiet]
  --subset quiet  only forecast rows where the country was at risk in every
                  violence type (no type active in the last 12 months)
"""
import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.config import COST_RATIOS, PROCESSED_DIR, RESULTS_DIR, TARGETS_FILE

SEED = 42


def wide_predictions(preds):
    """One row per forecast (country, month, horizon), one p column per model."""
    key = ["gwcode", "month", "horizon"]
    wide = preds.pivot_table(index=key, columns="model", values="p").reset_index()
    flags = {r: preds.pivot_table(index=key, columns="model", values=f"flag_{r}")
             .reset_index(drop=True) for r in COST_RATIOS}
    y = preds.drop_duplicates(key).set_index(key)["y"]
    wide["y"] = y.loc[list(zip(wide["gwcode"], wide["month"], wide["horizon"]))].to_numpy()
    return wide, flags


def recall_precision(y, flag):
    tp = (flag * y).sum()
    flagged, positives = flag.sum(), y.sum()
    return (tp / positives if positives else np.nan,
            tp / flagged if flagged else np.nan)


def bootstrap_horizon(wide, flags, models, reps, rng):
    """Replicate statistics for one horizon: list of dicts, one per replicate."""
    y_all = wide["y"].to_numpy()
    p_all = {m: wide[m].to_numpy() for m in models}
    f_all = {(m, r): flags[r][m].to_numpy() for m in models for r in COST_RATIOS}
    rows_by_country = [np.flatnonzero(wide["gwcode"].to_numpy() == gw)
                       for gw in wide["gwcode"].unique()]

    def stats(idx):
        y = y_all[idx]
        out = {}
        if y.sum() == 0:
            return None
        for m in models:
            out[("pr_auc", m)] = average_precision_score(y, p_all[m][idx])
            for r in COST_RATIOS:
                rec, prec = recall_precision(y, f_all[(m, r)][idx])
                out[(f"recall_{r}", m)] = rec
                out[(f"precision_{r}", m)] = prec
        for a, b in combinations(models, 2):
            out[("pr_auc_diff", f"{a}-{b}")] = out[("pr_auc", a)] - out[("pr_auc", b)]
        return out

    point = stats(np.arange(len(wide)))
    draws = []
    for _ in range(reps):
        picked = rng.integers(len(rows_by_country), size=len(rows_by_country))
        s = stats(np.concatenate([rows_by_country[i] for i in picked]))
        if s is not None:  # skip the rare replicate with no onsets at all
            draws.append(s)
    return point, pd.DataFrame(draws)


def summarise(point, draws, horizon):
    records = []
    for (stat, model), value in point.items():
        d = draws[(stat, model)].dropna()
        rec = {"horizon": horizon, "stat": stat, "model": model, "estimate": value,
               "ci_low": d.quantile(0.025), "ci_high": d.quantile(0.975)}
        if stat == "pr_auc_diff":
            rec["share_positive"] = (d > 0).mean()
        records.append(rec)
    return records


def run(tag, reps, subset=None):
    preds = pd.read_parquet(RESULTS_DIR / f"predictions_{tag}.parquet")
    if subset == "quiet":
        t = pd.read_parquet(PROCESSED_DIR / TARGETS_FILE)
        risk = [c for c in t if c.startswith("at_risk_")]
        quiet = t.loc[t[risk].all(axis=1), ["gwcode", "month"]]
        preds = preds.merge(quiet, on=["gwcode", "month"])
    models = sorted(preds["model"].unique())
    rng = np.random.default_rng(SEED)
    records = []
    for h, d in preds.groupby("horizon"):
        wide, flags = wide_predictions(d)
        point, draws = bootstrap_horizon(wide, flags, models, reps, rng)
        records += summarise(point, draws, h)
        print(f"h={h}: {len(draws)} replicates, {int(wide['y'].sum())} positive rows")
    return pd.DataFrame(records)


def fmt(df):
    return df.apply(lambda r: f"{r.estimate:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]", axis=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True, help="which predictions_<tag>.parquet")
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--subset", choices=["quiet"], default=None)
    args = parser.parse_args()

    out = run(args.tag, args.reps, args.subset)
    name = f"bootstrap_{args.tag}" + (f"_{args.subset}" if args.subset else "")
    out.to_csv(RESULTS_DIR / f"{name}.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    auc = out[out["stat"] == "pr_auc"].assign(v=lambda d: fmt(d))
    print("\nPR-AUC with 95% CI:")
    print(auc.pivot(index="horizon", columns="model", values="v"))
    diff = out[out["stat"] == "pr_auc_diff"].assign(
        v=lambda d: fmt(d) + d["share_positive"].map(lambda s: f"  ({s:.0%} >0)"))
    print("\nPR-AUC difference (first minus second model), 95% CI, share of replicates > 0:")
    print(diff.pivot(index="horizon", columns="model", values="v").to_string())
    print(f"\nSaved {RESULTS_DIR / f'{name}.csv'}")
