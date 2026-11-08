import numpy as np
import pandas as pd

from src.target import add_onsets, add_targets, forecast_rows


def make_panel(deaths, start="2000-01", gwcode=500, kind="sb_deaths"):
    months = pd.period_range(start, periods=len(deaths), freq="M")
    panel = pd.DataFrame({"gwcode": gwcode, "month": months})
    for col in ["sb_deaths", "is_deaths", "ns_deaths", "os_deaths"]:
        panel[col] = deaths if col == kind else 0
    return panel


def test_onset_needs_twelve_peaceful_months():
    deaths = [0] * 12 + [30] + [0] * 5 + [40] + [0] * 12 + [25]
    p = add_onsets(make_panel(deaths))
    # Month 12 is an onset; month 18 is a recurrence inside 12 months, not an onset.
    assert list(np.flatnonzero(p["onset"])) == [12, 31]


def test_every_violence_type_counts_toward_onsets():
    for kind in ["is_deaths", "ns_deaths", "os_deaths"]:
        p = add_onsets(make_panel([0] * 12 + [30], kind=kind))
        assert p["onset"].iloc[-1], kind


def test_violence_types_are_not_summed():
    p = make_panel([0] * 12 + [15])
    p.loc[12, "os_deaths"] = 15  # 15 battle + 15 civilian deaths
    assert not add_onsets(p)["onset"].iloc[-1]


def test_new_type_during_ongoing_violence_is_an_onset():
    # Civilian killings every month, then an intrastate war starts (Tigray-like).
    p = make_panel([40] * 13, kind="os_deaths")
    p.loc[12, "sb_deaths"] = 500
    p = add_onsets(p)
    assert p["onset"].iloc[-1] and p["onset_type"].iloc[-1] == "intrastate"
    # The ongoing one-sided violence itself is never a fresh onset.
    assert not p["onset_onesided"].iloc[12]


def test_no_onset_without_full_history():
    p = add_onsets(make_panel([0] * 5 + [100]))
    assert not p["onset"].any()


def test_targets_look_forward_only():
    deaths = [0] * 14 + [50] + [0] * 3
    p = add_targets(add_onsets(make_panel(deaths)), horizons=[1, 3])
    # Forecast from month 11 (at risk, onset 3 months later).
    assert p.loc[11, "onset_within_3"] == 1 and p.loc[11, "onset_within_1"] == 0
    assert p.loc[11, "onset_at_3"] == 1
    assert p.loc[13, "onset_within_1"] == 1
    # Last month has no future, so target is unknown.
    assert np.isnan(p.loc[len(deaths) - 1, "onset_within_1"])


def test_forecast_rows_need_at_least_one_type_at_risk():
    p = make_panel([50] * 14)
    for col in ["is_deaths", "ns_deaths", "os_deaths"]:
        p[col] = 50  # every type active every month
    assert forecast_rows(add_onsets(p)).empty
    # With only intrastate violence, the other types are still at risk.
    assert len(forecast_rows(add_onsets(make_panel([50] * 14)))) == 3


def test_countries_do_not_leak_into_each_other():
    a = make_panel([0] * 13, gwcode=500)
    b = make_panel([0] * 12 + [99], gwcode=501)
    p = add_targets(add_onsets(pd.concat([a, b], ignore_index=True)), horizons=[1])
    assert p[p["gwcode"] == 500]["onset_within_1"].fillna(0).sum() == 0


def test_cameo_root_handles_dropped_leading_zeros():
    from src.icews import cameo_root
    codes = pd.Series(["010", "10", "190", "1043", "0841", "841", "0333", "333", "120", "20"])
    assert cameo_root(codes).tolist() == [1, 1, 19, 10, 8, 8, 3, 3, 12, 2]


def test_neighbour_features_respect_border_dates():
    from src.spillover import neighbour_features
    months = pd.period_range("2010-01", "2012-12", freq="M")
    borders = pd.DataFrame({"gwcode": [625, 625], "neighbour": [626, 530],
                            "begin": [pd.Period("2011-07", "M"), months[0]],
                            "end": [months[-1], months[-1]]})
    deaths = pd.DataFrame({"gwcode": [626, 626, 530], "deaths": [100, 100, 10],
                           "month": [pd.Period("2011-01", "M"), pd.Period("2012-01", "M"),
                                     pd.Period("2012-01", "M")]})
    out = neighbour_features(deaths, borders, months).set_index("month")
    # Before July 2011 South Sudan is not a neighbour, so its deaths don't count.
    assert out.loc[pd.Period("2011-01", "M"), "nb_active"] == 0
    assert out.loc[pd.Period("2012-01", "M"), "nb_active"] == 1
    assert out.loc[pd.Period("2012-01", "M"), "nb_count"] == 2
    assert np.isclose(out.loc[pd.Period("2012-01", "M"), "nb_deaths_log"], np.log1p(110))


def test_bootstrap_resamples_whole_countries():
    from src.bootstrap import bootstrap_horizon, wide_predictions
    from src.config import COST_RATIOS
    rng = np.random.default_rng(0)
    rows = []
    for gw in range(10):
        for m in range(12):
            y = int(m == 6)
            rows += [{"gwcode": gw, "month": m, "horizon": 1, "y": y, "model": "good",
                      "p": 0.9 if y else 0.1},
                     {"gwcode": gw, "month": m, "horizon": 1, "y": y, "model": "noise",
                      "p": rng.random()}]
    preds = pd.DataFrame(rows)
    for r in COST_RATIOS:
        preds[f"flag_{r}"] = (preds["p"] > 0.5).astype(int)
    wide, flags = wide_predictions(preds)
    point, draws = bootstrap_horizon(wide, flags, ["good", "noise"], 200, rng)
    assert point[("pr_auc", "good")] == 1.0
    assert (draws[("pr_auc_diff", "good-noise")] > 0).all()
    assert point[("recall_10", "good")] == 1.0
