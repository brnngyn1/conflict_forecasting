"""Export the data behind the interactive risk map in docs/ (served by GitHub Pages).

Writes docs/risk.json: every out-of-sample forecast for SSA, 2015-2023, by model
and horizon, as a risk rank (share of all test country-months scored lower),
the raw score, alarm flags per cost ratio, the targets, and actual onsets.

Usage:  python -m src.export_map [--tag train_africa]
        python -m src.export_map --borders countries-50m.json   # also rebuild docs/africa.json

Borders come from Natural Earth 1:50m via the world-atlas npm package
(https://cdn.jsdelivr.net/npm/world-atlas@2.0.2/countries-50m.json).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, RESULTS_DIR, ROOT

parser = argparse.ArgumentParser()
parser.add_argument("--tag", default="train_africa", help="which predictions_<tag>.parquet")
parser.add_argument("--borders", type=Path, default=None, help="world-atlas TopoJSON to rebuild africa.json")
args = parser.parse_args()
out = ROOT / "docs"

GW_ISO = {402:132,403:678,404:624,411:226,420:270,432:466,433:686,434:204,435:478,436:562,437:384,
 438:324,439:854,450:430,451:694,452:288,461:768,471:120,475:566,481:266,482:140,483:148,484:178,
 490:180,500:800,501:404,510:834,516:108,517:646,520:706,522:262,530:231,531:232,540:24,541:508,
 551:894,552:716,553:454,560:710,565:516,570:426,571:72,572:748,580:450,581:174,590:480,591:690,
 625:729,626:728}
CONTEXT = {504:"Morocco",12:"Algeria",788:"Tunisia",434:"Libya",818:"Egypt",732:"W. Sahara"}

if args.borders:
    # --- borders: decode TopoJSON arcs, keep Africa -----------------------------
    topo = json.loads(args.borders.read_text())
    sx, sy = topo["transform"]["scale"]; tx, ty = topo["transform"]["translate"]
    arcs = []
    for a in topo["arcs"]:
        x = y = 0; pts = []
        for dx, dy in a:
            x += dx; y += dy
            pts.append([round(x * sx + tx, 3), round(y * sy + ty, 3)])
        arcs.append(pts)
    def ring(ids):
        pts = []
        for i in ids:
            seg = arcs[i] if i >= 0 else arcs[~i][::-1]
            pts += seg if not pts else seg[1:]
        return pts
    iso_gw = {v: k for k, v in GW_ISO.items()}
    features = []
    for g in topo["objects"]["countries"]["geometries"]:
        name = g.get("properties", {}).get("name")
        iso = int(g["id"]) if g.get("id", "").isdigit() else None
        if name == "Somaliland": iso = 706          # GW treats Somaliland as part of Somalia
        if iso not in iso_gw and iso not in CONTEXT: continue
        if g["type"] == "Polygon": coords = [[ring(r) for r in g["arcs"]]]
        elif g["type"] == "MultiPolygon": coords = [[ring(r) for r in poly] for poly in g["arcs"]]
        else: continue
        features.append({"type": "Feature", "properties": {"gw": iso_gw.get(iso), "name": name},
                         "geometry": {"type": "MultiPolygon", "coordinates": coords}})
    missing = set(GW_ISO) - {f["properties"]["gw"] for f in features}
    print("borders:", len(features), "features; SSA countries without a shape:", missing)
    (out / "africa.json").write_text(json.dumps({"type": "FeatureCollection", "features": features}, separators=(",", ":")))

# --- model scores --------------------------------------------------------------
p = pd.read_parquet(RESULTS_DIR / f"predictions_{args.tag}.parquet")
months = sorted(p["month"].unique()); countries = sorted(p["gwcode"].unique())
names = p.drop_duplicates("gwcode").set_index("gwcode")["country"]
mi = {m: i for i, m in enumerate(months)}; ci = {c: i for i, c in enumerate(countries)}
p["idx"] = p["gwcode"].map(ci) * len(months) + p["month"].map(mi)
n = len(countries) * len(months)
data, ys = {}, {}
for (model, h), d in p.groupby(["model", "horizon"]):
    d = d.sort_values("idx"); assert len(d) == n and (d["idx"].to_numpy() == np.arange(n)).all()
    pv = d["p"].to_numpy()
    # percentile = share of all SSA test country-months (this model, horizon) scored strictly lower
    rank = (pd.Series(pv).rank(method="min").to_numpy() - 1) / n * 100
    flags = sum(d[f"flag_{r}"].to_numpy() << b for b, r in enumerate([1, 2, 5, 10, 20]))
    data[f"{model}|{h}"] = {"r": np.floor(rank).astype(int).tolist(),
                            "p": np.round(pv * 1000).astype(int).tolist(),
                            "f": flags.astype(int).tolist()}
    ys[str(h)] = d["y"].fillna(0).astype(int).tolist()
on = pd.read_csv(PROCESSED_DIR / "onsets.csv")
on = on[on["gwcode"].isin(countries) & on["month"].isin(months)]
onsets = [{"c": ci[r.gwcode], "m": mi[r.month], "t": r.onset_type} for r in on.itertuples()]
print("onsets in test years:", len(onsets))
risk = {"months": months, "countries": [{"gw": int(c), "name": names[c]} for c in countries],
        "models": ["baseline", "logit", "gbt", "mlp"], "horizons": list(range(1, 7)),
        "ratios": [1, 2, 5, 10, 20], "data": data, "y": ys, "onsets": onsets}
(out / "risk.json").write_text(json.dumps(risk, separators=(",", ":")))
print("Saved", out / "risk.json", (out / "risk.json").stat().st_size // 1024, "KB")
