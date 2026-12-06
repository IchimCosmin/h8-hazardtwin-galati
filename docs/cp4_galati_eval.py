"""CP4, Galați: alert rules on the unseen event, against the EMSR758 tile labels.

    python docs/cp4_galati_eval.py <galati_scores_cp4.csv> docs/galati/emsr758_tiles.csv docs/galati/galati_rules_cp4.csv

Periods (only tiles with >= 3 earlier images on the same relative orbit are scored):
  calibration  2023-10 .. 2024-08   quiet passes, used to fix data-driven thresholds
  event        2024-09-14 DES 109   the pass during the flood (04:22 UTC); EMSR758 FEP uses the same pass
  test         2024-10 .. 2025-03   quiet passes after the event: false alarms per 30 days (whole county)

Event labels (AOI03 Pechea, tiles with >= 50 % of their area in the AOI): flooded if the EMSR758
polygons cover >= 0.1 km² of the tile. FEP comes from the same Sentinel-1 image (not independent of
a dark-pixel rule); DEL comes from PAZ 35 h later (independent sensor, water already receding).

Rules
  R1  M2 trained on SEN12FLOOD, P >= 0.5                                     (CP3)
  R2  M2 with the class-weight prior removed (pi = SEN12FLOOD base rate), P' >= 0.5
  R3  M2 with the threshold set on Galați's calibration period (99.5th percentile)
  R4  "doar istoric S1" model (A4), P >= 0.5
  R5  relative anomaly: robust z of the newly-dark share (VV < -18 dB, not dark in the
      past median) against the other tiles of the same pass; threshold = 99.5th percentile
      of the calibration period. (Chosen after looking at the event: exploratory.)
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SC, LAB, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
PI = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3503     # SEN12FLOOD base rate (3891 S1 images with files)
EVENT = "2024-09-14_DES_109"
Q = 0.995

sc = pd.read_csv(SC, parse_dates=["date"])
if "A0" not in sc and "p_flood" in sc:          # CP3 file: galati_tile_scores.csv
    sc = sc.rename(columns={"p_flood": "A0"})
s = sc[sc.n_prev >= 3].copy()
g = s.groupby("pass_id").new_dark_vv18
med = g.transform("median")
mad = g.transform(lambda v: (v - v.median()).abs().median())
s["z_new_dark"] = (s.new_dark_vv18 - med) / (mad + 1e-3)
cal = s.date < "2024-09-01"
test = s.date > "2024-09-30"
CAL_DAYS = (pd.Timestamp("2024-09-01") - s.loc[cal, "date"].min()).days        # first scored pass .. 31.08.2024
TEST_DAYS = (s.loc[test, "date"].max() - pd.Timestamp("2024-10-01")).days + 1   # 01.10.2024 .. last pass
lab = pd.read_csv(LAB)
lab = lab[lab.aoi_frac >= 0.5].set_index("tile")
fep = set(lab.index[lab.fep_km2 >= 0.1])
dl = set(lab.index[lab.del_km2 >= 0.1])
ev = s[s.pass_id == EVENT].set_index("tile")
ev_aoi = ev.loc[ev.index.intersection(lab.index)]

rules = [("R1", "M2 (SEN12FLOOD), P ≥ 0,5", "A0", 0.5),
         ("R2", "M2, prior corectat, P' ≥ 0,5", "A0", 1 - PI),
         ("R3", "M2, prag calibrat pe Galați (q99,5)", "A0", s.loc[cal, "A0"].quantile(Q)),
         ("R4", "model doar pe istoric S1, P ≥ 0,5", "A4", 0.5),
         ("R5", "anomalie relativă (z apă nouă) ≥ q99,5", "z_new_dark", s.loc[cal, "z_new_dark"].quantile(Q))]
rows = []
for rid, name, col, thr in rules:
    if col not in s:
        continue
    flag = s[col] >= thr
    per_month = lambda m: flag[m].groupby(s.loc[m, "date"].dt.to_period("M")).sum()
    per_30d = lambda m, days: flag[m].sum() / days * 30
    passes = lambda m: flag[m].groupby(s.loc[m, "pass_id"]).any()
    hit = set(ev.index[ev[col] >= thr])
    rows.append({"rule": rid, "name": name, "score": col, "threshold": thr,
                 "fa_30d_cal": per_30d(cal, CAL_DAYS), "fa_30d_test": per_30d(test, TEST_DAYS),
                 "fa_month_test_max": per_month(test).max(), "alarms_test": int(flag[test].sum()), "test_passes_with_alarm": passes(test).mean(),
                 "event_auc_fep": roc_auc_score(ev_aoi.index.isin(fep), ev_aoi[col]),
                 "event_auc_del": roc_auc_score(ev_aoi.index.isin(dl), ev_aoi[col]),
                 "event_hits_fep": len(hit & fep), "n_fep": len(fep), "event_hits_del": len(hit & dl), "n_del": len(dl),
                 "event_false_in_aoi": len((hit & set(lab.index)) - fep - dl), "event_alarms_outside_aoi": len(hit - set(lab.index)),
                 "event_alarms": len(hit), "n_tiles": int(s.tile.nunique()), "n_aoi_tiles": len(lab)})
res = pd.DataFrame(rows)
res.round(4).to_csv(OUT, index=False)
pd.set_option("display.width", 250)
print(res.drop(columns=["score"]).round(3).to_string(index=False))
