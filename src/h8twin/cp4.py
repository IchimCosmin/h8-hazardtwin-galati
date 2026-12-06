"""CP4: unseen cases, source ablation and calibration.

* Unseen zone: leave-one-region-out (LORO) over the 21 regions of 2 x 2 deg used by the
  spatial split. Each region is predicted by models trained on the other 20; all
  out-of-fold (OOF) predictions are pooled, and 95 % intervals come from a cluster
  bootstrap over regions (regions resampled with replacement).
* Source ablation: the same gradient-boosting model on subsets of the sources
  (S1 VV, S1 VH, S1 history, Sentinel-2 optical), all under LORO.
* Calibration: Brier score and ECE of the OOF probabilities, raw and with the
  class-weight prior correction p' = p*pi / (p*pi + (1 - p)*(1 - pi)).
* Unseen event, year and country: the source configurations trained on all of SEN12FLOOD
  and scored on the Galați series (see galati.py).

Sentinel-2 features are matched to an S1 image only from the past: the latest S2 image
of the same sequence acquired 0..S2_MAX_AGE days before the S1 date.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

from .learn import (METHODS, TEMPORAL, feature_sets, frac_below, metrics, otsu_from_hist,
                    tune_cutoff)
from .sen12flood import _region_key

S2_MAX_AGE = 10          # days
S2_READ = ["B02", "B03", "B04", "B08", "B11"]


# --------------------------------------------------------------------------- Sentinel-2
def read_s2(paths: dict) -> np.ndarray:
    """(5, H, W) reflectance (0..1) for B02, B03, B04, B08, B11 on the B03 (10 m) grid."""
    import rasterio
    from rasterio.enums import Resampling

    with rasterio.open(paths["B03"]) as src:
        h, w = src.height, src.width
    out = []
    for b in S2_READ:
        with rasterio.open(paths[b]) as src:
            a = src.read(1, out_shape=(h, w), resampling=Resampling.nearest).astype("float32")
        out.append(a)
    x = np.stack(out)
    x[~np.isfinite(x)] = np.nan
    x[x <= 0] = np.nan                                   # 0 = nodata in the L2A tiles
    v = x[np.isfinite(x)]
    if v.size and np.nanmedian(v) > 2:                   # integer reflectance * 10000
        x /= 10000.0
    return x


def s2_image_features(x: np.ndarray) -> dict:
    b2, g, r, nir, swir = x
    ok = np.isfinite(x).all(0)
    f = {"s2_valid_frac": float(ok.mean())}
    if ok.sum() < 100:
        return f | {k: np.nan for k in ["s2_ndwi_q50", "s2_ndwi_q95", "s2_water_ndwi", "s2_mndwi_q50",
                                        "s2_mndwi_q95", "s2_water_mndwi", "s2_cloud", "s2_nir_q50"]}
    g, r, nir, swir, b2 = g[ok], r[ok], nir[ok], swir[ok], b2[ok]
    ndwi = (g - nir) / (g + nir + 1e-6)
    mndwi = (g - swir) / (g + swir + 1e-6)
    cloud = ((b2 + g + r) / 3 > 0.25)
    clear = ~cloud
    f |= {"s2_ndwi_q50": float(np.median(ndwi)), "s2_ndwi_q95": float(np.percentile(ndwi, 95)),
          "s2_water_ndwi": float(((ndwi > 0) & clear).mean()),
          "s2_mndwi_q50": float(np.median(mndwi)), "s2_mndwi_q95": float(np.percentile(mndwi, 95)),
          "s2_water_mndwi": float(((mndwi > 0) & clear).mean()),
          "s2_cloud": float(cloud.mean()), "s2_nir_q50": float(np.median(nir))}
    return f


def _s2_sequence(rows: pd.DataFrame) -> list[dict]:
    out = []
    for _, r in rows.sort_values("date").iterrows():
        try:
            f = s2_image_features(read_s2(json.loads(r["files"])))
        except Exception as e:                        # a broken tile should not stop the run
            f = {"s2_error": f"{type(e).__name__}"}
        out.append(f | {"seq": r["seq"], "s2_date": r["date"]})
    return out


def extract_s2(index: pd.DataFrame, n_jobs: int = -1, verbose: int = 0) -> pd.DataFrame:
    """One row per available S2 image: water/cloud indices."""
    from joblib import Parallel, delayed

    s2 = index[(index.sensor == "S2") & index.available]
    out = Parallel(n_jobs=n_jobs, verbose=verbose)(delayed(_s2_sequence)(g) for _, g in s2.groupby("seq"))
    return pd.DataFrame([f for fs in out for f in fs])


def match_s2(df: pd.DataFrame, s2: pd.DataFrame, max_age: int = S2_MAX_AGE) -> pd.DataFrame:
    """Attach to every S1 image the latest past S2 image of its sequence (0..max_age days),
    plus the change of the clear-sky water fraction vs. the median of earlier S2 images."""
    s2 = s2.copy()
    s2["s2_date"] = pd.to_datetime(s2.s2_date)
    s2 = s2.sort_values(["seq", "s2_date"])
    s2["s2_d_water_mndwi"] = s2.groupby("seq").s2_water_mndwi.transform(
        lambda v: v - v.shift(1).expanding().median())
    cols = [c for c in s2.columns if c.startswith("s2_") and c not in ("s2_date", "s2_error")]
    d = df.copy()
    d["date"] = pd.to_datetime(d.date)
    d["_i"] = np.arange(len(d))
    m = pd.merge_asof(d.sort_values("date"), s2[["seq", "s2_date"] + cols].sort_values("s2_date"),
                      left_on="date", right_on="s2_date", by="seq", direction="backward")
    age = (m.date - m.s2_date).dt.days
    too_old = ~(age <= max_age)
    m.loc[too_old, cols] = np.nan
    m["s2_age_days"] = age.where(~too_old)
    return m.sort_values("_i").drop(columns=["_i", "s2_date"]).reset_index(drop=True)


# --------------------------------------------------------------------------- configurations
def source_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    """Feature lists per source configuration (the ablation)."""
    s2 = [c for c in df.columns if c.startswith("s2_")]
    inst, full = feature_sets(df.drop(columns=s2))
    vv = [c for c in full if "vh" not in c and "ratio" not in c]
    vh = [c for c in full if "vv" not in c and "ratio" not in c]
    hist = [c for c in full if c in TEMPORAL]
    return {"S1 complet (VV+VH+istoric) = M2": full,
            "fără istoric S1 = M1": inst,
            "fără VH (VV + istoric VV)": vv,
            "fără VV (VH + istoric VH)": vh,
            "doar istoric S1": hist,
            "S1 complet + S2 optic": full + s2,
            "doar S2 optic": s2}


def _gbm(seed: int = 0) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=seed)


def region_groups(df: pd.DataFrame) -> pd.Series:
    """Region (2 x 2 deg cell) of each image, the same key as split_sequences."""
    key = df.geography.map(_region_key)
    return key.fillna(df.seq.astype(str))


# --------------------------------------------------------------------------- LORO
def run_loro(df: pd.DataFrame, hists: np.ndarray, seed: int = 0, verbose: bool = True) -> pd.DataFrame:
    """Out-of-fold scores and decisions for the baselines and every source configuration."""
    df = df.reset_index(drop=True)
    grp = region_groups(df)
    y = df.flooding.values.astype(int)
    sets = source_sets(df)
    oof = pd.DataFrame({"seq": df.seq, "img_key": df.img_key, "date": df.date, "region": grp, "y": y,
                        "s2_age_days": df.get("s2_age_days", pd.Series(np.nan, index=df.index))})
    cols = {}
    for k, g in enumerate(sorted(grp.unique())):
        te = (grp == g).values
        tr = ~te
        pi = y[tr].mean()
        cols.setdefault("pi_train", np.full(len(df), np.nan))[te] = pi
        # B0, B1, B2 exactly as in learn.run_split
        cols.setdefault("B0_pred", np.zeros(len(df)))[te] = int(pi > 0.5)
        cols.setdefault("B0_score", np.zeros(len(df)))[te] = 0.5
        thr = otsu_from_hist(hists[tr].sum(0))
        s_tr, s_te = frac_below(hists[tr], thr), frac_below(hists[te], thr)
        c = tune_cutoff(s_tr, y[tr])
        cols.setdefault("B1_pred", np.zeros(len(df)))[te] = (s_te > c)
        cols.setdefault("B1_score", np.zeros(len(df)))[te] = s_te
        s_tr, s_te = df.d_vv_lt3.values[tr], df.d_vv_lt3.values[te]
        c = tune_cutoff(s_tr, y[tr])
        cols.setdefault("B2_pred", np.zeros(len(df)))[te] = (np.nan_to_num(s_te) > c)
        cols.setdefault("B2_score", np.zeros(len(df)))[te] = s_te
        for j, (name, fc) in enumerate(sets.items()):
            fc = [c for c in fc if df.loc[tr, c].notna().any()]      # all-NaN columns break the binning
            if not fc:
                cols.setdefault(f"A{j}_score", np.zeros(len(df)))[te] = 0.5
                continue
            m = _gbm(seed).fit(df.loc[tr, fc], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
            cols.setdefault(f"A{j}_score", np.zeros(len(df)))[te] = m.predict_proba(df.loc[te, fc])[:, 1]
        if verbose:
            print(f"LORO {k + 1}/{grp.nunique()} region {g}: {te.sum()} images, {y[te].mean():.2f} flooded",
                  flush=True)
    for k, v in cols.items():
        oof[k] = v
    for j in range(len(sets)):
        oof[f"A{j}_pred"] = (oof[f"A{j}_score"] > 0.5).astype(int)
    for b in ("B0", "B1", "B2"):
        oof[f"{b}_pred"] = oof[f"{b}_pred"].astype(int)
    return oof


def config_names(df: pd.DataFrame | None = None) -> dict[str, str]:
    names = {"B0": METHODS[0], "B1": METHODS[1], "B2": METHODS[2]}
    keys = list(source_sets(df).keys()) if df is not None else [
        "S1 complet (VV+VH+istoric) = M2", "fără istoric S1 = M1", "fără VH (VV + istoric VV)",
        "fără VV (VH + istoric VH)", "doar istoric S1", "S1 complet + S2 optic", "doar S2 optic"]
    return names | {f"A{j}": n for j, n in enumerate(keys)}


# --------------------------------------------------------------------------- statistics
def _bal(y, p):
    return balanced_accuracy_score(y, p) if 0 < y.mean() < 1 else np.nan


def _auc(y, s):
    return roc_auc_score(y, np.nan_to_num(s, nan=0.0)) if 0 < y.mean() < 1 else np.nan


def cluster_bootstrap(oof: pd.DataFrame, keys: list[str], n_boot: int = 2000, seed: int = 0,
                      mask: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Resample regions with replacement; returns {key_metric: array of n_boot values}."""
    d = oof if mask is None else oof[mask]
    regs = d.region.unique()
    idx = {r: np.flatnonzero(d.region.values == r) for r in regs}
    rng = np.random.default_rng(seed)
    y = d.y.values
    out = {f"{k}_{m}": np.empty(n_boot) for k in keys for m in ("bal_acc", "auc")}
    for b in range(n_boot):
        ii = np.concatenate([idx[r] for r in rng.choice(regs, len(regs), replace=True)])
        for k in keys:
            out[f"{k}_bal_acc"][b] = _bal(y[ii], d[f"{k}_pred"].values[ii])
            out[f"{k}_auc"][b] = _auc(y[ii], d[f"{k}_score"].values[ii])
    return out


def ece(y, p, bins: int = 10) -> float:
    e = np.clip(np.nan_to_num(p), 0, 1)
    k = np.minimum((e * bins).astype(int), bins - 1)
    tot = 0.0
    for b in range(bins):
        m = k == b
        if m.any():
            tot += m.mean() * abs(y[m].mean() - e[m].mean())
    return float(tot)


def prior_correct(p, pi):
    """Undo balanced class weights: a model trained as if pi = 0.5, mapped back to base rate pi."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return p * pi / (p * pi + (1 - p) * (1 - pi))


def summarize(oof: pd.DataFrame, names: dict[str, str], n_boot: int = 2000) -> pd.DataFrame:
    """Pooled OOF metrics with cluster-bootstrap CIs, paired differences, per-region rows,
    calibration of M2, and the S2-subset comparison."""
    keys = list(names)
    rows = []
    bs = cluster_bootstrap(oof, keys, n_boot)
    y = oof.y.values
    for k in keys:
        pred, score = oof[f"{k}_pred"].values, oof[f"{k}_score"].values
        m = metrics(y, pred, score)
        for met in ("bal_acc", "auc"):
            v = bs[f"{k}_{met}"]
            rows.append({"row_type": "loro_pooled", "key": k, "method": names[k], "metric": met,
                         "value": m[met], "ci95_lo": np.nanpercentile(v, 2.5), "ci95_hi": np.nanpercentile(v, 97.5),
                         "n": len(oof), "n_regions": oof.region.nunique()})
        for met in ("f1", "precision", "recall", "acc"):
            rows.append({"row_type": "loro_pooled", "key": k, "method": names[k], "metric": met,
                         "value": m[met], "n": len(oof), "n_regions": oof.region.nunique()})
    pairs = [("A0", "B1"), ("A0", "B2"), ("A0", "A1"), ("A1", "B1")] + [("A0", f"A{j}") for j in range(2, 7)]
    for a, b in pairs:
        if f"{a}_pred" not in oof or f"{b}_pred" not in oof:
            continue
        for met in ("bal_acc", "auc"):
            d = bs[f"{a}_{met}"] - bs[f"{b}_{met}"]
            va = rows[[r["key"] == a and r["metric"] == met for r in rows].index(True)]["value"]
            vb = rows[[r["key"] == b and r["metric"] == met for r in rows].index(True)]["value"]
            rows.append({"row_type": "paired_diff", "key": f"{a}-{b}", "method": f"{names[a]} − {names[b]}",
                         "metric": met, "value": va - vb, "ci95_lo": np.nanpercentile(d, 2.5),
                         "ci95_hi": np.nanpercentile(d, 97.5), "n": len(oof), "n_regions": oof.region.nunique()})
    # images that have a past S2 image within S2_MAX_AGE days: does optics add anything there?
    has = oof.s2_age_days.notna().values
    if has.sum() > 50 and "A5_pred" in oof:
        sub = ["A0", "A5", "A6"]
        bsub = cluster_bootstrap(oof, sub, n_boot, mask=has)
        ys = y[has]
        for k in sub:
            for met, f in (("bal_acc", _bal), ("auc", _auc)):
                col = f"{k}_pred" if met == "bal_acc" else f"{k}_score"
                v = bsub[f"{k}_{met}"]
                rows.append({"row_type": "s2_subset", "key": k, "method": names[k], "metric": met,
                             "value": f(ys, oof[col].values[has]), "ci95_lo": np.nanpercentile(v, 2.5),
                             "ci95_hi": np.nanpercentile(v, 97.5), "n": int(has.sum()),
                             "n_regions": oof[has].region.nunique()})
        for a in ("A5", "A6"):
            for met in ("bal_acc", "auc"):
                d = bsub[f"{a}_{met}"] - bsub[f"A0_{met}"]
                va = [r for r in rows if r["row_type"] == "s2_subset" and r["key"] == a and r["metric"] == met][0]
                vb = [r for r in rows if r["row_type"] == "s2_subset" and r["key"] == "A0" and r["metric"] == met][0]
                rows.append({"row_type": "s2_subset_diff", "key": f"{a}-A0", "method": f"{names[a]} − {names['A0']}",
                             "metric": met, "value": va["value"] - vb["value"], "ci95_lo": np.nanpercentile(d, 2.5),
                             "ci95_hi": np.nanpercentile(d, 97.5), "n": int(has.sum())})
    rows.append({"row_type": "s2_coverage", "key": "s2", "method": "S1 images with a past S2 image",
                 "metric": f"share (<= {S2_MAX_AGE} days)", "value": float(has.mean()), "n": len(oof)})
    # per region
    for r, g in oof.groupby("region"):
        for k in ("B1", "B2", "A0", "A1"):
            rows.append({"row_type": "per_region", "key": k, "method": names[k], "metric": "bal_acc",
                         "value": _bal(g.y.values, g[f"{k}_pred"].values), "n": len(g),
                         "region": r, "pos_rate": g.y.mean()})
    # calibration of M2 (A0)
    p = oof.A0_score.values
    pc = prior_correct(p, oof.pi_train.values)
    for lab, q in (("raw (ponderi echilibrate)", p), ("corectat cu prior-ul de antrenare", pc)):
        rows.append({"row_type": "calibration", "key": "A0", "method": lab, "metric": "brier",
                     "value": float(np.mean((q - y) ** 2)), "n": len(oof)})
        rows.append({"row_type": "calibration", "key": "A0", "method": lab, "metric": "ece10",
                     "value": ece(y, q), "n": len(oof)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- Galați
GALATI_KEEP = ["tile", "pass_id", "date", "orbit", "rel_orbit", "n_prev", "valid_frac", "vv_q50", "vh_q50",
               "vv_lt18", "d_vv_q50", "d_vh_q50", "d_vv_lt3", "d_vh_lt3", "new_dark_vv18", "new_dark_vh25"]


def galati_scores(df_train: pd.DataFrame, gf: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Score the Galați tile-images with every S1-only configuration trained on all of SEN12FLOOD."""
    y = df_train.flooding.values.astype(int)
    out = gf[[c for c in GALATI_KEEP if c in gf.columns]].copy()
    for j, (name, fc) in enumerate(source_sets(df_train).items()):
        if any(c.startswith("s2_") for c in fc) or not set(fc) <= set(gf.columns):
            continue
        m = _gbm(seed).fit(df_train[fc], y, sample_weight=compute_sample_weight("balanced", y))
        out[f"A{j}"] = m.predict_proba(gf[fc])[:, 1]
    out.attrs["pi_train"] = float(y.mean())
    return out
