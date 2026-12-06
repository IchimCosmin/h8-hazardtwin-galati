"""Command-line entry point.

    python -m h8twin.cli ingest  --root D:/data/SEN12FLOOD --out outputs
    python -m h8twin.cli figure  --out outputs [--seq 1]
    python -m h8twin.cli learn   --root D:/data/SEN12FLOOD --out outputs
    python -m h8twin.cli galati  --out outputs --start 2023-09-01 --end 2025-03-01
    python -m h8twin.cli cp4     --root D:/data/SEN12FLOOD --out outputs

`ingest` writes outputs/index.csv, outputs/split.csv, outputs/stats.json.
`figure` writes outputs/fig_cp1_sequence.png (dark-pixel fraction vs. label).
`learn` writes outputs/features.csv and outputs/results_v1_H8.csv (method vs. baselines).
`galati` reads the Sentinel-1 series over Galați from Planetary Computer (needs internet),
trains M2 on outputs/features.csv and writes the alert scenario (outputs/galati_*.csv).
`cp4` adds Sentinel-2 features, runs leave-one-region-out over the 21 regions for the baselines
and the source ablation (outputs/cp4_oof_H8.csv, outputs/results_cp4_H8.csv) and scores the
Galați series with every S1 configuration (outputs/galati_scores_cp4.csv).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .sen12flood import build_index, official_split_leakage, split_sequences
from .stats import index_stats, pixel_stats


def cmd_ingest(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    idx = build_index(a.root)
    idx.to_csv(out / "index.csv", index=False)
    split = split_sequences(idx[idx.sensor == "S1"], test_frac=a.test_frac, seed=a.seed)
    split.to_csv(out / "split.csv", index=False)
    stats = {"root": str(a.root), "index": index_stats(idx),
             "split": split.split.value_counts().to_dict(),
             "split_groups": int(split.group.nunique()),
             "official_split_leakage": official_split_leakage(idx)}
    if not a.no_pixels:
        stats["pixels_S1"] = pixel_stats(idx, n=a.n_pixels)
    (out / "stats.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    print(json.dumps(stats, indent=2, default=str))


def cmd_figure(a):
    from .figures import cp1_figure

    out = Path(a.out)
    idx = pd.read_csv(out / "index.csv", parse_dates=["date"], dtype={"seq": str})
    path = cp1_figure(idx, out, seq_main=a.seq, thr_db=a.water_db, lang=a.lang)
    print("wrote", path)


def _s1_features(a, out):
    import time

    import numpy as np

    from .features import extract_features

    fp, hp = out / "features.csv", out / "vv_hist.npy"
    if fp.exists() and hp.exists() and not a.recompute:
        return pd.read_csv(fp, dtype={"seq": str}), np.load(hp)
    t0 = time.time()
    idx = build_index(a.root, sensors=("S1",))
    print(f"index: {int(idx.available.sum())} S1 images with files / {len(idx)} listed", flush=True)
    df, hists = extract_features(idx, n_jobs=a.jobs, verbose=5)
    df.to_csv(fp, index=False)
    np.save(hp, hists)
    print(f"features: {df.shape} in {time.time() - t0:.0f}s", flush=True)
    return df, hists


def cmd_learn(a):
    from .learn import run_experiment

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df, hists = _s1_features(a, out)
    seeds = list(range(a.seeds))
    res = run_experiment(df, hists, seeds=seeds, test_frac=a.test_frac)
    res.round(4).to_csv(out / a.results, index=False)  # 4 zecimale: CSV-ul raportat
    s = res[res.row_type != "run"][["row_type", "method", "metric", "mean", "ci95_lo", "ci95_hi"]]
    print(s.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    off = res[(res.row_type == "run") & (res.split == "official_leaky")][["method", "bal_acc", "acc", "f1", "auc"]]
    print("\nofficial (leaky) split:\n" + off.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("wrote", out / a.results)


def cmd_galati(a):
    import numpy as np

    from . import galati as G

    out = Path(a.out)
    df = pd.read_csv(out / "features.csv", dtype={"seq": str})
    grid = G.make_grid()
    tiles = grid.tiles()
    tiles.to_csv(out / "galati_tiles.csv", index=False)
    fp = out / "galati_features.csv"
    if fp.exists() and not a.recompute:
        gf = pd.read_csv(fp, parse_dates=["date"])
    else:
        passes = G.search_passes(a.start, a.end)
        passes.drop(columns=["vv", "vh"]).to_csv(out / "galati_items.csv", index=False)
        print(f"{len(passes)} S1 items, {passes.pass_id.nunique()} passes, "
              f"orbits: {passes.groupby('orbit').pass_id.nunique().to_dict()}", flush=True)
        gf = G.galati_features(passes, grid)
        gf.to_csv(fp, index=False)
    model, cols = G.train_m2(df)
    summary = {"start": a.start, "end": a.end, "event": [a.event_start, a.event_end],
               "tiles": int(len(tiles)), "tile_images": int(len(gf)), "passes": int(gf.pass_id.nunique()),
               "thresholds": {}}
    for thr in a.thresholds:
        g, per = G.alert_table(gf, model, cols, threshold=thr, event=(a.event_start, a.event_end))
        q, e = per[~per.in_event], per[per.in_event]
        gq = g[g.scored & ~g.date.between(pd.Timestamp(a.event_start), pd.Timestamp(a.event_end))]
        summary["thresholds"][str(thr)] = {
            "quiet_passes": int(len(q)), "quiet_passes_with_alert": int((q.flagged > 0).sum()),
            "quiet_tile_flag_rate": round(float(gq.flag.mean()), 4) if len(gq) else None,
            "quiet_flagged_tiles_per_pass_mean": round(float(q.flagged.mean()), 2) if len(q) else None,
            "event_passes": int(len(e)), "event_passes_with_alert": int((e.flagged > 0).sum()),
            "event_flagged_tiles": e.flagged.astype(int).tolist(), "event_dates": e.date.dt.strftime("%Y-%m-%d").tolist()}
        if thr == a.thresholds[0]:
            g[["tile", "pass_id", "date", "orbit", "n_prev", "valid_frac", "d_vv_lt3", "new_dark_vv18",
               "p_flood", "scored", "flag"]].round(4).to_csv(out / "galati_tile_scores.csv", index=False)
            per.round(4).to_csv(out / "galati_passes.csv", index=False)
    (out / "galati_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def cmd_cp4(a):
    import time

    from . import cp4

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df, hists = _s1_features(a, out)
    sp = out / "features_s2.csv"
    if sp.exists() and not a.recompute:
        s2 = pd.read_csv(sp, dtype={"seq": str})
    else:
        t0 = time.time()
        idx = build_index(a.root, sensors=("S2",))
        print(f"index: {int(idx.available.sum())} S2 images with all bands / {len(idx)} listed", flush=True)
        s2 = cp4.extract_s2(idx, n_jobs=a.jobs, verbose=5)
        s2.to_csv(sp, index=False)
        print(f"S2 features: {s2.shape} in {time.time() - t0:.0f}s", flush=True)
    df = cp4.match_s2(df, s2)
    print(f"S1 images with a past S2 image (<= {cp4.S2_MAX_AGE} days): {df.s2_age_days.notna().mean():.1%}",
          flush=True)
    t0 = time.time()
    oof = cp4.run_loro(df, hists)
    oof.round(4).to_csv(out / "cp4_oof_H8.csv", index=False)
    names = cp4.config_names(df)
    res = cp4.summarize(oof, names, n_boot=a.n_boot)
    res.round(4).to_csv(out / "results_cp4_H8.csv", index=False)
    print(f"LORO + bootstrap: {time.time() - t0:.0f}s")
    show = res[res.row_type.isin(["loro_pooled", "paired_diff", "s2_subset", "s2_subset_diff", "s2_coverage",
                                  "calibration"]) & res.metric.isin(["bal_acc", "auc", "brier", "ece10"]
                                                                      + [m for m in res.metric.unique() if "share" in m])]
    print(show[["row_type", "method", "metric", "value", "ci95_lo", "ci95_hi"]].to_string(
        index=False, float_format=lambda v: f"{v:.3f}"))
    from .sen12flood import centroid
    reg = df.assign(region=cp4.region_groups(df), c=df.geography.map(centroid))
    reg = reg.groupby("region").agg(n_img=("seq", "size"), n_seq=("seq", "nunique"),
                                    pos_rate=("flooding", "mean"), c=("c", "first")).reset_index()
    reg["lon"] = reg.c.map(lambda c: c[0] if c else None)
    reg["lat"] = reg.c.map(lambda c: c[1] if c else None)
    reg.drop(columns="c").round(4).to_csv(out / "cp4_regions.csv", index=False)
    if a.no_galati:
        return
    from . import galati as G

    gp = out / "galati_features.csv"
    if gp.exists() and not a.recompute:
        gf = pd.read_csv(gp, parse_dates=["date"])
    else:
        passes = G.search_passes(a.start, a.end)
        gf = G.galati_features(passes, G.make_grid())
        gf.to_csv(gp, index=False)
    sc = cp4.galati_scores(df, gf)
    sc.round(4).to_csv(out / "galati_scores_cp4.csv", index=False)
    print("Galați:", sc.shape, "pi_train", round(sc.attrs["pi_train"], 4))


def main(argv=None):
    p = argparse.ArgumentParser(prog="h8twin")
    sub = p.add_subparsers(required=True)
    i = sub.add_parser("ingest")
    i.add_argument("--root", required=True, help="folder with S1list.json, S2list.json, 0001..0336")
    i.add_argument("--out", default="outputs")
    i.add_argument("--test-frac", type=float, default=0.2)
    i.add_argument("--seed", type=int, default=42)
    i.add_argument("--n-pixels", type=int, default=60)
    i.add_argument("--no-pixels", action="store_true")
    i.set_defaults(fn=cmd_ingest)
    f = sub.add_parser("figure")
    f.add_argument("--out", default="outputs")
    f.add_argument("--seq", default=None)
    f.add_argument("--water-db", type=float, default=-18.0)
    f.add_argument("--lang", choices=["ro", "en"], default="ro")
    f.set_defaults(fn=cmd_figure)
    l = sub.add_parser("learn")
    l.add_argument("--root", required=True)
    l.add_argument("--out", default="outputs")
    l.add_argument("--seeds", type=int, default=5)
    l.add_argument("--test-frac", type=float, default=0.2)
    l.add_argument("--jobs", type=int, default=-1)
    l.add_argument("--results", default="results_v1_H8.csv")
    l.add_argument("--recompute", action="store_true")
    l.set_defaults(fn=cmd_learn)
    g = sub.add_parser("galati")
    g.add_argument("--out", default="outputs")
    g.add_argument("--start", default="2023-09-01")
    g.add_argument("--end", default="2025-03-01")
    g.add_argument("--event-start", default="2024-09-13")
    g.add_argument("--event-end", default="2024-09-30")
    g.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 0.7, 0.9])
    g.add_argument("--recompute", action="store_true")
    g.set_defaults(fn=cmd_galati)
    c = sub.add_parser("cp4")
    c.add_argument("--root", required=True)
    c.add_argument("--out", default="outputs")
    c.add_argument("--jobs", type=int, default=-1)
    c.add_argument("--n-boot", type=int, default=2000)
    c.add_argument("--start", default="2023-09-01")
    c.add_argument("--end", default="2025-03-01")
    c.add_argument("--no-galati", action="store_true")
    c.add_argument("--recompute", action="store_true")
    c.set_defaults(fn=cmd_cp4)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
