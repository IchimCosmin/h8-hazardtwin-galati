"""Figura CP4: trecerea din 14.09.2024 (în timpul viiturii) peste județul Galați, față de EMSR758.

    python docs/make_fig_cp4.py <galati_scores_cp4.csv> docs/galati/emsr758_tiles.csv docs/galati/galati_rules_cp4.csv \
        <folder cu pachetele EMSR758 AOI03 dezarhivate> docs/fig_cp4_galati.png

a) P(inundație) a lui M2 antrenat pe SEN12FLOOD, pe fiecare tile de 5 km;
b) anomalia relativă (scorul z al apei noi față de celelalte tile-uri din aceeași trecere).
Conturul gri = AOI03 Pechea; albastru = apa cartografiată de EMSR758 (FEP, aceeași trecere S1);
pătratele cu chenar negru = alarme ale regulii (R1 la a, R5 la b).
"""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from h8twin.galati import EPSG, TILE_M, make_grid  # noqa: E402

SC, LAB, RULES, EMS, OUT = sys.argv[1:6]
EVENT = "2024-09-14_DES_109"
INK, MUTED, BLUE = "#1B2A41", "#6A7179", "#2F6DB5"
plt.rcParams.update({"font.family": "IBM Plex Sans", "font.size": 9, "text.color": INK,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
cmap = LinearSegmentedColormap.from_list("h8", ["#F6F4EE", "#E9C8A4", "#C8702A", "#7A3E10"])

sc = pd.read_csv(SC, parse_dates=["date"])
if "A0" not in sc and "p_flood" in sc:
    sc = sc.rename(columns={"p_flood": "A0"})
s = sc[sc.n_prev >= 3].copy()
g = s.groupby("pass_id").new_dark_vv18
s["z"] = (s.new_dark_vv18 - g.transform("median")) / (g.transform(lambda v: (v - v.median()).abs().median()) + 1e-3)
rules = pd.read_csv(RULES).set_index("rule")
ev = s[s.pass_id == EVENT].set_index("tile")
lab = pd.read_csv(LAB).set_index("tile")
grid = make_grid()
x0, y0 = grid.x0, grid.y0


def shp(name):
    return gpd.read_file(next(Path(EMS).rglob(f"EMSR758_AOI03_FEP_PRODUCT_{name}_v1.shp"))).to_crs(EPSG)


aoi, water = shp("areaOfInterestA"), shp("observedEventA")
fig = plt.figure(figsize=(7.2, 3.3), dpi=285)
axes = [fig.add_axes([0.005, 0.02, 0.29, 0.84]), fig.add_axes([0.505, 0.02, 0.29, 0.84])]
caxes = [fig.add_axes([0.305, 0.50, 0.011, 0.30]), fig.add_axes([0.805, 0.50, 0.011, 0.30])]
panels = [("A0", "R1", "a) M2 antrenat pe SEN12FLOOD: P(inundație)", (0, 1), "P"),
          ("z", "R5", "b) Anomalie relativă: z al apei noi", (0, 20), "z")]
for ax, cax, (col, rid, title, (vmin, vmax), cl) in zip(axes, caxes, panels):
    thr = rules.loc[rid, "threshold"]
    for t, r in lab.iterrows():
        v = ev[col].get(t, np.nan)
        xa, ya = x0 + r.col * TILE_M, y0 - (r.row + 1) * TILE_M
        fc = cmap(np.clip((v - vmin) / (vmax - vmin), 0, 1)) if np.isfinite(v) else "#DDDDDD"
        ax.add_patch(Rectangle((xa, ya), TILE_M, TILE_M, fc=fc, ec="white", lw=0.6))
        if np.isfinite(v) and v >= thr:
            ax.add_patch(Rectangle((xa + 250, ya + 250), TILE_M - 500, TILE_M - 500, fc="none", ec=INK, lw=1.3))
    aoi.boundary.plot(ax=ax, color=MUTED, lw=0.9, ls="--")
    water.plot(ax=ax, color=BLUE, lw=0)
    for name, t in [("Pechea", "r4c2"), ("Galați", "r8c6"), ("Cudalbi", "r0c1")]:
        r = lab.loc[t]
        ax.text(x0 + (r.col + 0.5) * TILE_M, y0 - (r.row + 0.18) * TILE_M, name, ha="center", va="center",
                fontsize=6.2, color=INK, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(x0, x0 + grid.ncol * TILE_M)
    ax.set_ylim(y0 - grid.nrow * TILE_M, y0)
    ax.set_aspect("equal")
    ax.set_anchor("W")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.set_title(title, loc="left", fontsize=9, fontweight="bold")
    row = rules.loc[rid]
    txt = (f"14.09.2024: {int(row.event_alarms)} alarme;\n{int(row.event_hits_fep)} din {int(row.n_fep)} tile-uri\ninundate prinse\n\n"
           f"AUC pe AOI:\n{row.event_auc_del:.2f} (DEL) · {row.event_auc_fep:.2f} (FEP)\n\n"
           f"alarme false după\neveniment: {row.fa_30d_test:.0f} / 30 zile").replace("0.", "0,")
    fig.text(cax.get_position().x0, 0.44, txt, va="top", ha="left", fontsize=7, color=INK, linespacing=1.3)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin, vmax))
    cb = fig.colorbar(sm, cax=cax)
    cb.ax.tick_params(labelsize=6.5)
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    cb.ax.set_title(cl, fontsize=7.5)
fig.savefig(OUT, facecolor="white", bbox_inches="tight", pad_inches=0.04)
print("wrote", OUT)
