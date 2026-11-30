#!/usr/bin/env python3
"""Figure 3 - Representative benchmark scenes and point-level labels (FloraMPT).

Reads the annotated organ-level sub-clouds (read only) and renders
  (a) 4 compositions x 3 dates, true RGB
  (b) one 129-DAT three-species pot: RGB | species | organ | species-organ.

Usage:  python make_fig3.py DATA_ROOT OUT_DIR
PLY files are parsed directly with numpy (binary little-endian, x y z float,
red green blue uchar, nx ny nz float - as written by CloudCompare/Open3D).
"""
import glob
import json
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

if len(sys.argv) != 3:
    sys.exit("usage: python make_fig3.py DATA_ROOT OUT_DIR\n"
             "  DATA_ROOT: folder holding the stage folders 1_22_sept_24 ... 9_27_dec_24")
DATA, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)

DAT = {1: 33, 2: 40, 3: 47, 4: 61, 5: 68, 6: 87, 7: 98, 8: 115, 9: 129}
MAXPTS = 200_000
ELEV, AZIM = 20.0, -60.0          # same oblique camera for every panel
PSIZE = 0.3
RNG_SEED = 0
BG_MARGIN = 0.05                  # background kept within pot radius + 5 cm

# ---- selection: (row label, pot, {column stage: stage actually used}) -------
ROWS = [
    ("Cotton",           6,  {2: 2, 6: 6, 9: 9}),
    ("Cotton + PA",      55, {2: 2, 6: 6, 9: 8}),   # stage-9 plant cloud of pot 55 is detached from its pot (see report)
    ("Cotton + BG",      77, {2: 2, 6: 7, 9: 9}),   # pot 77 not imaged/annotated at stage 6
    ("Cotton + PA + BG", 96, {2: 2, 6: 6, 9: 9}),
]
COLS = [2, 6, 9]
PANEL_B = (96, 9)

# ---- colours ----------------------------------------------------------------
SPECIES_COL = {"background": "#BBBBBB", "cotton": "#009E73",
               "palmer": "#D55E00", "byg": "#0072B2"}
ORGAN_COL = {"background": "#BBBBBB", "leaf": "#56B4E9",
             "stem": "#E69F00", "seed": "#CC79A7"}
SO_COL = {"background": "#BBBBBB",
          "cotton_leaf": "#009E73", "cotton_stem": "#7FCEB9", "cotton_seed": "#00563F",
          "palmer_leaf": "#D55E00", "palmer_stem": "#F0A97F", "palmer_seed": "#7A3400",
          "byg_veg": "#0072B2", "byg_seed": "#9BD3F5"}


def hex2rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0


# ---- PLY reader -------------------------------------------------------------
def read_ply(path):
    with open(path, "rb") as f:
        hdr = b""
        while not hdr.endswith(b"end_header\n"):
            line = f.readline()
            if not line:
                raise IOError("no end_header in " + path)
            hdr += line
        lines = hdr.decode("ascii", "replace").split("\n")
        assert "binary_little_endian" in lines[1], (path, lines[1])
        n, props, inv = None, [], False
        for l in lines:
            t = l.split()
            if t[:2] == ["element", "vertex"]:
                n, inv = int(t[2]), True
            elif t[:1] == ["element"]:
                inv = False
            elif t[:1] == ["property"] and inv:
                props.append((t[2], t[1]))
        tm = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4", "uint": "<u4"}
        a = np.fromfile(f, dtype=np.dtype([(nm, tm[ty]) for nm, ty in props]), count=n)
    xyz = np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)
    rgb = np.stack([a["red"], a["green"], a["blue"]], 1).astype(np.float64) / 255.0
    return xyz, rgb


# ---- file-name parsing ------------------------------------------------------
def parse_name(fname):
    """-> (species, organ, [pot ids]) ; background -> ('background','background',[...])."""
    s = re.sub(r"[\s\-_]*Cloud\.ply$", "", fname)
    t = [x for x in s.split("_") if x != ""]
    if t[0] == "background":
        rest = t[1:]
        if rest and rest[0] == "pot":
            rest = rest[1:]
        return "background", "background", [int(x) for x in rest[2:]]
    sp = t[0]
    if t[1].isdigit():                       # e.g. byg_4_20oct24_46 (no organ)
        organ, rest = None, t[1:]
    else:
        organ, rest = t[1], t[2:]
    return sp, organ, [int(x) for x in rest[2:]]


def find_scene(stage, pot):
    sdir = [d for d in glob.glob(os.path.join(DATA, f"{stage}_*")) if os.path.isdir(d)][0]
    hits = []
    for sc in sorted(glob.glob(os.path.join(sdir, "*"))):
        for f in os.listdir(sc):
            sp, org, pots = parse_name(f)
            if sp != "background" and pot in pots:
                hits.append(sc)
                break
    assert len(hits) == 1, (stage, pot, hits)
    return hits[0]


# ---- loading one pot ----------------------------------------------------------
def load_pot(stage, pot, log):
    sc = find_scene(stage, pot)
    files = sorted(os.listdir(sc))
    plant, bgfile = [], None
    for f in files:
        sp, org, pots = parse_name(f)
        if sp == "background":
            bgfile = f
        elif pot in pots:
            if org is None:
                print("WARNING organ missing in", f, "-> treated as leaf")
                org = "leaf"
            plant.append((f, sp, org, pots))
    X, C, SP, OR = [], [], [], []
    rec = {"scene_dir": os.path.relpath(sc, DATA), "files": {}}
    for f, sp, org, pots in plant:
        x, c = read_ply(os.path.join(sc, f))
        X.append(x); C.append(c); SP += [sp] * len(x); OR += [org] * len(x)
        rec["files"][f] = len(x)
        if len(pots) > 1:
            rec.setdefault("notes", []).append(f"{f}: file name carries pots {pots}")
    P = np.vstack(X)
    # --- pot centre: start from lowest stem (else any plant) points ---------
    SPa, ORa = np.array(SP), np.array(OR)
    st = P[ORa == "stem"] if np.any(ORa == "stem") else P
    c0 = np.median(st[st[:, 2] <= np.percentile(st[:, 2], 5), :2], 0)
    B, BC = read_ply(os.path.join(sc, bgfile))
    near = np.linalg.norm(B[:, :2] - c0, axis=1) < 0.40
    h, e = np.histogram(B[near, 2], bins=np.arange(B[near, 2].min(), B[near, 2].max() + 0.005, 0.005))
    floor = e[np.argmax(h)] + 0.0025
    cen = c0.copy()
    for r in (0.25, 0.20, 0.19, 0.19):
        m = (np.linalg.norm(B[:, :2] - cen, axis=1) < r) & (B[:, 2] > floor + 0.05) & (B[:, 2] < floor + 0.40)
        q = B[m, :2]
        lo, hi = np.percentile(q, 0.5, 0), np.percentile(q, 99.5, 0)
        cen = (lo + hi) / 2
    diam = float(np.mean(hi - lo))
    rad = diam / 2
    keep = (np.linalg.norm(B[:, :2] - cen, axis=1) <= rad + BG_MARGIN) & (B[:, 2] >= floor - 0.02)
    rec["files"][bgfile] = {"total": int(len(B)), "kept_after_pot_crop": int(keep.sum())}
    rec.update(pot_centre_xy=cen.round(4).tolist(), floor_z=round(float(floor), 4),
               pot_diameter_m=round(diam, 4))
    X = np.vstack([P, B[keep]])
    C = np.vstack(np.vstack([np.vstack(C), BC[keep]]))
    SPa = np.concatenate([SPa, np.full(keep.sum(), "background")])
    ORa = np.concatenate([ORa, np.full(keep.sum(), "background")])
    rec["n_points_total"] = int(len(X))
    rng = np.random.default_rng(RNG_SEED)
    if len(X) > MAXPTS:
        idx = rng.choice(len(X), MAXPTS, replace=False)
        X, C, SPa, ORa = X[idx], C[idx], SPa[idx], ORa[idx]
    rec["n_points_plotted"] = int(len(X))
    log[f"pot{pot}_stage{stage}"] = rec
    print(f"pot {pot} stage {stage}: {os.path.basename(sc)}  pts {rec['n_points_total']} -> "
          f"{rec['n_points_plotted']}  pot diam {diam:.3f} m")
    anchor = np.array([cen[0], cen[1], floor])
    return dict(X=X, C=C, SP=SPa, OR=ORa, anchor=anchor)


# ---- projection -------------------------------------------------------------
def project(X, anchor):
    a, e = np.radians(AZIM), np.radians(ELEV)
    Y = X - anchor
    u = -np.sin(a) * Y[:, 0] + np.cos(a) * Y[:, 1]
    v = -np.cos(a) * np.sin(e) * Y[:, 0] - np.sin(a) * np.sin(e) * Y[:, 1] + np.cos(e) * Y[:, 2]
    d = np.cos(e) * np.cos(a) * Y[:, 0] + np.cos(e) * np.sin(a) * Y[:, 1] + np.sin(e) * Y[:, 2]
    return u, v, d


def colours(p, mode):
    if mode == "rgb":
        return p["C"]
    if mode == "species":
        return np.array([hex2rgb(SPECIES_COL[s]) for s in p["SP"]])
    if mode == "organ":
        return np.array([hex2rgb(ORGAN_COL[o]) for o in p["OR"]])
    keys = []
    for s, o in zip(p["SP"], p["OR"]):
        if s == "background":
            keys.append("background")
        elif s == "byg":
            keys.append("byg_seed" if o == "seed" else "byg_veg")
        else:
            keys.append(f"{s}_{o}")
    return np.array([hex2rgb(SO_COL[k]) for k in keys])


def draw(ax, p, mode):
    u, v, d = project(p["X"], p["anchor"])
    o = np.argsort(d)                        # far first, near last
    ax.scatter(u[o], v[o], c=colours(p, mode)[o], s=PSIZE, marker=".",
               linewidths=0, rasterized=True)
    ax.set_axis_off()


def extents(p):
    u, v, _ = project(p["X"], p["anchor"])
    return (np.percentile(np.abs(u), 99.8), np.percentile(v, 0.1), np.percentile(v, 99.9))


def set_limits(axes, exts, aspect, pad=0.03):
    hw = max(e[0] for e in exts)
    bot = min(e[1] for e in exts)
    top = max(e[2] for e in exts)
    W = max(2 * hw, (top - bot) / aspect) * (1 + 2 * pad)
    y0 = bot - pad * W
    for ax in axes:
        ax.set_xlim(-W / 2, W / 2)
        ax.set_ylim(y0, y0 + W * aspect)
    return W


def scalebar(ax, W, length=0.10):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    xs = x0 + 0.05 * (x1 - x0); ys = y0 + 0.06 * (y1 - y0)
    ax.plot([xs, xs + length], [ys, ys], color="k", lw=1.2, solid_capstyle="butt")
    ax.text(xs + length / 2, ys + 0.025 * (y1 - y0), "10 cm", ha="center", va="bottom", fontsize=5.5)


# ---- figure -----------------------------------------------------------------
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42,
                     "savefig.facecolor": "white"})
MM = 1 / 25.4
FW, FH = 190, 232
fig = plt.figure(figsize=(FW * MM, FH * MM), facecolor="white")

# panel (a) geometry (mm)
lab_w, top_a, hdr = 25, 4, 5
cell_w = (FW - lab_w - 1) / 3
cell_h = 37
log = {"camera": {"elevation_deg": ELEV, "azimuth_deg": AZIM}, "max_points": MAXPTS}

fig.text(1 * MM / (FW * MM), 1 - top_a / FH + 0.002, "(a)", fontweight="bold", fontsize=9, va="top")
for j, s in enumerate(COLS):
    fig.text((lab_w + (j + 0.5) * cell_w) / FW, 1 - (top_a + hdr * 0.55) / FH,
             f"{DAT[s]} DAT", ha="center", va="center", fontsize=7.5)

for i, (label, pot, smap) in enumerate(ROWS):
    y_top = top_a + hdr + i * cell_h
    axes, exts, pots = [], [], []
    for j, s in enumerate(COLS):
        su = smap[s]
        ax = fig.add_axes([(lab_w + j * cell_w) / FW, 1 - (y_top + cell_h) / FH, cell_w / FW, cell_h / FH])
        p = load_pot(su, pot, log)
        draw(ax, p, "rgb")
        if su != s:
            ax.text(0.98, 0.97, f"{DAT[su]} DAT*", transform=ax.transAxes, ha="right", va="top", fontsize=5.5)
        axes.append(ax); exts.append(extents(p))
    W = set_limits(axes, exts, cell_h / cell_w)
    scalebar(axes[0], W)
    fig.text((lab_w - 1) / FW, 1 - (y_top + cell_h / 2) / FH, f"{label}\n(pot {pot})",
             ha="right", va="center", fontsize=6.5, rotation=0)

# panel (b)
yb = top_a + hdr + 4 * cell_h + 4
fig.text(1 / FW, 1 - yb / FH, "(b)", fontweight="bold", fontsize=9, va="top")
bw = (FW - 2) / 4
bh = 42
pB = load_pot(PANEL_B[1], PANEL_B[0], log)
titles = ["RGB", "Species labels", "Organ labels", "Species-organ labels"]
modes = ["rgb", "species", "organ", "so"]
axesB = []
for k in range(4):
    ax = fig.add_axes([(1 + k * bw) / FW, 1 - (yb + 4 + bh) / FH, bw / FW, bh / FH])
    draw(ax, pB, modes[k])
    ax.set_title(titles[k], fontsize=7, pad=1)
    axesB.append(ax)
Wb = set_limits(axesB, [extents(pB)] * 4, bh / bw)
scalebar(axesB[0], Wb)
fig.text(3 / FW, 1 - (yb + 4 + bh + 2) / FH,
         f"Pot {PANEL_B[0]}: cotton + Palmer\namaranth + barnyardgrass,\n{DAT[PANEL_B[1]]} DAT",
         fontsize=6, va="top")

legends = [
    [("Background", SPECIES_COL["background"]), ("Cotton", SPECIES_COL["cotton"]),
     ("Palmer amaranth", SPECIES_COL["palmer"]), ("Barnyardgrass", SPECIES_COL["byg"])],
    [("Background", ORGAN_COL["background"]), ("Leaf", ORGAN_COL["leaf"]),
     ("Stem", ORGAN_COL["stem"]), ("Reproductive", ORGAN_COL["seed"])],
    [("Cotton leaf", SO_COL["cotton_leaf"]), ("Cotton stem", SO_COL["cotton_stem"]),
     ("Cotton reprod.", SO_COL["cotton_seed"]),
     ("PA leaf", SO_COL["palmer_leaf"]), ("PA stem", SO_COL["palmer_stem"]),
     ("PA reprod.", SO_COL["palmer_seed"]),
     ("BG vegetative", SO_COL["byg_veg"]), ("BG reprod.", SO_COL["byg_seed"]),
     ("Background", SO_COL["background"])],
]
ncols = [1, 1, 2]
for k, (items, nc) in enumerate(zip(legends, ncols)):
    lax = fig.add_axes([(1 + (k + 1) * bw) / FW, 1 - (yb + 4 + bh + 22) / FH, bw / FW, 20 / FH])
    lax.set_axis_off()
    lax.legend(handles=[Patch(facecolor=c, edgecolor="none", label=t) for t, c in items],
               loc="upper center", ncol=nc, fontsize=5.5, frameon=False, handlelength=1.0,
               handleheight=0.9, columnspacing=0.8, labelspacing=0.3, handletextpad=0.4,
               borderaxespad=0)

fig.savefig(os.path.join(OUT, "fig_benchmark_scenes.pdf"), dpi=300)
fig.savefig(os.path.join(OUT, "fig_benchmark_scenes.png"), dpi=300)
with open(os.path.join(OUT, "fig3_sources.json"), "w") as f:
    json.dump(log, f, indent=1)
print("saved to", OUT)
