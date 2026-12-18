"""Figures of the revised article (v2) from the files in results/v2/.

Main article : elahi3.png (operating points of Stage 4), elahi5.png (quality versus annealing budget)
Supplement   : FigS5 (DDT and |LAT| of S-box I), FigS6 (criteria after each stage), FigS7 (annealing traces
               of the key of S-box I), FigS8 (key sensitivity), FigS9 (comparison with published S-boxes),
               FigS10 (image-cipher demonstration). FigS1-S4 (dynamics of the lattice) are unchanged.
Usage: python tools/figures_v2.py [name ...]     (no name: all figures whose data exist)
"""
import collections
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sbox12d import gen  # noqa: E402
from sbox12d.core import ALL_COMPONENTS, N_ITER, N_OUT, NEIGH_W, SELF_W, ddt_matrix, walsh_matrix  # noqa: E402

MAIN = os.path.join(ROOT, "ieee_access", "latex")
SI = os.path.join(ROOT, "ieee_access", "si_v2", "figs")
RES = os.path.join(ROOT, "results", "v2")

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"          # categorical slots 1-3 (validated palette of v1)
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 10, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.labelcolor": INK2, "figure.dpi": 100, "savefig.dpi": 300,
    "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white", "lines.linewidth": 1.5,
})


def save(fig, folder, name):
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, name))
    plt.close(fig)
    print("wrote", os.path.relpath(os.path.join(folder, name), ROOT))


def batch():
    return sorted((json.loads(line) for line in open(os.path.join(RES, "batch.jsonl"))), key=lambda r: r["idx"])


def selected():
    return json.load(open(os.path.join(RES, "selected.json")))


# ------------------------------------------------------------------------------------------- main
def fig3_operating_points():
    """Vectorial versus average coordinate NL after Stage 3 and at both Stage-4 operating points (same keys).
    Values are discrete, so each group is drawn as bubbles whose area is the number of keys."""
    R, sel = batch(), selected()
    groups = [("after Stage 3", lambda r: r["S3_metrics"], C3, -0.4),
              ("constrained Stage 4 (default)", lambda r: r["constrained"]["metrics"], C1, 0.0),
              ("unconstrained Stage 4", lambda r: r["unconstrained"]["metrics"], C2, 0.4)]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    xs_all = sorted({g(r)["nl_vectorial"] for _, g, _, _ in groups for r in R})
    for v in xs_all:                       # one light band per (even) value of the vectorial NL
        ax.axvspan(v - 0.65, v + 0.65, color=GRID, alpha=0.45, lw=0, zorder=0)
    for name, g, color, dx in groups:
        cnt = collections.Counter((g(r)["nl_vectorial"], g(r)["nl_coord_avg"]) for r in R)
        xs = np.array([k[0] for k in cnt]) + dx
        ys = np.array([k[1] for k in cnt])
        n = np.array(list(cnt.values()))
        ax.scatter(xs, ys, s=8 + 4 * n, color=color, alpha=0.85, edgecolor="white", linewidth=0.8, zorder=2)
        ax.scatter([], [], s=40, color=color, label=name)          # legend handle of fixed size
    for tag, op, dx in (("S-box I", "constrained", 0.0), ("S-box II", "unconstrained", 0.4)):
        m = sel[tag]["metrics"]
        x, y = m["nl_vectorial"] + dx, m["nl_coord_avg"]
        ax.scatter([x], [y], s=150, facecolor="none", edgecolor=INK, linewidth=1.2, zorder=4)
        ax.annotate(tag, (x, y), xytext=(9, 4), textcoords="offset points", fontsize=8.5, color=INK)
    ax.set_xticks(xs_all)
    ax.set_xlim(min(xs_all) - 1.2, max(xs_all) + 1.2)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("vectorial nonlinearity (minimum over the 255 components)")
    ax.set_ylabel("average coordinate nonlinearity")
    leg = ax.legend(loc="lower left", fontsize=8, title=f"{len(R)} keys; bubble area proportional to the number of keys",
                    title_fontsize=8)
    leg._legend_box.align = "left"
    leg.get_title().set_color(INK2)
    save(fig, MAIN, "elahi3.png")


def fig5_budget():
    c = json.load(open(os.path.join(RES, "cost_v2.json")))["budget"]
    B = sorted(int(k) for k in c if k.isdigit())
    x = np.array(B)
    s3 = [c[str(b)]["stage3_nlv_mean"] for b in B]
    fin = [c[str(b)]["final_nlv_mean"] for b in B]
    assert s3 == fin, "constrained Stage 4 keeps the Stage-3 vectorial NL; otherwise draw both lines"
    avg = [c[str(b)]["final_avg_mean"] for b in B]
    mn = [c[str(b)]["final_min_coord_mean"] for b in B]
    assert all(c[str(b)]["final_du_hist"] == {"8": c["keys"]} for b in B), "caption says DU 8 for every key"
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.9))
    for ax, y, title, lim in ((axes[0], fin, "(a) mean vectorial NL", (100, 104)),
                              (axes[1], avg, "(b) mean average coordinate NL", (109.0, 111.0)),
                              (axes[2], mn, "(c) mean minimum coordinate NL", (108.0, 110.0))):
        ax.plot(x, y, "-o", color=C1, ms=4)
        ax.set_title(title)
        ax.set_ylim(*lim)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{b / 1000:g}k" if b < 10 ** 6 else f"{b / 10 ** 6:g}M" for b in B], fontsize=7.5)
        ax.set_xlabel("swaps per annealing stage")
        ax.axvline(10 ** 6, color=MUTED, ls=":", lw=1)
    fig.tight_layout()
    save(fig, MAIN, "elahi5.png")


# ---------------------------------------------------------------------------------------- supplement
def figS5_ddt_lat():
    S = np.array(selected()["S-box I"]["sbox"], np.int64)
    D = ddt_matrix(S)[1:, :]
    L = np.abs(walsh_matrix(S))[1:, :] // 2
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, M, title, lab, ext in (
            (axes[0], D, "(a) DDT, input differences a ≠ 0", "count", [-0.5, 255.5, 255.5, 0.5]),
            (axes[1], L.T, "(b) |LAT|, output masks b ≠ 0", "256·|bias|", [0.5, 255.5, 255.5, -0.5])):
        im = ax.imshow(M, cmap=BLUES, aspect="auto", interpolation="nearest", extent=ext)
        ax.set_title(title)
        ax.grid(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.046)
        cb.set_label(lab, color=INK2)
        cb.outline.set_edgecolor(AXIS)
    axes[0].set_xlabel("output difference")
    axes[0].set_ylabel("input difference")
    axes[1].set_xlabel("output mask b")
    axes[1].set_ylabel("input mask a")
    fig.tight_layout()
    save(fig, SI, "FigS5.png")


def figS6_stages():
    R = batch()
    stages = [("P", lambda r: r["P_metrics"]), ("Stage 3", lambda r: r["S3_metrics"]),
              ("Stage 4\n(constr.)", lambda r: r["constrained"]["metrics"]),
              ("Stage 4\n(unconstr.)", lambda r: r["unconstrained"]["metrics"])]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.0))
    for ax, key, title in ((axes[0], "nl_vectorial", "(a) vectorial NL"),
                           (axes[1], "nl_coord_avg", "(b) average coordinate NL"),
                           (axes[2], "du", "(c) differential uniformity")):
        vals = [np.array([g(r)[key] for r in R], float) for _, g in stages]
        m = [v.mean() for v in vals]
        lo = [v.mean() - v.min() for v in vals]
        hi = [v.max() - v.mean() for v in vals]
        ax.bar(range(4), m, color=[AXIS, C3, C1, C2], width=0.62)
        ax.errorbar(range(4), m, yerr=[lo, hi], fmt="none", ecolor=INK2, capsize=3, lw=1)
        for k, v in enumerate(m):
            ax.text(k, v + hi[k], f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.set_xticks(range(4))
        ax.set_xticklabels([s for s, _ in stages], fontsize=7.5)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        lo_lim = {"nl_vectorial": 80, "nl_coord_avg": 98, "du": 0}[key]
        ax.set_ylim(lo_lim, max(np.max(v) for v in vals) * (1.04 if key != "du" else 1.2))
    fig.tight_layout()
    save(fig, SI, "FigS6.png")


def figS7_traces():
    sel = selected()["S-box I"]
    key = bytes.fromhex(sel["key"])
    s, x = gen.run_orbit(gen.key_to_state(key), N_ITER, N_OUT, SELF_W, NEIGH_W)
    S3, _, _, _, t3 = gen.anneal(gen.ranking(s), x, gen.STAGE3, ALL_COMPONENTS)
    wcap, ducap = (gen.walsh_max(S3), gen.differential_uniformity(S3)) if sel["operating_point"] == "constrained" \
        else (256, 256)
    S4, _, _, _, t4 = gen.anneal(S3, x, gen.STAGE4, gen.STAGE4_WEIGHTS, wcap, ducap)
    n3 = len(t3)
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.9))
    for ax, col, title in ((axes[0], 2, "(a) vectorial NL of the current S-box"),
                           (axes[1], 3, "(b) differential uniformity"),
                           (axes[2], 1, "(c) cost")):
        ax.plot(t3[:, 0] / 1e6, t3[:, col], color=C3, lw=1.2, label="Stage 3")
        ax.plot((t4[:, 0] + n3 * 1000) / 1e6, t4[:, col], color=C1, lw=1.2, label="Stage 4a")
        ax.axvline(n3 * 1000 / 1e6, color=MUTED, ls=":", lw=1)
        ax.set_xlabel("swap proposals (millions)")
        ax.set_title(title, fontsize=9)
    axes[2].set_yscale("log")
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    save(fig, SI, "FigS7.png")


def figS8_keysens():
    ks = json.load(open(os.path.join(RES, "keysens_v2.json")))
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    for tag, color, mk in (("S-box I", C1, "o"), ("S-box II", C2, "s")):
        pb = ks[tag]["per_bit"]
        pos = sorted(int(p) for p in pb)
        ax.plot(pos, [100 * pb[str(p)] for p in pos], mk, color=color, ms=3.5, label=tag)
    ax.axhline(100 * 255 / 256, color=INK2, ls="--", lw=1)
    ax.text(512, 100 * 255 / 256, " ideal 99.61%", va="bottom", ha="right", fontsize=7.5, color=INK2)
    ax.set_xlabel("flipped key bit")
    ax.set_ylabel("changed S-box entries (%)")
    ax.set_xlim(-8, 520)
    ax.legend(fontsize=8, loc="lower left", ncol=2)
    save(fig, SI, "FigS8.png")


def figS9_comparison():
    """Reported (bars) and recomputed (diamonds) average coordinate NL, LP and DP of the published designs, and
    their recomputed vectorial NL, with S-boxes I and II and the two baselines without chaos."""
    lit = [("Lambić 2017", 106.75, None, 0.0391, "lambic2017_nonlineardyn"),
           ("Liu 2018", 104.50, 0.125, 0.0469, "liu2018_applsci"),
           ("Javeed 2020", 107.50, 0.148, 0.03625, "javeed2020_mtap"),
           ("Hua 2021", 105.25, None, 0.0547, "hua2021_nonlineardyn"),
           ("Jiang 2021", 106.75, 0.1328, None, "jiang2021_symmetry"),
           ("Aslam 2022", 106.00, 0.1328, 0.0380, "aslam2022_peerj"),
           ("Zhou 2023", 105.25, 0.1328, 0.0390, "zhou2023_nonlineardyn"),
           ("Zhang 2024", 106.50, 0.1320, None, "zhang2024_mathematics"),
           ("Özpolat 2025", 105.50, 0.1406, 0.0469, "ozpolat2025_entropy"),
           ("Liu 2025", 105.75, 0.1328, 0.0469, "liu2025_jips"),
           ("Akyol 2025", 109.75, 0.1328, 0.0391, "akyol2025_biomimetics"),
           ("Saleem 2026", 111.75, 0.125, 0.0391, "saleem2026_scirep"),
           ("Alshammari 2026", None, None, 0.03125, "alshammari2026_sensors"),
           ("Said 2026", 112.75, 0.129, 0.0293, "said2026_scirep_s2"),
           ("Freyre 2020 (search)", None, None, None, "freyre2020_symmetry")]
    rec_all = json.load(open(os.path.join(ROOT, "results", "published_recomputed.json"), encoding="utf-8"))
    sel = selected()
    alg = json.load(open(os.path.join(RES, "algebraic_baseline.json")))
    rows = []
    for name, avg, lp, dp, f in lit:
        r = rec_all[f]
        rows.append((name, (avg, lp, dp), (r["nl_coord_avg"], r["lp"], r["dp"]), r["nl_vectorial"], False))
    for tag in ("S-box I", "S-box II"):
        m = sel[tag]["metrics"]
        rows.append((tag, (None, None, None), (m["nl_coord_avg"], m["lp"], m["dp"]), m["nl_vectorial"], True))
    rows.append(("Inverse + affine (algebraic)", (None, None, None), (112.0, 0.0625, 4 / 256), 112, False))
    fig, axes = plt.subplots(2, 2, figsize=(9, 10.4))
    for ax, i, title, lo, fmt in ((axes[0, 0], 0, "(a) average coordinate NL (higher is better)", 100, "{:.2f}"),
                                  (axes[0, 1], 1, "(b) LP (lower is better)", 0, "{:.4f}"),
                                  (axes[1, 0], 2, "(c) DP (lower is better)", 0, "{:.4f}")):
        for k, (name, rep, rec, _, own) in enumerate(rows):
            v, w = rep[i], rec[i]
            if v is not None:
                ax.barh(k, v - lo, left=lo, color=AXIS, height=0.65)
            ax.scatter(w, k, marker="D", s=26, color=C1 if own else INK, edgecolor="white", linewidth=0.8, zorder=3)
            f = lambda z: fmt.format(z + 1e-9)  # noqa: E731
            label = f(w) if v is None or abs(v - w) < 5e-4 else f"{f(v)} (rec. {f(w)})"
            ax.annotate(label, (max(z for z in (v, w) if z is not None), k), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=7.5, color=INK2)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="y", visible=False)
        vmax = max(z for r in rows for z in (r[1][i], r[2][i]) if z is not None)
        ax.set_xlim(100, 115) if i == 0 else ax.set_xlim(0, vmax * 1.7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=AXIS),
               plt.Line2D([], [], marker="D", ls="", color=INK, markeredgecolor="white", markersize=5)]
    fig.legend(handles=handles, labels=["reported by the authors", "recomputed with our code"], loc="upper center",
               ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
    ax = axes[1, 1]
    for k, (name, _, _, nlv, own) in enumerate(rows):
        ax.barh(k, nlv - 80, left=80, color=C1 if own else INK2, height=0.65)
        ax.text(nlv, k, f" {nlv}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(80, 116)
    ax.set_title("(d) vectorial NL, recomputed", fontsize=9.5)
    ax.grid(axis="y", visible=False)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    save(fig, SI, "FigS9.png")
    _ = alg


def figS10_image():
    from experiments.image_app import _encrypt, images
    from experiments.v2.image_swap import ks_for
    sw = json.load(open(os.path.join(RES, "image_swap.json")))
    key = bytes.fromhex(sw["key"])
    S = np.array(selected()["S-box I"]["sbox"], np.int64)
    imgs = images()
    fig, axes = plt.subplots(3, 4, figsize=(10, 7.6))
    for j, (name, img) in enumerate(imgs.items()):
        p = img.astype(np.int64).ravel()
        c = _encrypt(p, S, ks_for(key, p.size)).reshape(img.shape).astype(np.uint8)
        axes[0, j].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[1, j].imshow(c, cmap="gray", vmin=0, vmax=255)
        axes[0, j].set_title(name, fontsize=9)
        for a in (axes[0, j], axes[1, j]):
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
        h = axes[2, j]
        h.hist(img.ravel(), bins=256, range=(0, 256), color=AXIS, label="plain")
        h.hist(c.ravel(), bins=256, range=(0, 256), color=C1, alpha=0.85, label="cipher")
        h.set_yscale("log")
        h.set_xlim(0, 256)
        h.tick_params(labelsize=7)
        if j == 0:
            h.legend(fontsize=7)
    axes[0, 0].set_ylabel("plain", fontsize=9)
    axes[1, 0].set_ylabel("cipher", fontsize=9)
    axes[2, 0].set_ylabel("pixels (log)", fontsize=8)
    fig.tight_layout()
    save(fig, SI, "FigS10.png")


ALL = {"fig3": fig3_operating_points, "fig5": fig5_budget, "S5": figS5_ddt_lat, "S6": figS6_stages,
       "S7": figS7_traces, "S8": figS8_keysens, "S9": figS9_comparison, "S10": figS10_image}

if __name__ == "__main__":
    names = sys.argv[1:] or list(ALL)
    for n in names:
        try:
            ALL[n]()
        except FileNotFoundError as e:
            print("skipped", n, "(missing", os.path.relpath(e.filename, ROOT) + ")")
