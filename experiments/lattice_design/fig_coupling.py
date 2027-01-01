"""Proposed Fig. 4 with a third panel: (a) largest Lyapunov exponent and (b) number of positive exponents versus the
coupling strength (five keys, as in the published Fig. 4), and (c) the percentage of weak keys of the generator
(1000 keys per coupling strength, pre-registered test of results/v2/weak_keys_PREREG.md).
Run from the project root after experiments/v2/weak_keys.py summary."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9})
# same colours, line styles and markers as Fig. 4 (experiments/ablation_figure.py)
SERIES = [("heterogeneous", "12 different maps (proposed)", "12D heterogeneous (paper)", "#0072B2", "-", "o"),
          ("8D heterogeneous", "8 different maps", "8D heterogeneous", "#009E73", "--", "s"),
          ("4D heterogeneous", "4 different maps", "4D heterogeneous", "#CC79A7", "-.", "^"),
          ("homogeneous logistic", "12 logistic maps", "12D homogeneous logistic", "#D55E00", ":", "D")]


def main(out="experiments/lattice_design/fig_coupling.png"):
    lyap = json.load(open("results/ablation_coupling.json"))
    weak = json.load(open("results/v2/weak_keys.json"))["e1"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.35))
    for key, label, wname, color, ls, mk in SERIES:
        rr = sorted((r for r in lyap if r["lattice"] == key), key=lambda r: r["eps"])
        eps = np.array([r["eps"] for r in rr])
        lmax = np.array([r["lmax"] for r in rr])
        npos = np.array([r["n_pos"] for r in rr])
        axes[0].plot(eps, np.median(lmax, axis=1), ls=ls, marker=mk, ms=3.2, lw=1.5, color=color, label=label)
        axes[0].fill_between(eps, lmax.min(axis=1), lmax.max(axis=1), color=color, alpha=0.12, lw=0)
        axes[1].plot(eps, np.median(npos, axis=1), ls=ls, marker=mk, ms=3.2, lw=1.5, color=color, label=label)
        ww = sorted((r for r in weak if r["source"] == wname), key=lambda r: r["eps"])
        axes[2].plot([r["eps"] for r in ww], [100.0 * r["weak"] / r["keys"] for r in ww], ls=ls, marker=mk, ms=3.2,
                     lw=1.5, color=color, label=label, clip_on=False, zorder=3 if key == "heterogeneous" else 2)
    for ax in axes:
        ax.axvline(0.1, color="#888888", lw=0.8, ls="--")
        ax.set_xlabel("coupling strength ε")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.set_xlim(0, 0.92)
    axes[0].axhline(0.0, color="#333333", lw=0.8)
    axes[0].set_ylabel("largest LE")
    axes[1].set_ylabel("number of positive LEs")
    axes[1].set_yticks(range(0, 13, 2))
    axes[2].set_ylabel("weak keys (%)")
    axes[2].set_ylim(0, 100)
    axes[2].text(0.14, 22, "proposed lattice:\n0 weak keys in\n12 000 key runs", fontsize=7.2,
                 color="#0072B2", va="bottom")
    axes[0].text(0.11, axes[0].get_ylim()[0] + 0.03, "design ε = 0.1", fontsize=7, color="#555555", va="bottom")
    for ax, tag in zip(axes, "abc"):
        ax.text(-0.27, 1.06, f"({tag})", transform=ax.transAxes, fontsize=9, fontweight="bold")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.89), w_pad=1.2)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=400)
    print("written", out)


if __name__ == "__main__":
    main()
