"""All figures of the README and the report.

    python analysis/make_figures.py        # -> figures/*.png (+ .pdf for the report)

Benchmark figures are drawn from bench/results/*.txt (one fox output line per
run) and skipped if those files are missing.
"""
import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

BLUE, ORANGE, AQUA, GREY, INK = "#257de0", "#f47230", "#00b894", "#9aa0a6", "#202124"
STAGE = ["#257de0", "#f47230", "#00b894", "#a55eea"]
plt.rcParams.update({
    "font.size": 10.5, "axes.titlesize": 11.5, "axes.labelsize": 10.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#5f6368",
    "axes.grid": True, "grid.color": "#e8eaed", "grid.linewidth": 0.8,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"))
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)
    print("wrote figures/" + name)


# --------------------------------------------------------------------------- #
def fig_schematic(q=3):
    """Fox's algorithm on a 3 x 3 grid: what each rank adds in each stage."""
    fig, axes = plt.subplots(1, q, figsize=(11.5, 4.3))
    for s, ax in enumerate(axes):
        ax.set_xlim(-0.15, q + 0.15)
        ax.set_ylim(q + 0.05, -0.75)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"stage {s}", color=INK, fontsize=12.5, pad=4, fontweight="bold")
        for r in range(q):
            k = (r + s) % q
            for c in range(q):
                root = c == k
                ax.add_patch(Rectangle((c + 0.04, r + 0.04), 0.92, 0.92,
                                       facecolor=STAGE[k], alpha=0.95 if root else 0.22,
                                       edgecolor="white", linewidth=2))
                txt = rf"$A_{{{r}{k}}}B_{{{k}{c}}}$"
                ax.text(c + 0.5, r + 0.47, txt, ha="center", va="center", fontsize=12.5,
                        color="white" if root else INK, fontweight="bold" if root else None)
            # broadcast along the row, from the owner of A_{r,k}
            for c in range(q):
                if c == k:
                    continue
                ax.add_patch(FancyArrowPatch((k + 0.5, r + 0.84), (c + 0.5, r + 0.84),
                                             arrowstyle="-|>", mutation_scale=10,
                                             color=STAGE[k] if c != k else "white", lw=1.5,
                                             shrinkA=0, shrinkB=0))
        if s < q - 1:
            ax.annotate("", xy=(q + 0.1, -0.05), xytext=(q + 0.1, 0.9),
                        arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6))
        ax.text(q / 2, -0.42, "B shifts up one row after the product" if s < q - 1
                else "after q stages: $C_{rc}=\\sum_k A_{rk}B_{kc}$",
                ha="center", fontsize=9.8, color="#5f6368")
    fig.text(0.5, -0.02, "Strong colour: the rank that broadcasts its block of A along its row "
             "(row communicator).  Each cell shows the product that rank (r, c) adds.",
             ha="center", fontsize=9.8, color="#5f6368")
    fig.subplots_adjust(wspace=0.08)
    save(fig, "fox_stages")


# --------------------------------------------------------------------------- #
def fig_demo():
    path = os.path.join(ROOT, "data", "demo.npz")
    if not os.path.exists(path):
        return
    d = np.load(path)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1))
    cmap = "magma"
    axes[0].imshow(d["A"], cmap=cmap, interpolation="nearest")
    axes[0].set_title("A: picture with shuffled columns")
    perm = d["B_perm"]
    axes[1].scatter(np.arange(perm.size), perm, s=0.15, color=INK, rasterized=True)
    axes[1].set_xlim(0, perm.size)
    axes[1].set_ylim(perm.size, 0)
    axes[1].set_aspect("equal")
    axes[1].set_title("B: permutation matrix (one 1 per row)")
    axes[2].imshow(d["C"], cmap=cmap, interpolation="nearest")
    axes[2].set_title("C = A B on 16 ranks" + ("  (bit-exact)" if d["exact"] else ""))
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#dadce0")
    fig.subplots_adjust(wspace=0.22)
    for a, b, sym in ((axes[0], axes[1], "×"), (axes[1], axes[2], "=")):
        x = (a.get_position().x1 + b.get_position().x0) / 2
        fig.text(x, 0.5, sym, fontsize=24, ha="center", va="center", color=INK)
    save(fig, "demo_unscramble")


# --------------------------------------------------------------------------- #
def load_runs(pattern):
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "bench", "results", pattern))):
        for line in open(f):
            if line.startswith("n="):
                kv = dict(re.findall(r"(\w+)=(\S+)", line))
                rows.append({k: (v if k in ("mode", "kernel") else float(v)) for k, v in kv.items()})
    return rows


def best(rows, **sel):
    out = {}
    for r in rows:
        if all(r[k] == v for k, v in sel.items()):
            key = int(r["p"])
            if key not in out or r["time"] < out[key]["time"]:
                out[key] = r
    return [out[k] for k in sorted(out)]


def fig_scaling():
    strong, weak = load_runs("strong_*.txt"), load_runs("weak_*.txt")
    if not strong or not weak:
        return
    fig, ax = plt.subplots(1, 3, figsize=(13.4, 4.3))
    sty = (("overlap", ORANGE, "o"), ("blocking", BLUE, "s"))

    # strong scaling: speed-up
    for mode, col, mk in sty:
        rs = best(strong, mode=mode)
        p = np.array([r["p"] for r in rs]); t = np.array([r["time"] for r in rs])
        ax[0].plot(p, t[0] / t, mk + "-", color=col, ms=6, lw=2, label=mode)
    t1 = min(r["time"] for r in strong if r["p"] == 1)
    rb = min((r for r in strong if r["p"] == 256), key=lambda r: r["time"])
    pp = np.array([1, 256])
    ax[0].plot(pp, pp, "--", color=GREY, lw=1.2, label="ideal")
    ax[0].annotate(f"{t1 / rb['time']:.0f}× faster\n{rb['gflops'] / 1e3:.1f} TFLOP/s",
                   (256, t1 / rb["time"]), xytext=(18, 75), fontsize=10, color=INK,
                   arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    ax[0].set_xscale("log", base=2); ax[0].set_yscale("log", base=2)
    ax[0].set(xlabel="MPI ranks", ylabel="speed-up over 1 rank",
              title=f"Strong scaling, n = {int(strong[0]['n'])}")
    ax[0].legend(loc="upper left")

    # weak scaling: sustained throughput
    for mode, col, mk in sty:
        rs = best(weak, mode=mode)
        p = np.array([r["p"] for r in rs]); g = np.array([r["gflops"] for r in rs]) / 1e3
        ax[1].plot(p, g, mk + "-", color=col, ms=6, lw=2, label=mode)
    g1 = max(r["gflops"] for r in weak if r["p"] == 1) / 1e3
    ax[1].plot(pp, g1 * pp, "--", color=GREY, lw=1.2, label="ideal")
    wb = max(weak, key=lambda r: r["gflops"])
    ax[1].annotate(f"{wb['gflops'] / 1e3:.1f} TFLOP/s\nn = {int(wb['n'])}", (wb["p"], wb["gflops"] / 1e3),
                   xytext=(20, 2.2), fontsize=10, color=INK,
                   arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    ax[1].set_xscale("log", base=2); ax[1].set_yscale("log", base=2)
    ax[1].set(xlabel="MPI ranks", ylabel="TFLOP/s",
              title=f"Weak scaling, {int(weak[0]['nb'])} × {int(weak[0]['nb'])} block per rank")
    ax[1].legend(loc="upper left")

    # communication wait, strong scaling
    rb_, ro_ = best(strong, mode="blocking"), best(strong, mode="overlap")
    keep = [i for i, r in enumerate(rb_) if r["p"] >= 4]
    x = np.arange(len(keep)); w = 0.4
    cb = np.array([rb_[i]["comm"] for i in keep]); co = np.array([ro_[i]["comm"] for i in keep])
    ax[2].bar(x - w / 2, cb * 1e3, w - 0.04, color=BLUE, label="blocking")
    ax[2].bar(x + w / 2, co * 1e3, w - 0.04, color=ORANGE, label="overlap")
    for i in range(len(keep)):
        ax[2].text(x[i] + w / 2, co[i] * 1e3 + 25, f"-{(1 - co[i] / cb[i]) * 100:.0f}%",
                   ha="center", fontsize=8.5, color=INK)
    ax[2].set_xticks(x, [str(int(rb_[i]["p"])) for i in keep])
    from matplotlib.ticker import FixedLocator, NullLocator
    P = [1, 4, 9, 16, 36, 64, 144, 256]
    for a, yt in ((ax[0], [1, 2, 4, 8, 16, 32, 64, 128, 256]), (ax[1], [0.05, 0.1, 0.2, 0.5, 1, 2, 4, 8])):
        a.xaxis.set_major_locator(FixedLocator(P)); a.xaxis.set_minor_locator(NullLocator())
        a.set_xticklabels([str(v) for v in P], fontsize=9)
        a.yaxis.set_major_locator(FixedLocator(yt)); a.yaxis.set_minor_locator(NullLocator())
        a.set_yticklabels([f"{v:g}" for v in yt])
    ax[2].set(xlabel="MPI ranks", ylabel="time waiting for messages (ms)",
              title="Overlap hides communication")
    ax[2].legend(loc="upper right"); ax[2].grid(axis="x")
    fig.tight_layout()
    save(fig, "scaling")


if __name__ == "__main__":
    fig_schematic()
    fig_demo()
    fig_scaling()
