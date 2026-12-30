"""Figs. 2 and 3 of the ICEEICT 2027 camera-ready, with value labels (Reviewer 5).
Run conference_analysis_v2.py first, then from the repository root:  python iceeict2027/make_figures.py"""
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
IN = HERE.parent / "results" / "conference_v2"; OUT = HERE / "figures"; OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
BLUE, ORANGE, PURPLE = "#2b6cb0", "#b7500f", "#6b46c1"
sgn = lambda x: f"{x:+.3f}".replace("0.", ".").replace("-", "\u2212")
num = lambda x: f"{x:.3f}".replace("0.", ".").replace("-", "\u2212")

# ---- Fig. 2: gain over the lexical baseline, 95% article-cluster bootstrap intervals ----
b = pd.read_csv(IN / "bootstrap_gains.csv"); b = b[b.model == "Ridge"]
order = ["Lexical + ICL index", "Lexical + ECL index", "Lexical + indices",
         "Lexical + 5 intrinsic features", "Lexical + 8 extraneous features", "Lexical + 13 features"]
labels = ["CDI", "PRI", "CDI and PRI", "5 content features", "8 presentation feat.", "All 13 features"]
cols, marks = [BLUE, ORANGE, PURPLE] * 2, ["o", "s", "D"] * 2
fig2, axes = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True)
for ax, t, lab, xl, xt in zip(axes, ["acc", "log_rt"], ["Comprehension", "Reading time"],
                              [(-0.05, 0.185), (-0.05, 0.285)], [[0, .05, .10], [0, .05, .10, .15]]):
    d = b[b.target == t].set_index("comparison").loc[[o + " - Lexical" for o in order]]
    for y, (_, r), c, mk in zip(range(5, -1, -1), d.iterrows(), cols, marks):
        ax.plot([r.lo, r.hi], [y, y], color=c, lw=1.2)
        ax.plot(r.gain, y, mk, ms=4, color=c, mfc=c if r.hi < 0 or r.lo > 0 else "white", mew=1)
        ax.text(xl[1], y, sgn(r.gain), ha="right", va="center", fontsize=7.5)
    ax.axvline(0, color="black", lw=0.5, ls=":"); ax.set_title(lab, fontsize=8.5)
    ax.set_xlim(*xl); ax.set_xticks(xt); ax.set_ylim(-0.6, 5.6)
    ax.set_xticklabels([f"{x:.2f}".replace("0.", ".") if x else "0" for x in xt])
    ax.tick_params(axis="both", labelsize=7.5, length=2)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
axes[0].set_yticks(range(5, -1, -1)); axes[0].set_yticklabels(labels, fontsize=7.5)
fig2.supxlabel(r"Gain in cross-validated $R^2$ over the lexical baseline", fontsize=8, x=0.62, y=0.045)
fig2.tight_layout(w_pad=0.6); fig2.savefig(OUT / "fig_ablation.pdf", bbox_inches="tight")

# ---- Fig. 3: learning curves ----
lc = pd.read_csv(IN / "learning_curve.csv")
A, B = "Lexical + indices", "Lexical + 13 features"
fig3, axes = plt.subplots(1, 2, figsize=(3.5, 1.95))
for ax, t, lab, yl in zip(axes, ["acc", "log_rt"], ["Comprehension", "Reading time"], [(-.115, .165), (.13, .45)]):
    D = {k: lc[(lc.target == t) & (lc.features == k)].sort_values("n_train_articles").reset_index(drop=True) for k in (A, B)}
    for k, c, mk, ls in [(A, BLUE, "o", "-"), (B, ORANGE, "s", "--")]:
        d = D[k]; o = D[B if k == A else A]
        dx = -0.35 if k == A else 0.35
        ax.errorbar(d.n_train_articles + dx, d["mean"], yerr=1.96 * d["sem"], color=c, marker=mk, ms=3.2, ls=ls, lw=1.1,
                    capsize=1.5, elinewidth=0.7, label=k)
        for i, r in d.iterrows():
            up = r["mean"] > o["mean"][i]; e = 1.96 * r["sem"]
            ax.annotate(num(r["mean"]), (r.n_train_articles + dx, r["mean"] + (e if up else -e)), xytext=(0, 1.5 if up else -1.5),
                        textcoords="offset points", ha="center", va="bottom" if up else "top", fontsize=7, color=c)
    ax.set_title(lab, fontsize=8.5); ax.set_xticks([6, 12, 18, 24]); ax.set_xlim(3, 27); ax.set_ylim(*yl)
    ax.set_xlabel("Training articles", fontsize=8); ax.tick_params(axis="both", labelsize=7.5, length=2)
    if t == "acc": ax.axhline(0, color="black", lw=0.4, ls=":")
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
axes[0].set_ylabel(r"Test $R^2$", fontsize=8)
h, l = axes[0].get_legend_handles_labels()
fig3.legend([x[0] for x in h], l, loc="lower center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.55, -0.02),
            handlelength=2.4, columnspacing=1.4)
fig3.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.6)
fig3.savefig(OUT / "fig_learning_curve.pdf", bbox_inches="tight")
