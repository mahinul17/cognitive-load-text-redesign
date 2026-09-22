"""
LoadLens - Run 3: publication figures and a few extra numbers for the paper.

Reads : results/tables/*.csv, data/processed/analysis_trials.csv, analysis_pairs.csv
Writes: manuscript/figures/fig2_study1_effects.pdf/.png
        manuscript/figures/fig3_redesign_changes.pdf/.png
        manuscript/figures/fig4_decomposition.pdf/.png
        manuscript/figures/fig5_skill.pdf/.png
        manuscript/figures/fig6_versions.pdf/.png
        results/extra_numbers.txt

Run:  python code/make_figures.py
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"C:\loadlens")
TAB = ROOT / "results" / "tables"
PROC = ROOT / "data" / "processed"
FIG = ROOT / "manuscript" / "figures"

C_INT = "#1f5fa8"     # intrinsic
C_EXT = "#d2691e"     # extraneous
C_OTH = "#8a8a8a"     # controls
C_ADV = "#5b5b5b"
C_ELE = "#2a9d8f"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9,
    "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "savefig.bbox": "tight", "savefig.dpi": 300,
})

LABEL = {
    "icl": "Intrinsic load (ICL)", "ecl": "Extraneous load (ECL)",
    "surp": "Surprisal", "rarity": "Word rarity", "wlen": "Word length",
    "loglen": "Text length (log)", "pos": "Paragraph position",
    "intrinsic_index": "Intrinsic load index", "extraneous_index": "Extraneous load index",
    "concept_density": "Concept density", "concept_novelty": "Concept novelty",
    "entity_density": "Named-entity density", "quantity_density": "Number/date density",
    "concept_interactivity": "Concept interactivity",
    "mean_sentence_length": "Sentence length", "long_sentence_share": "Long sentences (>30 w)",
    "mean_dependency_distance": "Dependency distance", "embedding_depth": "Embedding depth",
    "clause_density": "Clauses per sentence", "cohesion_gap": "Cohesion gaps",
    "connective_density": "Connectives", "interruption_density": "Interruptions",
    "pronoun_density": "Pronouns",
}


def save(fig, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote {name}.pdf / .png")


def need(path: Path) -> Path:
    if not path.exists():
        sys.exit(f"ERROR: missing {path}\nRun Run 2 (analysis.R) first.")
    return path


# ---------------------------------------------------------------------------
def fig2_study1() -> None:
    t = pd.read_csv(need(TAB / "study1_coefficients.csv"))
    panels = [("log_rt", "Total reading time", "b (log ms/word per SD)"),
              ("log_fp", "First-pass reading time", "b (log ms/word per SD)"),
              ("reg_rate", "Regression rate", "b (proportion per SD)"),
              ("correct", "Comprehension", "b (log-odds per SD)")]
    order = ["icl", "ecl", "surp", "rarity", "wlen", "loglen", "pos"]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.6), sharey=True, layout="constrained")
    for ax, (y, title, xlab) in zip(axes, panels):
        d = t[t["outcome"] == y].set_index("term").reindex(order)
        ys = np.arange(len(order))[::-1]
        for yi, term in zip(ys, order):
            r = d.loc[term]
            col = C_INT if term == "icl" else C_EXT if term == "ecl" else C_OTH
            ax.plot([r["lo"], r["hi"]], [yi, yi], color=col, lw=1.4)
            ax.plot(r["estimate"], yi, "o", color=col, ms=4.2,
                    mfc=col if r["p"] < .05 else "white")
        ax.axvline(0, color="black", lw=0.6, ls=":")
        ax.set_title(title)
        ax.set_xlabel(xlab)
        ax.set_yticks(ys)
        ax.set_yticklabels([LABEL[o] for o in order])
    save(fig, "fig2_study1_effects")


def fig3_changes() -> None:
    t = pd.read_csv(need(TAB / "study2_paired_changes.csv"))
    t = t[t["family"].isin(["index", "intrinsic", "extraneous"])].copy()
    n = t["n_pairs"]
    se = np.sqrt(1 / n + t["hedges_g"] ** 2 / (2 * n))
    t["g_lo"], t["g_hi"] = t["hedges_g"] - 1.96 * se, t["hedges_g"] + 1.96 * se
    blocks = []
    for fam in ["index", "intrinsic", "extraneous"]:
        b = t[t["family"] == fam].sort_values("hedges_g")
        blocks.append(b)
    rows = pd.concat(blocks)
    fig, ax = plt.subplots(figsize=(4.8, 4.9), layout="constrained")
    y = 0
    ticks, labels = [], []
    for fam, b in zip(["index", "intrinsic", "extraneous"], blocks):
        for _, r in b.iterrows():
            var = r["variable"]
            col = (C_INT if (var == "intrinsic_index" or fam == "intrinsic")
                   else C_EXT)
            sig = r["p_holm"] < .05
            ax.plot([r["g_lo"], r["g_hi"]], [y, y], color=col, lw=1.4)
            ax.plot(r["hedges_g"], y, "o", color=col, ms=4.5, mfc=col if sig else "white")
            ticks.append(y)
            labels.append(LABEL.get(var, var))
            y -= 1
        y -= 0.8
    ax.axvline(0, color="black", lw=0.6, ls=":")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Hedges' g (original minus redesigned)")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=C_INT, marker="o", lw=1.4, label="intrinsic"),
                       Line2D([], [], color=C_EXT, marker="o", lw=1.4, label="extraneous")],
              loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False)
    save(fig, "fig3_redesign_changes")


def fig4_decomposition() -> None:
    t = pd.read_csv(need(TAB / "study3_decomposition.csv"))
    models = ["M1 + extraneous (ECL)", "M2 + intrinsic (ICL)", "M3 + ECL + ICL",
              "M4 + ECL + ICL + lexical"]
    short = ["ECL only", "ICL only", "ECL + ICL", "ECL + ICL\n+ lexical"]
    cols = [C_EXT, C_INT, "#6a4c93", C_OTH]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True)
    for ax, (y, title) in zip(axes, [("log_rt", "Reading-time benefit of redesign"),
                                     ("correct", "Comprehension benefit of redesign")]):
        d = t[t["outcome"] == y].set_index("model")
        vals = [float(np.clip(d.loc[m, "share_accounted_pct"], -20, 100)) for m in models]
        raw = [d.loc[m, "share_accounted_pct"] for m in models]
        bars = ax.barh(range(len(models))[::-1], vals, color=cols, height=0.62)
        for b, v in zip(bars, raw):
            txt = "\u2265100%" if v >= 100 else f"{v:.0f}%"
            ax.text(max(b.get_width(), 0) + 2, b.get_y() + b.get_height() / 2, txt,
                    va="center", fontsize=7.5)
        m0 = d.loc["M0 redesign only"]
        eff = (f"total effect: {100 * (np.exp(m0['b_redesign']) - 1):+.1f}% time"
               if y == "log_rt" else f"total effect: {100 * m0['b_redesign']:+.1f} points")
        ax.set_title(f"{title}\n({eff})")
        ax.axvline(0, color="black", lw=0.6)
        ax.set_xlim(-20, 112)
        ax.set_xlabel("share of the redesign effect accounted for (%)")
        ax.set_yticks(range(len(models))[::-1])
        ax.set_yticklabels(short)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig4_decomposition")


def fig5_skill() -> None:
    t = pd.read_csv(need(TAB / "study4_skill_moderation.csv"))
    def b(outcome, term):
        return float(t[(t["outcome"] == outcome) & (t["term"] == term)]["estimate"].iloc[0])
    x = np.linspace(-2, 2, 50)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5))
    for ax, (y, title, ylab, fn) in zip(axes, [
            ("log_rt", "Reading time", "change in reading time per word (%)",
             lambda s: 100 * (np.exp(s * x) - 1)),
            ("correct", "Comprehension", "odds of a correct answer (x)",
             lambda s: np.exp(s * x))]):
        base, inter = b(y, "icl"), b(y, "icl:skill_z")
        for skill, ls, lab in [(-1, "--", "weaker readers (-1 SD)"),
                               (+1, "-", "stronger readers (+1 SD)")]:
            ax.plot(x, fn(base + inter * skill), ls=ls, color=C_INT, lw=1.5, label=lab)
        ax.axhline(0 if y == "log_rt" else 1, color="black", lw=0.6, ls=":")
        ax.set_xlabel("intrinsic load (SD from mean)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout(w_pad=2)
    save(fig, "fig5_skill")


def fig6_versions() -> pd.DataFrame:
    tr = pd.read_csv(need(PROC / "analysis_trials.csv"))
    v = (tr.groupby(["version_id", "difficulty_level"])
         .agg(icl=("intrinsic_index", "first"), ecl=("extraneous_index", "first"),
              acc=("correct", "mean"), rt=("log_rt", lambda s: np.exp(s).mean()))
         .reset_index())
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7))
    for ax, (xc, yc, xl, yl) in zip(axes, [
            ("icl", "acc", "intrinsic load index", "proportion correct"),
            ("ecl", "rt", "extraneous load index", "reading time (ms/word)")]):
        for lvl, col, lab in [("Adv", C_ADV, "original"), ("Ele", C_ELE, "redesigned")]:
            d = v[v["difficulty_level"] == lvl]
            ax.scatter(d[xc], d[yc], s=9, alpha=0.6, color=col, label=lab, lw=0)
        k, c = np.polyfit(v[xc], v[yc], 1)
        xs = np.linspace(v[xc].min(), v[xc].max(), 20)
        ax.plot(xs, k * xs + c, color="black", lw=1)
        r = np.corrcoef(v[xc], v[yc])[0, 1]
        ax.text(0.03, 0.04, f"r = {r:.2f}", transform=ax.transAxes, fontsize=7.5)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
    axes[0].legend(frameon=False, loc="upper right", markerscale=1.5)
    fig.tight_layout(w_pad=2)
    save(fig, "fig6_versions")
    return v


def extra_numbers(v: pd.DataFrame) -> None:
    out = []
    say = out.append
    say("EXTRA NUMBERS FOR THE PAPER")
    say("=" * 60)
    say(f"paragraph-version level (n = {len(v)}), raw correlations:")
    say(f"  r(intrinsic index, accuracy)       = {np.corrcoef(v['icl'], v['acc'])[0, 1]:+.3f}")
    say(f"  r(extraneous index, accuracy)      = {np.corrcoef(v['ecl'], v['acc'])[0, 1]:+.3f}")
    say(f"  r(intrinsic index, reading time)   = {np.corrcoef(v['icl'], v['rt'])[0, 1]:+.3f}")
    say(f"  r(extraneous index, reading time)  = {np.corrcoef(v['ecl'], v['rt'])[0, 1]:+.3f}")

    t = pd.read_csv(TAB / "study2_paired_changes.csv")
    n = t["n_pairs"]
    se = np.sqrt(1 / n + t["hedges_g"] ** 2 / (2 * n))
    say("\nHedges' g with approximate 95% CI (Study 2):")
    for (_, r), s in zip(t.iterrows(), se):
        if pd.notna(r["hedges_g"]):
            say(f"  {r['variable']:<26} g = {r['hedges_g']:+.2f} "
                f"[{r['hedges_g'] - 1.96 * s:+.2f}, {r['hedges_g'] + 1.96 * s:+.2f}]")

    p = pd.read_csv(PROC / "analysis_pairs.csv")
    p["rt_benefit"] = p["d_log_rt"]
    p["acc_benefit"] = -p["d_accuracy"]
    cols = ["d_extraneous_index", "d_intrinsic_index", "d_n_concepts",
            "d_mean_dependency_distance", "d_mean_sentence_length", "d_mean_word_length",
            "d_mean_surprisal", "d_word_rarity", "rt_benefit", "acc_benefit"]
    cols = [c for c in cols if c in p.columns]
    say(f"\ncorrelations among changes, original minus redesigned (n = {len(p)} pairs):")
    say(p[cols].corr().round(2).to_string())
    txt = "\n".join(out)
    (ROOT / "results" / "extra_numbers.txt").write_text(txt, encoding="utf-8")
    print("\n" + txt)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    print("making figures ...")
    fig2_study1()
    fig3_changes()
    fig4_decomposition()
    fig5_skill()
    v = fig6_versions()
    extra_numbers(v)
    print(f"\nFigures are in {FIG}")
    print("DONE. Paste this whole output into the chat.")


if __name__ == "__main__":
    main()
