"""
Additional analyses for the ICEEICT 2027 camera-ready (paper 2312), requested by the reviewers.

  (1) lexical + version-indicator baseline and the gain of the indices over it         (Reviewer 7, 1)
  (2) leave-one-feature-out and single-feature tests, ridge coefficients               (Reviewer 6, 2)
  (3) split-half noise ceiling                                                         (Reviewer 6, 3)
  (4) stronger parser and other thresholds                                             (Reviewer 6, 4)
  (5) transformer-embedding baseline                                                   (Reviewer 5, 6)

Folds, seeds, ridge tuning and bootstrap draws are identical to conference_analysis_v2.py, so every
number here is directly comparable with the numbers of the initial submission.
The trial-level mixed models (Reviewer 7, 2) are in mixed_models.R.

Run from the repository root:  python iceeict2027/revision_analysis.py
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent
TRIALS = HERE.parent / "data" / "analysis_trials.csv"
OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
SEEDS = [1, 2, 3, 4, 5]; OUTER = 10; INNER = 5; NBOOT = 2000
ALPHAS = np.logspace(-3, 3, 25)
WIDE = np.logspace(-1, 5, 25)                     # for the 768-dimensional embedding only
C = ["concept_density", "concept_novelty", "entity_density", "quantity_density", "concept_interactivity"]
E = ["mean_sentence_length", "long_sentence_share", "mean_dependency_distance", "embedding_depth",
     "clause_density", "cohesion_gap", "connective_density", "interruption_density"]
SIGN = {c: (-1.0 if c == "connective_density" else 1.0) for c in C + E}
LEX = ["mean_surprisal", "word_rarity", "mean_word_length", "log_n_words"]
TARGETS = ["acc", "log_rt"]

tr = pd.read_csv(TRIALS); tr["log_n_words"] = np.log(tr["n_words"])
raw = sorted(set(C + E + LEX))
v = (tr.groupby(["version_id", "paragraph_uid", "article_title", "difficulty_level"])
       .agg(acc=("correct", "mean"), log_rt=("log_rt", "mean"), n=("correct", "size"),
            **{c: (c, "first") for c in raw}).reset_index())
v["simplified"] = (v.difficulty_level == "Ele").astype(float)
g = v["article_title"].values; arts = np.unique(g); N = len(v)

# parser / threshold variants, columns suffixed by @variant
fv = pd.read_csv(HERE / "data" / "feature_variants.csv")
for tag, d in fv.groupby("variant"):
    d = d.set_index("version_id").loc[v.version_id]
    v = pd.concat([v, d[C + E].add_suffix("@" + tag).reset_index(drop=True)], axis=1)
z = np.load(HERE / "data" / "roberta_mean_embeddings.npz")
order = pd.Series(range(len(z["version_id"])), index=z["version_id"]).loc[v.version_id].values
EMB = z["X"][order].astype(float)


def design(cols, a, b):
    """Train/test matrices; index means/SDs and PCA axes come from the training rows only."""
    A, B = [], []
    for c in cols:
        if c.startswith("CDI") or c.startswith("PRI"):
            fam = C if c.startswith("CDI") else E
            drop = c.split("-")[1] if "-" in c else None
            suf = "@" + c.split("@")[1] if "@" in c else ""
            fam = [f for f in fam if f != drop]
            X = v[[f + suf for f in fam]].values
            mu, sd = X[a].mean(0), X[a].std(0); sd[sd == 0] = 1
            Z = (X - mu) / sd * np.array([SIGN[f] for f in fam])
            A.append(Z[a].mean(1)[:, None]); B.append(Z[b].mean(1)[:, None])
        elif c == "EMB":
            A.append(EMB[a]); B.append(EMB[b])
        elif c == "EMBPC":
            mu, sd = EMB[a].mean(0), EMB[a].std(0); sd[sd == 0] = 1
            Z = (EMB - mu) / sd
            Vt = np.linalg.svd(Z[a], full_matrices=False)[2][:10]
            A.append(Z[a] @ Vt.T); B.append(Z[b] @ Vt.T)
        else:
            x = v[c].values.astype(float)[:, None]; A.append(x[a]); B.append(x[b])
    return np.hstack(A), np.hstack(B)


def ridge(Xtr, y, Xte, al, coef=False):
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
    U, S, Vt = np.linalg.svd((Xtr - mu) / sd, full_matrices=False)
    B = Vt.T @ ((S / (S ** 2 + al[:, None])) * (U.T @ (y - y.mean()))[None]).T
    P = ((Xte - mu) / sd) @ B + y.mean()
    return (P, B) if coef else P


SPL = {s: list(GroupKFold(OUTER, shuffle=True, random_state=s).split(v, groups=g)) for s in SEEDS}


def oof(cols, y, alphas=ALPHAS):
    P, B = np.zeros((len(SEEDS), N)), []
    for k, s in enumerate(SEEDS):
        for a, b in SPL[s]:
            err = np.zeros(len(alphas))
            for i, j in GroupKFold(INNER, shuffle=True, random_state=s).split(a, groups=g[a]):
                Xi, Xj = design(cols, a[i], a[j])
                err += ((ridge(Xi, y[a[i]], Xj, alphas) - y[a[j]][:, None]) ** 2).sum(0)
            Xa, Xb = design(cols, a, b)
            p, beta = ridge(Xa, y[a], Xb, alphas[[np.argmin(err)]], coef=True)
            P[k, b] = p[:, 0]; B.append(beta[:, 0])
    return P.mean(0), [r2_score(y, p) for p in P], np.array(B)


SETS = {
    "Lexical": LEX, "Lexical + indices": LEX + ["CDI", "PRI"], "Lexical + CDI": LEX + ["CDI"],
    "Lexical + 13": LEX + C + E, "Lexical + 5 content": LEX + C,
    # (1) version indicator
    "Version only": ["simplified"], "Lexical + version": LEX + ["simplified"],
    "Lexical + version + CDI": LEX + ["simplified", "CDI"],
    "Lexical + version + indices": LEX + ["simplified", "CDI", "PRI"],
    "Lexical + version + 13": LEX + ["simplified"] + C + E,
    # (5) transformer embeddings
    "RoBERTa (768)": ["EMB"], "RoBERTa (10 PCs)": ["EMBPC"], "Lexical + RoBERTa (10 PCs)": LEX + ["EMBPC"],
    "Lexical + RoBERTa (10 PCs) + indices": LEX + ["EMBPC", "CDI", "PRI"],
    "Lexical + RoBERTa (10 PCs) + 13": LEX + ["EMBPC"] + C + E,
}
for f in C:                                                      # (2) content features one at a time
    SETS[f"Lexical + {f}"] = LEX + [f]
    SETS[f"Lexical + 5 content - {f}"] = LEX + [x for x in C if x != f]
    SETS[f"Lexical + indices - {f}"] = LEX + [f"CDI-{f}", "PRI"]
for t in fv.variant.unique():                                    # (4) parser and thresholds
    SETS[f"Lexical + indices @{t}"] = LEX + [f"CDI@{t}", f"PRI@{t}"]
    SETS[f"Lexical + CDI @{t}"] = LEX + [f"CDI@{t}"]
    SETS[f"Lexical + PRI @{t}"] = LEX + [f"PRI@{t}"]
    SETS[f"Lexical + 13 @{t}"] = LEX + [f"{x}@{t}" for x in C + E]

rows, PRED, COEF = [], {}, []
for t in TARGETS:
    y = v[t].values
    for name, cols in SETS.items():
        p, rep, B = oof(cols, y, WIDE if cols == ["EMB"] else ALPHAS)
        PRED[t, name] = p
        rows.append(dict(target=t, features=name, r2=r2_score(y, p), sd=np.std(rep, ddof=1)))
        if name in ("Lexical + 5 content", "Lexical + indices", "Lexical + 13"):
            for j, c in enumerate(cols):
                b = B[:, j] / y.std()                            # SD of target per SD of feature
                COEF.append(dict(target=t, features=name, term=c, beta=b.mean(), lo=b.min(), hi=b.max()))
res = pd.DataFrame(rows); res.to_csv(OUT / "cv_results.csv", index=False)
pd.DataFrame(COEF).to_csv(OUT / "ridge_coefficients.csv", index=False)
pd.DataFrame({f"{a}|{b}": p for (a, b), p in PRED.items()}).assign(version_id=v.version_id).to_csv(OUT / "oof_predictions.csv", index=False)

# ---- article-cluster bootstrap (same draws as conference_analysis_v2.py) ----
rng = np.random.default_rng(2027); idx = {a: np.where(g == a)[0] for a in arts}
DRAWS = [np.concatenate([idx[a] for a in rng.choice(arts, len(arts))]) for _ in range(NBOOT)]


def boot(t, full, base):
    y = v[t].values; f, b = PRED[t, full], PRED[t, base]
    st = lambda i: r2_score(y[i], f[i]) - r2_score(y[i], b[i])
    bs = np.array([st(i) for i in DRAWS]); lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(target=t, full=full, base=base, gain=st(np.arange(N)), lo=lo, hi=hi,
                p=max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / NBOOT))


PAIRS = [("Lexical + indices", "Lexical"), ("Lexical + 13", "Lexical"), ("Lexical + version", "Lexical"),
         ("Lexical + version + CDI", "Lexical + version"),
         ("Lexical + version + indices", "Lexical + version"), ("Lexical + version + 13", "Lexical + version"),
         ("Lexical + indices", "RoBERTa (768)"), ("Lexical + 13", "RoBERTa (768)"),
         ("Lexical + RoBERTa (10 PCs)", "Lexical"),
         ("Lexical + RoBERTa (10 PCs) + indices", "Lexical + RoBERTa (10 PCs)"),
         ("Lexical + RoBERTa (10 PCs) + 13", "Lexical + RoBERTa (10 PCs)")]
PAIRS += [(f"Lexical + {f}", "Lexical") for f in C]
PAIRS += [("Lexical + 5 content", f"Lexical + 5 content - {f}") for f in C]
PAIRS += [("Lexical + indices", f"Lexical + indices - {f}") for f in C]
for t in fv.variant.unique():
    PAIRS += [(f"Lexical + {k} @{t}", "Lexical") for k in ("indices", "CDI", "PRI", "13")]
bt = pd.DataFrame([boot(t, *p) for t in TARGETS for p in PAIRS]); bt.to_csv(OUT / "bootstrap_gains.csv", index=False)

# ---- (3) split-half noise ceiling: 1,000 random halves of the 180 readers ----
readers = tr.participant_id.unique(); rng = np.random.default_rng(11); nc = []
for col, t in [("correct", "acc"), ("log_rt", "log_rt")]:
    W = tr.pivot_table(index="participant_id", columns="version_id", values=col).loc[readers, v.version_id].values
    r = []
    for _ in range(1000):
        m = np.zeros(len(readers), bool); m[rng.permutation(len(readers))[:len(readers) // 2]] = True
        r.append(np.corrcoef(np.nanmean(W[m], 0), np.nanmean(W[~m], 0))[0, 1])
    r = np.array(r); full = 2 * r / (1 + r)
    best = max((res[(res.target == t) & (res.features == s)].r2.item(), s) for s in ("Lexical + indices", "Lexical + 13"))
    nc.append(dict(target=t, half_r=r.mean(), ceiling=full.mean(), lo=np.percentile(full, 2.5), hi=np.percentile(full, 97.5),
                   best_r2=best[0], best_set=best[1], share=best[0] / full.mean()))
nc = pd.DataFrame(nc); nc.to_csv(OUT / "noise_ceiling.csv", index=False)

with open(OUT / "revision_report.txt", "w") as f:
    pd.set_option("display.width", 200)
    for name, d in [("CV R2 (ridge)", res), ("BOOTSTRAP GAINS", bt), ("RIDGE COEFFICIENTS (SD units; range over 50 folds)", pd.DataFrame(COEF)),
                    ("NOISE CEILING", nc)]:
        f.write(name + "\n" + d.round(4).to_string(index=False) + "\n\n")
print(open(OUT / "revision_report.txt").read())
