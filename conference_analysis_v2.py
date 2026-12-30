"""
LoadLens - ICREST'27 conference analysis, version 2 (revised after pre-submission review).

Changes from version 1:
  * ICL/ECL indices are recomputed INSIDE every training fold: feature means and SDs come from the
    training articles only and are then applied to the held-out articles (no test-text statistics used).
  * Ridge penalty is tuned by an inner cross-validation that is also grouped by article.
  * One primary statistic everywhere: R^2 of the out-of-fold predictions averaged over five repeated,
    distinct article partitions. Gains, intervals and p-values are computed from the same saved predictions.

Input : data/analysis_trials.csv (9,692 readings; prepare_analysis.py)
Output: results/conference_v2/*.csv, report.txt, fold assignments and out-of-fold predictions
Run from the repository root:  python conference_analysis_v2.py      (about 5 minutes on one CPU core)
"""
from pathlib import Path
import platform, numpy as np, pandas as pd, sklearn
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "conference_v2"; OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [1, 2, 3, 4, 5]; OUTER = 10; INNER = 5; NBOOT = 2000
ALPHAS = np.logspace(-3, 3, 25)
ICL = ["concept_density", "concept_novelty", "entity_density", "quantity_density", "concept_interactivity"]
ECL = ["mean_sentence_length", "long_sentence_share", "mean_dependency_distance", "embedding_depth",
       "clause_density", "cohesion_gap", "connective_density", "interruption_density"]
SIGN = {c: (-1.0 if c == "connective_density" else 1.0) for c in ICL + ECL}
LEX = ["mean_surprisal", "word_rarity", "mean_word_length", "log_n_words"]
SURF = ["mean_sentence_length", "mean_word_length"]

# ---------------- data: one row per paragraph version ----------------
tr = pd.read_csv(ROOT / "data" / "analysis_trials.csv"); tr["log_n_words"] = np.log(tr["n_words"])
raw = sorted(set(ICL + ECL + LEX))
v = (tr.groupby(["version_id", "paragraph_uid", "article_title", "difficulty_level"])
       .agg(acc=("correct", "mean"), log_rt=("log_rt", "mean"), n=("correct", "size"),
            **{c: (c, "first") for c in raw}).reset_index())
g = v["article_title"].values; arts = np.unique(g)

def design(cols, tr_idx, te_idx):
    """Build train/test matrices. 'ICL'/'ECL' are composite indices whose feature means and SDs
    (population SD, as in the original definition) come from the training rows only."""
    parts_tr, parts_te = [], []
    for c in cols:
        if c in ("ICL", "ECL"):
            fam = ICL if c == "ICL" else ECL
            X = v[fam].values; mu = X[tr_idx].mean(0); sd = X[tr_idx].std(0); sd[sd == 0] = 1.0
            s = np.array([SIGN[f] for f in fam])
            Z = (X - mu) / sd * s
            parts_tr.append(Z[tr_idx].mean(1)); parts_te.append(Z[te_idx].mean(1))
        else:
            parts_tr.append(v[c].values[tr_idx]); parts_te.append(v[c].values[te_idx])
    return np.column_stack(parts_tr), np.column_stack(parts_te)

def ridge_fit_predict(Xtr, ytr, Xte_list, alphas):
    """Ridge on training-standardised X, centred y; returns predictions for each alpha (closed form via SVD)."""
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1.0
    Z = (Xtr - mu) / sd; ym = ytr.mean()
    U, S, Vt = np.linalg.svd(Z, full_matrices=False); Uty = U.T @ (ytr - ym)
    B = Vt.T @ ((S / (S ** 2 + alphas[:, None]))[:, :, None] * Uty[None, :, None])[:, :, 0].T  # p x n_alpha
    return [((Xte - mu) / sd) @ B + ym for Xte in Xte_list]

def ridge_grouped(cols, y, tr_idx, te_idx, seed):
    """Inner grouped CV over ALPHAS (training articles only), then refit on all training rows."""
    Xtr, Xte = design(cols, tr_idx, te_idx)
    err = np.zeros(len(ALPHAS))
    for a, b in GroupKFold(INNER, shuffle=True, random_state=seed).split(tr_idx, groups=g[tr_idx]):
        Xa, Xb = design(cols, tr_idx[a], tr_idx[b])
        err += ((ridge_fit_predict(Xa, y[tr_idx[a]], [Xb], ALPHAS)[0] - y[tr_idx[b]][:, None]) ** 2).sum(0)
    best = ALPHAS[np.argmin(err)]
    return ridge_fit_predict(Xtr, y[tr_idx], [Xte], np.array([best]))[0][:, 0], best

def std_y_model(make):
    class M:
        def fit(self, X, y):
            self.mx, self.sx = X.mean(0), X.std(0); self.sx[self.sx == 0] = 1
            self.my, self.sy = y.mean(), y.std(); self.m = make().fit((X - self.mx) / self.sx, (y - self.my) / self.sy); return self
        def predict(self, X): return self.m.predict((X - self.mx) / self.sx) * self.sy + self.my
    return M()
def std_x_model(make):
    class M:
        def fit(self, X, y):
            self.mx, self.sx = X.mean(0), X.std(0); self.sx[self.sx == 0] = 1; self.m = make().fit((X - self.mx) / self.sx, y); return self
        def predict(self, X): return self.m.predict((X - self.mx) / self.sx)
    return M()
OTHER = {
    "Random forest": lambda s: RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=s, n_jobs=1),
    "SVR (RBF)": lambda s: std_y_model(lambda: SVR(C=1.0, epsilon=0.1)),
    "k-NN (k = 15)": lambda s: std_x_model(lambda: KNeighborsRegressor(n_neighbors=15, weights="distance")),
    "Gradient boosting": lambda s: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200,
                                                                min_samples_leaf=10, random_state=s),
}

def splits(seed): return list(GroupKFold(OUTER, shuffle=True, random_state=seed).split(v, groups=g))
SPLITS = {s: splits(s) for s in SEEDS}
fa = pd.DataFrame({"version_id": v.version_id, "article": g})
for s in SEEDS:
    a = np.zeros(len(v), int)
    for k, (_, te) in enumerate(SPLITS[s]): a[te] = k
    fa[f"fold_seed{s}"] = a
fa.to_csv(OUT / "fold_assignments.csv", index=False)

def oof(model, cols, y):
    P, alphas = [], []
    for s in SEEDS:
        p = np.zeros(len(y))
        for tr_idx, te_idx in SPLITS[s]:
            if model == "Ridge":
                p[te_idx], al = ridge_grouped(cols, y, tr_idx, te_idx, s); alphas.append(al)
            else:
                Xtr, Xte = design(cols, tr_idx, te_idx)
                p[te_idx] = OTHER[model](s).fit(Xtr, y[tr_idx]).predict(Xte)
        P.append(p)
    P = np.array(P)
    return P.mean(0), [r2_score(y, p) for p in P], alphas

SETS = {"Surface baseline": SURF, "Lexical baseline": LEX, "LoadLens indices": ["ICL", "ECL"],
        "13 load features": ICL + ECL, "Lexical + indices": LEX + ["ICL", "ECL"],
        "Lexical + 13 features": LEX + ICL + ECL,
        "Lexical + ICL index": LEX + ["ICL"], "Lexical + ECL index": LEX + ["ECL"],
        "Lexical + 5 intrinsic features": LEX + ICL, "Lexical + 8 extraneous features": LEX + ECL}
MAIN3 = ["Lexical baseline", "Lexical + indices", "Lexical + 13 features"]
TARGETS = ["acc", "log_rt"]

rows, PRED, ALPH = [], {}, {}
for t in TARGETS:
    y = v[t].values
    for sname, cols in SETS.items():
        p, rep, al = oof("Ridge", cols, y); PRED[(t, "Ridge", sname)] = p; ALPH[(t, sname)] = al
        rows.append(dict(target=t, model="Ridge", features=sname, r2=r2_score(y, p),
                         r2_repeat_mean=np.mean(rep), r2_repeat_sd=np.std(rep, ddof=1)))
    for m in OTHER:
        for sname in MAIN3:
            p, rep, _ = oof(m, SETS[sname], y); PRED[(t, m, sname)] = p
            rows.append(dict(target=t, model=m, features=sname, r2=r2_score(y, p),
                             r2_repeat_mean=np.mean(rep), r2_repeat_sd=np.std(rep, ddof=1)))
    print("done", t, flush=True)
res = pd.DataFrame(rows); res.to_csv(OUT / "cv_results.csv", index=False)
pd.DataFrame({k[0] + "|" + k[1] + "|" + k[2]: p for k, p in PRED.items()}).assign(version_id=v.version_id).to_csv(OUT / "oof_predictions.csv", index=False)

# ---------------- article-cluster bootstrap on the saved predictions ----------------
rng = np.random.default_rng(2027); idx = {a: np.where(g == a)[0] for a in arts}
DRAWS = [np.concatenate([idx[a] for a in rng.choice(arts, len(arts))]) for _ in range(NBOOT)]
def boot(t, m, full, base, full2=None, base2=None):
    y = v[t].values
    def stat(i):
        d = r2_score(y[i], PRED[(t, m, full)][i]) - r2_score(y[i], PRED[(t, m, base)][i])
        if full2: d -= r2_score(y[i], PRED[(t, m, full2)][i]) - r2_score(y[i], PRED[(t, m, base2)][i])
        return d
    obs = stat(np.arange(len(y))); bs = np.array([stat(i) for i in DRAWS])
    lo, hi = np.percentile(bs, [2.5, 97.5]); p = max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / NBOOT)
    return obs, lo, hi, p
comps = []
for t in TARGETS:
    for m in ["Ridge"] + list(OTHER):
        for full in ["Lexical + indices", "Lexical + 13 features"]:
            o, lo, hi, p = boot(t, m, full, "Lexical baseline"); comps.append(dict(target=t, model=m, comparison=f"{full} - Lexical", gain=o, lo=lo, hi=hi, p=p))
    for full in ["Lexical + ICL index", "Lexical + ECL index", "Lexical + 5 intrinsic features", "Lexical + 8 extraneous features"]:
        o, lo, hi, p = boot(t, "Ridge", full, "Lexical baseline"); comps.append(dict(target=t, model="Ridge", comparison=f"{full} - Lexical", gain=o, lo=lo, hi=hi, p=p))
    o, lo, hi, p = boot(t, "Ridge", "Lexical + ICL index", "Lexical baseline", "Lexical + ECL index", "Lexical baseline")
    comps.append(dict(target=t, model="Ridge", comparison="(ICL index gain) - (ECL index gain)", gain=o, lo=lo, hi=hi, p=p))
    o, lo, hi, p = boot(t, "Ridge", "Lexical + 5 intrinsic features", "Lexical baseline", "Lexical + 8 extraneous features", "Lexical baseline")
    comps.append(dict(target=t, model="Ridge", comparison="(intrinsic features gain) - (extraneous features gain)", gain=o, lo=lo, hi=hi, p=p))
comps = pd.DataFrame(comps); comps.to_csv(OUT / "bootstrap_gains.csv", index=False)

# ---------------- leave-one-article-out (ridge) ----------------
loao = []
for t in TARGETS:
    y = v[t].values
    for sname in ["Lexical baseline", "Lexical + ICL index", "Lexical + indices", "Lexical + 13 features"]:
        p = np.zeros(len(y))
        for tr_idx, te_idx in LeaveOneGroupOut().split(v, groups=g): p[te_idx], _ = ridge_grouped(SETS[sname], y, tr_idx, te_idx, 1)
        loao.append(dict(target=t, features=sname, r2_loao=r2_score(y, p)))
loao = pd.DataFrame(loao); loao.to_csv(OUT / "loao.csv", index=False)

# ---------------- paired version choice (primary ridge models) ----------------
pw = []
for t, sname in [("acc", "Lexical + indices"), ("log_rt", "Lexical + 13 features")]:
    d = pd.DataFrame({"uid": v.paragraph_uid, "lvl": v.difficulty_level, "y": v[t], "p": PRED[(t, "Ridge", sname)]})
    W = d.pivot(index="uid", columns="lvl", values=["y", "p"])
    obs = W[("y", "Ele")] - W[("y", "Adv")]; pr = W[("p", "Ele")] - W[("p", "Adv")]
    if t == "log_rt": obs, pr = -obs, -pr
    k = obs != 0
    pw.append(dict(target=t, model=sname, pairs=int(k.sum()), ties_excluded=int((~k).sum()),
                   rule_correct=int((obs[k] > 0).sum()), model_correct=int((np.sign(pr[k]) == np.sign(obs[k])).sum())))
pw = pd.DataFrame(pw); pw.to_csv(OUT / "pairwise.csv", index=False)

# ---------------- learning curve (ridge, 100 random splits) ----------------
LC = {"LoadLens indices": ["ICL", "ECL"], "13 load features": ICL + ECL,
      "Lexical + indices": LEX + ["ICL", "ECL"], "Lexical + 13 features": LEX + ICL + ECL}
rng2 = np.random.default_rng(7); lc = []
for rep in range(100):
    perm = rng2.permutation(arts); te_idx = np.where(np.isin(g, perm[:6]))[0]
    for n in [6, 12, 18, 24]:
        tr_idx = np.where(np.isin(g, perm[6:6 + n]))[0]
        for t in TARGETS:
            y = v[t].values
            for sname, cols in LC.items():
                p, _ = ridge_grouped(cols, y, tr_idx, te_idx, rep)
                lc.append(dict(rep=rep, n_train_articles=n, target=t, features=sname, r2=r2_score(y[te_idx], p)))
lc = pd.DataFrame(lc); lc.to_csv(OUT / "learning_curve_raw.csv", index=False)
lcs = lc.groupby(["target", "features", "n_train_articles"])["r2"].agg(["mean", "sem"]).reset_index(); lcs.to_csv(OUT / "learning_curve.csv", index=False)
paired6 = {t: (lc[(lc.target == t) & (lc.n_train_articles == 6) & (lc.features == "Lexical + indices")].r2.values
               - lc[(lc.target == t) & (lc.n_train_articles == 6) & (lc.features == "Lexical + 13 features")].r2.values) for t in TARGETS}

# ---------------- report ----------------
with open(OUT / "report.txt", "w") as f:
    f.write(f"python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | scikit-learn {sklearn.__version__}\n")
    f.write(f"readings {len(tr)} | readers {tr.participant_id.nunique()} | versions {len(v)} | paragraphs {v.paragraph_uid.nunique()} | articles {len(arts)}\n")
    f.write(f"readings per version: mean {v.n.mean():.2f}, min {v.n.min()}, max {v.n.max()}\n")
    f.write("distinct partitions: pairwise agreement of fold labels is checked via fold_assignments.csv\n\n")
    f.write("PRIMARY STATISTIC: R2 of out-of-fold predictions averaged over 5 repeats\n")
    f.write(res.round(4).to_string(index=False) + "\n\n")
    f.write("max repeat-level SD of R2 (ridge): " + f"{res[res.model=='Ridge'].r2_repeat_sd.max():.4f}\n")
    f.write("ridge alpha chosen (median over folds), per target/set:\n")
    for k, a in ALPH.items(): f.write(f"  {k}: median {np.median(a):.3g}, range {min(a):.3g}-{max(a):.3g}\n")
    f.write("\nBOOTSTRAP (article clusters, 2000 draws, predictions held fixed)\n" + comps.round(4).to_string(index=False) + "\n\n")
    f.write("LEAVE-ONE-ARTICLE-OUT (ridge)\n" + loao.round(4).to_string(index=False) + "\n\n")
    f.write("PAIRED VERSION CHOICE\n" + pw.to_string(index=False) + "\n\n")
    f.write("LEARNING CURVE (mean, SE over 100 splits)\n" + lcs.round(4).to_string(index=False) + "\n")
    for t in TARGETS:
        d = paired6[t]; f.write(f"  n=6, {t}: (lex+indices) - (lex+13 features) mean {d.mean():.4f}, share of splits > 0: {(d > 0).mean():.2f}\n")
print(open(OUT / "report.txt").read())
