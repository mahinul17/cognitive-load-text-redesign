"""
LoadLens - Run 2, part A: build the analysis datasets for analysis.R.

Reads : data/processed/onestop_trials.parquet     9,718 readings (reader x paragraph)
        data/processed/paragraph_features.csv     load features, 324 versions
Writes: data/processed/analysis_trials.csv        one row per reading, all variables
        data/processed/analysis_pairs.csv         one row per paragraph: original vs
                                                  redesigned, with the differences

Exclusions (reported in the paper):
  - readings with no recorded reading time
  - readings whose log reading time per word lies more than 3 SD from the mean

Note on frequency: OneStop stores word frequency as -log2(probability), so higher
values mean RARER words. It is renamed word_rarity here to avoid sign confusion.

Run:  python code/prepare_analysis.py
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(r"C:\loadlens")
PROC = ROOT / "data" / "processed"
TRIALS = PROC / "onestop_trials.parquet"
FEATS = PROC / "paragraph_features.csv"
DICT = PROC / "feature_dictionary.csv"
OUT_TRIALS = PROC / "analysis_trials.csv"
OUT_PAIRS = PROC / "analysis_pairs.csv"


def int_key(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").round().astype("Int64").astype(str)


def main() -> None:
    for p in (TRIALS, FEATS, DICT):
        if not p.exists():
            sys.exit(f"ERROR: missing {p}")

    trials = pd.read_parquet(TRIALS)
    feats = pd.read_csv(FEATS)
    features = pd.read_csv(DICT)["feature"].tolist()

    trials["paragraph_id"] = int_key(trials["paragraph_id"])
    feats["paragraph_id"] = int_key(feats["paragraph_id"])
    keys = ["article_title", "paragraph_id", "difficulty_level"]

    df = trials.merge(feats, on=keys, how="inner")
    n_in = len(trials)
    print(f"readings in                 : {n_in:,}")
    print(f"readings matched to features: {len(df):,}")
    if len(df) < 0.99 * n_in:
        print("WARNING: more than 1% of readings did not match a paragraph's features")

    df["correct"] = (df["is_correct"].astype(str).str.strip().str.lower()
                     .isin(["true", "1", "t"])).astype(int)
    df["ele"] = (df["difficulty_level"] == "Ele").astype(int)
    df["position"] = pd.to_numeric(df["paragraph_id"], errors="coerce")
    df["version_id"] = df["paragraph_uid"] + "_" + df["difficulty_level"]
    df = df.rename(columns={"mean_wordfreq": "word_rarity"})

    # ---- exclusions -------------------------------------------------------
    ok = df["dwell_per_word"].notna() & (df["dwell_per_word"] > 0)
    n_no_time = int((~ok).sum())
    df = df[ok].copy()
    df["log_rt"] = np.log(df["dwell_per_word"])
    z = (df["log_rt"] - df["log_rt"].mean()) / df["log_rt"].std(ddof=0)
    n_trim = int((z.abs() > 3).sum())
    df = df[z.abs() <= 3].copy()

    fp = df["first_pass_ms"] / df["n_words"]
    df["log_fp"] = np.where(fp > 0, np.log(fp.where(fp > 0)), np.nan)
    df["reg_rate"] = df["regression_in_rate"]

    # reader skill, split-half by article: each reading is paired with the reader's
    # accuracy on the OTHER half of their articles. (Leave-one-out accuracy must not
    # be used: within a reader it is perfectly anti-correlated with the current
    # answer, which leaks the outcome into the predictor.)
    order_col = "TRIAL_INDEX" if "TRIAL_INDEX" in df.columns else None
    arts = df[["participant_id", "article_title"]].copy()
    arts["first"] = (df[order_col] if order_col else 0)
    arts = (arts.groupby(["participant_id", "article_title"], as_index=False)["first"].min()
            .sort_values(["participant_id", "first", "article_title"]))
    arts["half"] = arts.groupby("participant_id").cumcount() % 2
    df = df.merge(arts[["participant_id", "article_title", "half"]],
                  on=["participant_id", "article_title"], how="left")
    acc = (df.groupby(["participant_id", "half"], as_index=False)["correct"].mean()
           .rename(columns={"correct": "skill"}))
    acc["half"] = 1 - acc["half"]                  # attach to the OTHER half
    df = df.merge(acc, on=["participant_id", "half"], how="left")

    print(f"excluded, no reading time   : {n_no_time}")
    print(f"excluded, beyond 3 SD       : {n_trim}")
    print(f"readings analysed           : {len(df):,} "
          f"({len(df) / n_in:.1%} of all readings)")
    print(f"readers                     : {df['participant_id'].nunique()}")
    print(f"paragraph versions          : {df['version_id'].nunique()}")
    print(f"articles                    : {df['article_title'].nunique()}")
    print(f"readers with a skill score  : "
          f"{df.loc[df['skill'].notna(), 'participant_id'].nunique()}")

    cols = (["participant_id", "article_title", "paragraph_uid", "version_id", "half",
             "difficulty_level", "ele", "position", "log_rt", "log_fp", "reg_rate",
             "skip_rate", "correct", "skill", "n_words", "mean_surprisal",
             "word_rarity", "mean_word_length", "n_concepts",
             "intrinsic_index", "extraneous_index"] + features)
    cols = list(dict.fromkeys(c for c in cols if c in df.columns))
    df[cols].to_csv(OUT_TRIALS, index=False)
    print(f"\nwrote {OUT_TRIALS.name}  ({len(df):,} rows, {len(cols)} columns)")

    # ---- paragraph pairs: original (Adv) vs redesigned (Ele) --------------
    per_version = (df.groupby(["paragraph_uid", "article_title", "difficulty_level"])
                   .agg(log_rt=("log_rt", "mean"), log_fp=("log_fp", "mean"),
                        reg_rate=("reg_rate", "mean"), accuracy=("correct", "mean"),
                        n_readers=("participant_id", "nunique"),
                        mean_surprisal=("mean_surprisal", "first"),
                        word_rarity=("word_rarity", "first"),
                        mean_word_length=("mean_word_length", "first"),
                        n_words=("n_words", "first"),
                        n_concepts=("n_concepts", "first"),
                        intrinsic_index=("intrinsic_index", "first"),
                        extraneous_index=("extraneous_index", "first"),
                        **{f: (f, "first") for f in features})
                   .reset_index())
    per_version["log_n_words"] = np.log(per_version["n_words"])

    wide = per_version.pivot(index=["paragraph_uid", "article_title"],
                             columns="difficulty_level")
    wide.columns = [f"{lvl.lower()}_{var}" for var, lvl in wide.columns]
    wide = wide.reset_index()
    for var in per_version.columns:
        if var in ("paragraph_uid", "article_title", "difficulty_level"):
            continue
        a, e = f"adv_{var}", f"ele_{var}"
        if a in wide.columns and e in wide.columns:
            wide[f"d_{var}"] = wide[a] - wide[e]
    wide = wide.dropna(subset=["d_log_rt", "d_accuracy"])
    wide.to_csv(OUT_PAIRS, index=False)
    print(f"wrote {OUT_PAIRS.name}  ({len(wide)} paragraph pairs)")

    print("\nquick look, paragraph level:")
    for lvl in ("Adv", "Ele"):
        v = per_version[per_version["difficulty_level"] == lvl]
        print(f"  {lvl}: reading time {np.exp(v['log_rt']).mean():6.1f} ms/word,"
              f" accuracy {v['accuracy'].mean():.3f}, readers/version "
              f"{v['n_readers'].median():.0f}")
    print("\nDONE. Next: the R analysis (same command line continues automatically).")


if __name__ == "__main__":
    main()
