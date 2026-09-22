"""
LoadLens - build paragraph-level human reading measures and run the sanity check.

For every paragraph version (162 paragraphs x Adv/Ele) this averages the eye-movement
and comprehension measures over the participants who read it, then compares the
Advanced and Elementary versions paired by paragraph.

This is the validation of the whole data path: simplified versions should be read
faster per word and should not be read with more regressions. If that does not come
out, something upstream is wrong.

Reads   : data/processed/onestop_trials.parquet
          data/processed/paragraphs.csv
Writes  : data/processed/paragraph_measures.csv

Run:  python code/build_paragraph_measures.py
"""

from pathlib import Path
import sys
import polars as pl
from scipy import stats

ROOT = Path(r"C:\loadlens")
PROC = ROOT / "data" / "processed"
TRIALS = PROC / "onestop_trials.parquet"
PARAS = PROC / "paragraphs.csv"
OUT = PROC / "paragraph_measures.csv"

KEY = ["article_title", "paragraph_id", "difficulty_level"]


def as_int_str(df: pl.DataFrame, col: str) -> pl.DataFrame:
    return df.with_columns(
        pl.col(col).cast(pl.Float64, strict=False).cast(pl.Int64, strict=False)
        .cast(pl.String).alias(col)
    )


def hedges_g(a, b) -> float:
    """Paired standardised mean difference with small-sample correction."""
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    sd = stats.tstd(d)
    if sd == 0:
        return float("nan")
    g = (sum(d) / n) / sd
    return g * (1 - 3 / (4 * n - 5))


def compare(df: pl.DataFrame, col: str, label: str, unit: str = "") -> None:
    """Paired Adv vs Ele comparison across paragraphs."""
    wide = (df.select(["paragraph_uid", "difficulty_level", col])
              .pivot(on="difficulty_level", index="paragraph_uid", values=col)
              .drop_nulls())
    if wide.height == 0 or "Adv" not in wide.columns or "Ele" not in wide.columns:
        print(f"  {label:<26} could not be computed")
        return
    adv, ele = wide["Adv"].to_list(), wide["Ele"].to_list()
    t, p = stats.ttest_rel(adv, ele)
    g = hedges_g(adv, ele)
    star = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "ns"
    print(f"  {label:<26} Adv {sum(adv)/len(adv):8.3f}{unit}   "
          f"Ele {sum(ele)/len(ele):8.3f}{unit}   g={g:+.2f}  p={p:.3g} {star}")


def main() -> None:
    for p in (TRIALS, PARAS):
        if not p.exists():
            sys.exit(f"ERROR: missing {p}")

    trials = pl.read_parquet(TRIALS).pipe(as_int_str, "paragraph_id")
    paras = pl.read_csv(PARAS, infer_schema_length=0).pipe(as_int_str, "paragraph_id")
    paras = paras.with_columns(pl.col("n_words").cast(pl.Int64, strict=False))

    if "is_correct" in trials.columns:
        trials = trials.with_columns(
            pl.col("is_correct").cast(pl.String).str.to_lowercase()
            .is_in(["true", "1", "t"]).cast(pl.Float64).alias("correct")
        )

    print(f"trials                  : {trials.height:,}")
    print(f"paragraph versions      : {paras.height}")

    joined = trials.join(paras.select(KEY + ["paragraph_uid", "n_words"]), on=KEY, how="inner")
    print(f"trials joined to a text : {joined.height:,} "
          f"({joined.height / trials.height:.1%} of trials)")
    if joined.height < trials.height * 0.95:
        print("WARNING: many trials did not match a paragraph text; check the keys.")

    aggs = [
        pl.len().alias("n_readers"),
        pl.col("dwell_per_word").mean().alias("dwell_per_word_ms"),
        pl.col("total_dwell_ms").mean().alias("total_dwell_ms"),
        pl.col("regression_in_rate").mean().alias("regression_in_rate"),
        pl.col("skip_rate").mean().alias("skip_rate"),
        pl.col("mean_surprisal").mean().alias("mean_surprisal"),
        pl.col("mean_wordfreq").mean().alias("mean_wordfreq"),
        pl.col("mean_word_length").mean().alias("mean_word_length"),
        pl.col("n_words").first().alias("n_words"),
    ]
    if "correct" in joined.columns:
        aggs.append(pl.col("correct").mean().alias("accuracy"))
    if "first_pass_ms" in joined.columns:
        aggs.append((pl.col("first_pass_ms") / pl.col("n_words")).mean()
                    .alias("first_pass_per_word_ms"))

    measures = (joined.group_by(["paragraph_uid", "article_title", "paragraph_id",
                                 "difficulty_level"])
                .agg(aggs)
                .sort(["article_title", "paragraph_id", "difficulty_level"]))

    measures.write_csv(OUT)
    print(f"\nwrote {OUT.name}  ({measures.height} rows)")
    print(f"readers per version     : "
          f"median {measures['n_readers'].median():.0f}, "
          f"min {measures['n_readers'].min()}, max {measures['n_readers'].max()}")

    print("\nAdvanced vs Elementary, paired across 162 paragraphs")
    print("(negative g = the Elementary version scores higher)")
    compare(measures, "n_words", "length (words)")
    compare(measures, "dwell_per_word_ms", "reading time per word", " ms")
    if "first_pass_per_word_ms" in measures.columns:
        compare(measures, "first_pass_per_word_ms", "first-pass time per word", " ms")
    compare(measures, "regression_in_rate", "regressions in (rate)")
    compare(measures, "skip_rate", "word skipping (rate)")
    compare(measures, "mean_surprisal", "mean surprisal (bits)")
    compare(measures, "mean_word_length", "mean word length")
    if "accuracy" in measures.columns:
        compare(measures, "accuracy", "comprehension accuracy")

    print("\nExpected pattern: Elementary is shorter, read faster per word, and")
    print("comprehension is equal or slightly better. If reading time per word is")
    print("not lower for Elementary, stop and tell me before going further.")


if __name__ == "__main__":
    main()
