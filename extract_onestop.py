"""
LoadLens - extract the working subset from the OneStop reading-measures file.

Reads   : data/raw/onestop/precomputed_reading_measures/ia_Paragraph.csv  (~5.6 GB)
Writes  : data/processed/onestop_words.parquet       word-level reading measures
          data/processed/onestop_trials.parquet      one row per participant x paragraph
          data/processed/onestop_paragraphs.csv      the 324 paragraph texts (Adv + Ele)

Keeps only ordinary-reading, first-reading, non-practice trials.
Run:  python code\\extract_onestop.py
"""

from pathlib import Path
import sys
import polars as pl

ROOT = Path(r"C:\loadlens")
SRC = ROOT / "data" / "raw" / "onestop" / "precomputed_reading_measures" / "ia_Paragraph.csv"
OUT = ROOT / "data" / "processed"

# columns we keep from the ~160 available
ID_COLS = [
    "participant_id", "TRIAL_INDEX", "article_id", "article_title", "paragraph_id",
    "difficulty_level", "question_preview", "repeated_reading_trial", "practice_trial",
    "list_number", "onestopqa_question_id", "is_correct",
]
WORD_COLS = [
    "IA_ID", "IA_LABEL", "IA_DWELL_TIME", "IA_FIRST_FIXATION_DURATION",
    "IA_FIRST_RUN_DWELL_TIME", "IA_REGRESSION_PATH_DURATION",
    "IA_REGRESSION_IN", "IA_REGRESSION_OUT", "IA_SKIP", "IA_RUN_COUNT",
    "word_length", "word_length_no_punctuation", "wordfreq_frequency",
    "subtlex_frequency", "gpt2_surprisal",
]
NUMERIC = [
    "TRIAL_INDEX", "paragraph_id", "IA_ID", "IA_DWELL_TIME",
    "IA_FIRST_FIXATION_DURATION", "IA_FIRST_RUN_DWELL_TIME",
    "IA_REGRESSION_PATH_DURATION", "IA_REGRESSION_IN", "IA_REGRESSION_OUT",
    "IA_SKIP", "IA_RUN_COUNT", "word_length", "word_length_no_punctuation",
    "wordfreq_frequency", "subtlex_frequency", "gpt2_surprisal",
]
FLAGS = ["question_preview", "repeated_reading_trial", "practice_trial"]


def falsey(col: str):
    """Row is kept when the flag column is false."""
    return pl.col(col).cast(pl.String).str.to_lowercase().str.strip_chars().is_in(["false", "0", "f"])


def main() -> None:
    if not SRC.exists():
        sys.exit(f"ERROR: file not found:\n  {SRC}")
    OUT.mkdir(parents=True, exist_ok=True)

    # everything read as text first, then cast - the file uses "." for missing values
    lf = pl.scan_csv(SRC, infer_schema_length=0, ignore_errors=True)
    present = set(lf.collect_schema().names())

    wanted = ID_COLS + WORD_COLS
    missing = [c for c in wanted if c not in present]
    if missing:
        print("WARNING: these expected columns are absent and will be skipped:")
        for c in missing:
            print("   ", c)
    keep = [c for c in wanted if c in present]

    filters = [falsey(c) for c in FLAGS if c in present]
    if not filters:
        sys.exit("ERROR: none of the trial-flag columns were found; stopping.")

    base = lf.select(keep)
    for f in filters:
        base = base.filter(f)
    base = base.with_columns(
        [pl.col(c).cast(pl.Float64, strict=False) for c in NUMERIC if c in present]
    )

    print(f"\nPass 1/2  reading {SRC.name} ({SRC.stat().st_size/1e9:.1f} GB) ...")
    words_path = OUT / "onestop_words.parquet"
    base.sink_parquet(words_path)
    print(f"  wrote {words_path.name}  ({words_path.stat().st_size/1e6:.1f} MB)")

    words = pl.read_parquet(words_path)
    print(f"  rows: {words.height:,}   participants: {words['participant_id'].n_unique()}")

    # one row per participant x paragraph reading
    group = [c for c in ["participant_id", "TRIAL_INDEX", "article_id", "article_title",
                         "paragraph_id", "difficulty_level", "onestopqa_question_id",
                         "is_correct", "list_number"] if c in words.columns]
    trials = (
        words.group_by(group)
        .agg(
            pl.len().alias("n_words"),
            pl.col("IA_DWELL_TIME").sum().alias("total_dwell_ms"),
            pl.col("IA_FIRST_RUN_DWELL_TIME").sum().alias("first_pass_ms"),
            pl.col("IA_REGRESSION_IN").mean().alias("regression_in_rate"),
            pl.col("IA_SKIP").mean().alias("skip_rate"),
            pl.col("gpt2_surprisal").mean().alias("mean_surprisal"),
            pl.col("wordfreq_frequency").mean().alias("mean_wordfreq"),
            pl.col("word_length").mean().alias("mean_word_length"),
        )
        .with_columns((pl.col("total_dwell_ms") / pl.col("n_words")).alias("dwell_per_word"))
        .sort(["participant_id", "TRIAL_INDEX"])
    )
    trials_path = OUT / "onestop_trials.parquet"
    trials.write_parquet(trials_path)
    print(f"  wrote {trials_path.name}  ({trials.height:,} trials)")

    # pass 2: the paragraph texts themselves
    print("\nPass 2/2  collecting paragraph texts ...")
    ptext = [c for c in ["article_id", "article_title", "paragraph_id",
                         "difficulty_level", "paragraph"] if c in present]
    if "paragraph" not in present:
        print("  WARNING: no 'paragraph' column; skipping.")
    else:
        paras = (
            pl.scan_csv(SRC, infer_schema_length=0, ignore_errors=True)
            .select(ptext)
            .unique()
            .collect(engine="streaming")
            .sort([c for c in ["article_id", "paragraph_id", "difficulty_level"] if c in ptext])
        )
        paras_path = OUT / "onestop_paragraphs.csv"
        paras.write_csv(paras_path)
        print(f"  wrote {paras_path.name}  ({paras.height} paragraph versions)")
        if "difficulty_level" in paras.columns:
            print("  levels:", dict(zip(*paras["difficulty_level"].value_counts()
                                        .to_dict(as_series=False).values())))
        sample = paras.row(0, named=True)
        print("\n  sample paragraph (first 200 chars):")
        print("   ", sample["paragraph"][:200].replace("\n", " "))

    print("\nDONE.")


if __name__ == "__main__":
    main()
