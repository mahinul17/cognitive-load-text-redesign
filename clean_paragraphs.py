"""
LoadLens - clean and verify the OneStop paragraph texts.  (v2)

v1 keyed on article_id, which is NOT unique: it runs 1-10 within each of three
article batches, so paragraphs from different articles collided. This version
keys on article_title, which is unique per article, and builds a stable
paragraph_uid used by every later step.

Reads   : data/processed/onestop_paragraphs.csv   (raw versions incl. practice)
          data/processed/onestop_trials.parquet   (the trials we kept)
Writes  : data/processed/paragraphs.csv           (clean working set)

Run:  python code/clean_paragraphs.py
"""

from pathlib import Path
import re
import sys
import unicodedata
import polars as pl

ROOT = Path(r"C:\loadlens")
PROC = ROOT / "data" / "processed"
RAW_PARAS = PROC / "onestop_paragraphs.csv"
TRIALS = PROC / "onestop_trials.parquet"
OUT = PROC / "paragraphs.csv"

EXPECTED_PARAGRAPHS = 162          # per the OneStop dataset paper
MOJIBAKE = re.compile(r"\u00e2\u20ac|\u00c2 ")


def fix_mojibake(text: str) -> str:
    if not isinstance(text, str) or not MOJIBAKE.search(text):
        return text
    try:
        return text.encode("cp1252", errors="strict").decode("utf-8", errors="strict")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def normalise(text: str) -> str:
    if not isinstance(text, str):
        return text
    text = fix_mojibake(text).replace("\u00a0", " ").replace("\r\n", "\n")
    return re.sub(r"[ \t]+", " ", text).strip()


def slug(title: str, n: int = 40) -> str:
    s = unicodedata.normalize("NFKD", str(title)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    return s[:n].rstrip("-")


def as_int_str(df: pl.DataFrame, col: str) -> pl.DataFrame:
    return df.with_columns(
        pl.col(col).cast(pl.Float64, strict=False).cast(pl.Int64, strict=False)
        .cast(pl.String).alias(col)
    )


def main() -> None:
    for p in (RAW_PARAS, TRIALS):
        if not p.exists():
            sys.exit(f"ERROR: missing {p}\nRun extract_onestop.py first.")

    paras = pl.read_csv(RAW_PARAS, infer_schema_length=0)
    trials = pl.read_parquet(TRIALS)

    for col in ("article_title", "paragraph_id", "difficulty_level", "paragraph"):
        if col not in paras.columns:
            sys.exit(f"ERROR: column '{col}' missing from {RAW_PARAS.name}")

    print(f"raw paragraph versions        : {paras.height}")
    print(f"distinct article titles       : {paras['article_title'].n_unique()}")

    damaged = paras.filter(pl.col("paragraph").str.contains("\u00e2\u20ac", literal=True)).height
    print(f"versions with encoding damage : {damaged}"
          + ("  (repaired)" if damaged else ""))

    paras = (paras
             .with_columns(pl.col("paragraph").map_elements(normalise, return_dtype=pl.String))
             .pipe(as_int_str, "paragraph_id"))

    KEY = ["article_title", "paragraph_id", "difficulty_level"]

    # keep only paragraphs actually read in the trials we kept (drops practice)
    used = (trials.select(["article_title", "paragraph_id", "difficulty_level"])
            .unique().pipe(as_int_str, "paragraph_id"))
    before = paras.height
    paras = paras.join(used, on=KEY, how="semi")
    print(f"dropped as practice/unused    : {before - paras.height}")

    before = paras.height
    paras = paras.unique(subset=KEY, keep="first")
    print(f"dropped as duplicates         : {before - paras.height}")

    paras = (paras
             .with_columns([
                 pl.col("paragraph").str.split(" ").list.len().alias("n_words"),
                 (pl.col("article_title").map_elements(slug, return_dtype=pl.String)
                  + pl.lit("-p") + pl.col("paragraph_id")).alias("paragraph_uid"),
             ])
             .select(["paragraph_uid", "article_title", "article_id", "paragraph_id",
                      "difficulty_level", "n_words", "paragraph"])
             .sort(["article_title", "paragraph_id", "difficulty_level"]))

    # ---- verification --------------------------------------------------
    n_unique_paras = paras.select(["article_title", "paragraph_id"]).unique().height
    levels = dict(zip(*paras["difficulty_level"].value_counts()
                      .to_dict(as_series=False).values()))
    print(f"\nclean paragraph versions      : {paras.height}")
    print(f"distinct paragraphs           : {n_unique_paras}  (expected {EXPECTED_PARAGRAPHS})")
    print(f"by level                      : {levels}")
    print(f"articles                      : {paras['article_title'].n_unique()}")

    ok = True
    if n_unique_paras != EXPECTED_PARAGRAPHS:
        print(f"WARNING: expected {EXPECTED_PARAGRAPHS} paragraphs, found {n_unique_paras}")
        ok = False
    pair = (paras.group_by(["article_title", "paragraph_id"])
            .agg(pl.len().alias("n_versions")).filter(pl.col("n_versions") != 2))
    if pair.height:
        print(f"WARNING: {pair.height} paragraphs lack an Adv/Ele pair")
        print(pair.head(10))
        ok = False
    else:
        print("every paragraph has both Adv and Ele  : yes")
    if paras["paragraph_uid"].n_unique() != paras.height / 2:
        print("WARNING: paragraph_uid is not unique per paragraph")
        ok = False

    for lvl in ("Adv", "Ele"):
        sub = paras.filter(pl.col("difficulty_level") == lvl)
        if sub.height:
            print(f"  {lvl}: mean {sub['n_words'].mean():.0f} words "
                  f"(min {sub['n_words'].min()}, max {sub['n_words'].max()})")

    paras.write_csv(OUT)
    print(f"\nwrote {OUT.name}  ({paras.height} rows)   checks passed: {ok}")

    row = paras.filter(pl.col("difficulty_level") == "Adv").row(0, named=True)
    print(f"\nsample - {row['paragraph_uid']} (Adv, {row['n_words']} words):")
    print(row["paragraph"][:300])


if __name__ == "__main__":
    main()
