"""
LoadLens - compute cognitive-load features for every paragraph version.

Runs locally in about a minute. No internet, no API keys.

Features are grouped by cognitive load theory (CLT) type using one explicit rule,
the "rewrite test":
  - EXTRANEOUS load: could be changed by rewording WITHOUT changing the
    information conveyed (HOW the text says it: sentence packaging, syntax,
    cohesion, signalling, interruptions, reference).
  - INTRINSIC load: could NOT be changed without changing the information
    (WHAT the text says: how many concepts, how many are new, how many named
    entities and quantities, how interconnected they are).

Reads : data/processed/paragraphs.csv
Writes: data/processed/paragraph_features.csv   one row per paragraph version
        data/processed/feature_dictionary.csv   documentation for the paper

Run:  python code/compute_features.py
"""

from __future__ import annotations
from itertools import combinations
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import spacy

ROOT = Path(r"C:\loadlens")
PARAS = ROOT / "data" / "processed" / "paragraphs.csv"
OUT = ROOT / "data" / "processed" / "paragraph_features.csv"
DICT_OUT = ROOT / "data" / "processed" / "feature_dictionary.csv"

NAMED = {"PERSON", "ORG", "GPE", "NORP", "LOC", "FAC", "EVENT",
         "WORK_OF_ART", "LAW", "PRODUCT", "LANGUAGE"}
QUANT = {"CARDINAL", "PERCENT", "MONEY", "QUANTITY", "ORDINAL", "DATE", "TIME"}
CLAUSAL = {"ccomp", "xcomp", "advcl", "acl", "relcl", "csubj", "csubjpass",
           "parataxis"}
THIRD_PERSON = {"he", "him", "his", "she", "her", "hers", "it", "its", "they",
                "them", "their", "theirs", "this", "that", "these", "those"}
LONG_SENTENCE = 30
WINDOW = 15      # words; concepts this close are treated as needing integration

CONNECTIVES = [
    # causal
    "as a result", "because of", "due to", "so that", "which means",
    "because", "therefore", "thus", "hence", "consequently", "since", "so",
    # contrastive
    "on the other hand", "in spite of", "even though", "however", "although",
    "though", "whereas", "despite", "nevertheless", "instead", "yet", "but",
    "while",
    # temporal / sequential
    "meanwhile", "finally", "afterwards", "until", "before", "after", "then",
    "later", "once", "when",
    # additive / exemplifying
    "for example", "for instance", "in addition", "as well as", "such as",
    "moreover", "furthermore", "besides", "also",
]

# name, family, direction (+1 = higher value means MORE load), description
FEATURES = [
    ("concept_density", "intrinsic", +1,
     "Distinct concepts (noun-phrase heads and named entities) per 100 words"),
    ("concept_novelty", "intrinsic", +1,
     "Distinct concepts divided by concept mentions: how much of the text "
     "introduces something new rather than returning to a known element"),
    ("entity_density", "intrinsic", +1,
     "Named entities (people, organisations, places, etc.) per 100 words"),
    ("quantity_density", "intrinsic", +1,
     "Numbers, percentages, amounts, dates and times per 100 words"),
    ("concept_interactivity", "intrinsic", +1,
     f"Mean degree of the concept co-occurrence graph, linking concepts that "
     f"occur within {WINDOW} words of each other regardless of sentence "
     f"boundaries: how many other elements each concept must be related to"),
    ("mean_sentence_length", "extraneous", +1,
     "Words per sentence (segmenting)"),
    ("long_sentence_share", "extraneous", +1,
     f"Share of sentences longer than {LONG_SENTENCE} words (segmenting)"),
    ("mean_dependency_distance", "extraneous", +1,
     "Mean linear distance between syntactically related words: how long an "
     "element must be held before it can be integrated"),
    ("embedding_depth", "extraneous", +1,
     "Mean maximum depth of the syntactic tree per sentence"),
    ("clause_density", "extraneous", +1,
     "Clauses per sentence (segmenting)"),
    ("cohesion_gap", "extraneous", +1,
     "Share of adjacent sentence pairs linked neither by a shared concept nor by "
     "a third-person pronoun: gaps the reader must bridge by inference "
     "(split attention within the text)"),
    ("connective_density", "extraneous", -1,
     "Explicit connectives (because, however, then, for example...) per 100 "
     "words; more signalling means LESS extraneous load (signalling)"),
    ("interruption_density", "extraneous", +1,
     "Appositives, parentheses and dashes per 100 words: asides interrupting "
     "the main line (coherence)"),
    ("pronoun_density", "extraneous", 0,
     "Third-person and demonstrative pronouns per 100 words. Reported but kept "
     "out of the index: pronouns both add resolution demands and avoid "
     "repetition, so their direction is not fixed by theory"),
]


def count_connectives(text: str) -> int:
    t = " " + re.sub(r"\s+", " ", text.lower()) + " "
    n = 0
    for phrase in sorted(CONNECTIVES, key=len, reverse=True):
        pattern = r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])"
        n += len(re.findall(pattern, t))
        t = re.sub(pattern, " # ", t)
    return n


def concept_mentions(span, ent_of: dict) -> list[tuple[str, int]]:
    """(concept key, token index of its head) for every concept mention."""
    out = []
    for chunk in span.noun_chunks:
        root = chunk.root
        if root.pos_ == "PRON" or root.is_stop:
            continue
        out.append((ent_of.get(root.i) or root.lemma_.lower(), root.i))
    return out


def is_personal_pronoun(t) -> bool:
    return t.lower_ in THIRD_PERSON and t.tag_ in ("PRP", "PRP$")


def features_for(doc) -> dict:
    words = [t for t in doc if not (t.is_punct or t.is_space)]
    n_words = max(len(words), 1)
    sents = [s for s in doc.sents if any(not (t.is_punct or t.is_space) for t in s)]
    n_sents = max(len(sents), 1)
    per100 = 100.0 / n_words

    ent_of = {}
    for e in doc.ents:
        for t in e:
            ent_of[t.i] = e.text.lower()

    # ---------- intrinsic ----------
    # measured over the running text, NOT per sentence, so that splitting or
    # merging sentences (a packaging change) cannot move these values
    mentions = concept_mentions(doc, ent_of)
    all_keys = {k for k, _ in mentions}

    # position of each token among words (punctuation excluded)
    pos = {t.i: j for j, t in enumerate(words)}
    placed = [(k, pos[i]) for k, i in mentions if i in pos]
    edges = set()
    for (a, pa), (b, pb) in combinations(placed, 2):
        if a != b and abs(pa - pb) <= WINDOW:
            edges.add(tuple(sorted((a, b))))
    interactivity = (2 * len(edges) / len(all_keys)) if all_keys else 0.0
    novelty = (len(all_keys) / len(mentions)) if mentions else np.nan

    sent_keys = [{k for k, _ in concept_mentions(s, ent_of)} for s in sents]
    sent_has_pron = [any(is_personal_pronoun(t) for t in s) for s in sents]

    # ---------- extraneous ----------
    lengths, dd, depth, clauses = [], [], [], []
    for s in sents:
        toks = [t for t in s if not (t.is_punct or t.is_space)]
        lengths.append(len(toks))
        dists = [abs(t.i - t.head.i) for t in toks if t.dep_ != "ROOT"]
        if dists:
            dd.append(float(np.mean(dists)))
        depth.append(max((sum(1 for _ in t.ancestors) for t in toks), default=0))
        clauses.append(1 + sum(1 for t in toks if t.dep_ in CLAUSAL))

    # a later sentence is linked to the one before if they share a concept or it
    # refers back with a third-person pronoun (almost always anaphoric)
    gaps = [0 if ((sent_keys[i] & sent_keys[i + 1]) or sent_has_pron[i + 1]) else 1
            for i in range(len(sents) - 1)]
    text = doc.text
    interruptions = (sum(1 for t in doc if t.dep_ == "appos")
                     + text.count("(")
                     + text.count("\u2014") + text.count("\u2013")
                     + len(re.findall(r"\s-\s", text)))
    pronouns = sum(
        1 for t in doc
        if is_personal_pronoun(t)
        or (t.lower_ in THIRD_PERSON and t.pos_ == "PRON" and t.tag_ == "DT"))

    return {
        "n_tokens": n_words,
        "n_sentences": n_sents,
        "n_concepts": len(all_keys),
        "n_concept_mentions": len(mentions),
        "concept_density": len(all_keys) * per100,
        "concept_novelty": novelty,
        "entity_density": sum(1 for e in doc.ents if e.label_ in NAMED) * per100,
        "quantity_density": sum(1 for e in doc.ents if e.label_ in QUANT) * per100,
        "concept_interactivity": interactivity,
        "mean_sentence_length": float(np.mean(lengths)) if lengths else np.nan,
        "long_sentence_share": float(np.mean([l > LONG_SENTENCE for l in lengths]))
        if lengths else np.nan,
        "mean_dependency_distance": float(np.mean(dd)) if dd else np.nan,
        "embedding_depth": float(np.mean(depth)) if depth else np.nan,
        "clause_density": float(np.mean(clauses)) if clauses else np.nan,
        "cohesion_gap": float(np.mean(gaps)) if gaps else np.nan,
        "connective_density": count_connectives(text) * per100,
        "interruption_density": interruptions * per100,
        "pronoun_density": pronouns * per100,
    }


def paired_check(df: pd.DataFrame, col: str) -> str:
    wide = df.pivot(index="paragraph_uid", columns="difficulty_level", values=col).dropna()
    if not {"Adv", "Ele"} <= set(wide.columns) or len(wide) < 3:
        return f"  {col:<26} (not enough pairs)"
    d = wide["Adv"] - wide["Ele"]
    sd = d.std(ddof=1)
    g = (d.mean() / sd) * (1 - 3 / (4 * len(d) - 5)) if sd > 0 else float("nan")
    from scipy import stats
    p = stats.ttest_rel(wide["Adv"], wide["Ele"]).pvalue
    star = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "ns"
    return (f"  {col:<26} Adv {wide['Adv'].mean():7.2f}   Ele {wide['Ele'].mean():7.2f}"
            f"   g={g:+.2f}  {star}")


def main() -> None:
    if not PARAS.exists():
        sys.exit(f"ERROR: missing {PARAS}\nRun clean_paragraphs.py first.")
    paras = pd.read_csv(PARAS, dtype=str)
    print(f"paragraph versions: {len(paras)}")

    nlp = spacy.load("en_core_web_sm")
    rows = []
    for rec, doc in zip(paras.to_dict("records"),
                        nlp.pipe(paras["paragraph"].tolist(), batch_size=32)):
        f = features_for(doc)
        f.update({k: rec[k] for k in ("paragraph_uid", "article_title",
                                      "paragraph_id", "difficulty_level")})
        rows.append(f)
    df = pd.DataFrame(rows)

    # composite indices: mean of z-scores within each family, signed so that
    # higher always means more load. z computed over all 324 versions, so
    # Adv-Ele differences are on one common scale.
    for fam in ("intrinsic", "extraneous"):
        cols = [(n, d) for n, f, d, _ in FEATURES if f == fam and d != 0]
        zs = []
        for name, direction in cols:
            x = df[name].astype(float)
            x = x.fillna(x.median())
            zs.append(direction * (x - x.mean()) / x.std(ddof=0))
        df[f"{fam}_index"] = np.mean(zs, axis=0)

    lead = ["paragraph_uid", "article_title", "paragraph_id", "difficulty_level",
            "n_tokens", "n_sentences", "n_concepts", "n_concept_mentions",
            "intrinsic_index", "extraneous_index"]
    df = df[lead + [c for c in df.columns if c not in lead]]
    df.to_csv(OUT, index=False)

    pd.DataFrame(FEATURES, columns=["feature", "family", "direction", "description"]) \
        .to_csv(DICT_OUT, index=False)

    missing = df[[n for n, *_ in FEATURES]].isna().sum()
    missing = missing[missing > 0]
    print(f"wrote {OUT.name} ({len(df)} rows, {len(FEATURES)} features + 2 indices)")
    print(f"wrote {DICT_OUT.name}")
    if len(missing):
        print("features with missing values (filled with the median in the indices):")
        for k, v in missing.items():
            print(f"  {k}: {v}")

    print("\nOriginal (Adv) vs professionally redesigned (Ele), paired over paragraphs")
    print("(positive g = the original carries more of this)")
    for col in ["intrinsic_index", "extraneous_index"]:
        print(paired_check(df, col))
    print("  --- content quantity (absolute)")
    for col in ["n_tokens", "n_concepts", "n_sentences"]:
        print(paired_check(df, col))
    print("  --- intrinsic features")
    for n, f, *_ in FEATURES:
        if f == "intrinsic":
            print(paired_check(df, n))
    print("  --- extraneous features")
    for n, f, *_ in FEATURES:
        if f == "extraneous":
            print(paired_check(df, n))

    r = df[["intrinsic_index", "extraneous_index"]].corr().iloc[0, 1]
    print(f"\ncorrelation between the two indices: r = {r:.2f}")
    print("\nDONE. Paste this whole output into the chat.")


if __name__ == "__main__":
    main()
