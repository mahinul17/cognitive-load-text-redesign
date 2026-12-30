"""
LoadLens features for the ICEEICT 2027 paper, with the parser and thresholds as arguments.

Feature definitions are those of compute_features.py in this repository (same code path); the only
change is that the co-occurrence window, the long-sentence limit and the spaCy pipeline can be varied
for the robustness check requested in review. Defaults reproduce data/paragraph_features.csv.
"""
from itertools import combinations
import re
import numpy as np

NAMED = {"PERSON", "ORG", "GPE", "NORP", "LOC", "FAC", "EVENT", "WORK_OF_ART", "LAW", "PRODUCT", "LANGUAGE"}
QUANT = {"CARDINAL", "PERCENT", "MONEY", "QUANTITY", "ORDINAL", "DATE", "TIME"}
CLAUSAL = {"ccomp", "xcomp", "advcl", "acl", "relcl", "csubj", "csubjpass", "parataxis"}
THIRD_PERSON = {"he", "him", "his", "she", "her", "hers", "it", "its", "they", "them", "their", "theirs",
                "this", "that", "these", "those"}
CONNECTIVES = [
    # causal
    "as a result", "because of", "due to", "so that", "which means", "because", "therefore", "thus", "hence",
    "consequently", "since", "so",
    # contrastive
    "on the other hand", "in spite of", "even though", "however", "although", "though", "whereas", "despite",
    "nevertheless", "instead", "yet", "but", "while",
    # temporal / sequential
    "meanwhile", "finally", "afterwards", "until", "before", "after", "then", "later", "once", "when",
    # additive / exemplifying
    "for example", "for instance", "in addition", "as well as", "such as", "moreover", "furthermore",
    "besides", "also",
]
CONTENT = ["concept_density", "concept_novelty", "entity_density", "quantity_density", "concept_interactivity"]
PRESENTATION = ["mean_sentence_length", "long_sentence_share", "mean_dependency_distance", "embedding_depth",
                "clause_density", "cohesion_gap", "connective_density", "interruption_density"]


def count_connectives(text):
    t = " " + re.sub(r"\s+", " ", text.lower()) + " "
    n = 0
    for phrase in sorted(CONNECTIVES, key=len, reverse=True):
        pat = r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])"
        n += len(re.findall(pat, t)); t = re.sub(pat, " # ", t)
    return n


def _mentions(span, ent_of):
    out = []
    for chunk in span.noun_chunks:
        r = chunk.root
        if r.pos_ == "PRON" or r.is_stop:
            continue
        out.append((ent_of.get(r.i) or r.lemma_.lower(), r.i))
    return out


def _is_pers(t):
    return t.lower_ in THIRD_PERSON and t.tag_ in ("PRP", "PRP$")


def features_for(doc, window=15, long_sentence=30):
    words = [t for t in doc if not (t.is_punct or t.is_space)]
    n = max(len(words), 1); per100 = 100.0 / n
    sents = [s for s in doc.sents if any(not (t.is_punct or t.is_space) for t in s)]
    ent_of = {t.i: e.text.lower() for e in doc.ents for t in e}

    ment = _mentions(doc, ent_of); keys = {k for k, _ in ment}
    pos = {t.i: j for j, t in enumerate(words)}
    placed = [(k, pos[i]) for k, i in ment if i in pos]
    edges = {tuple(sorted((a, b))) for (a, pa), (b, pb) in combinations(placed, 2)
             if a != b and abs(pa - pb) <= window}
    sk = [{k for k, _ in _mentions(s, ent_of)} for s in sents]
    pron = [any(_is_pers(t) for t in s) for s in sents]

    L, dd, dep, cl = [], [], [], []
    for s in sents:
        toks = [t for t in s if not (t.is_punct or t.is_space)]
        L.append(len(toks))
        d = [abs(t.i - t.head.i) for t in toks if t.dep_ != "ROOT"]
        if d:
            dd.append(float(np.mean(d)))
        dep.append(max((sum(1 for _ in t.ancestors) for t in toks), default=0))
        cl.append(1 + sum(1 for t in toks if t.dep_ in CLAUSAL))
    gaps = [0 if ((sk[i] & sk[i + 1]) or pron[i + 1]) else 1 for i in range(len(sents) - 1)]
    text = doc.text
    inter = (sum(1 for t in doc if t.dep_ == "appos") + text.count("(") + text.count("\u2014")
             + text.count("\u2013") + len(re.findall(r"\s-\s", text)))
    mean = lambda x: float(np.mean(x)) if len(x) else np.nan
    return dict(
        n_tokens=n, n_sentences=max(len(sents), 1), n_concepts=len(keys),
        concept_density=len(keys) * per100,
        concept_novelty=(len(keys) / len(ment)) if ment else np.nan,
        entity_density=sum(e.label_ in NAMED for e in doc.ents) * per100,
        quantity_density=sum(e.label_ in QUANT for e in doc.ents) * per100,
        concept_interactivity=(2 * len(edges) / len(keys)) if keys else 0.0,
        mean_sentence_length=mean(L), long_sentence_share=mean([x > long_sentence for x in L]),
        mean_dependency_distance=mean(dd), embedding_depth=mean(dep), clause_density=mean(cl),
        cohesion_gap=mean(gaps), connective_density=count_connectives(text) * per100,
        interruption_density=inter * per100)
