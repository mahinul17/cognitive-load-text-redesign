"""Recompute the 13 features under two parsers and other thresholds, and the RoBERTa paragraph embeddings.

Input : paragraphs.csv written by clean_paragraphs.py (the OneStop texts are not redistributed here)
Output: iceeict2027/data/feature_variants.csv, iceeict2027/data/roberta_mean_embeddings.npz
Needs : spacy 3.8, spacy-curated-transformers, torch<2.9, en_core_web_sm 3.8.0, en_core_web_trf 3.8.0
Run   : python iceeict2027/build_variants.py path/to/paragraphs.csv [sm_model] [trf_model]
"""
from pathlib import Path
import sys
import numpy as np, pandas as pd, spacy
sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F

D = Path(__file__).resolve().parent / "data"; D.mkdir(exist_ok=True)
args = sys.argv[1:]
P = pd.read_csv(args[0]); P["version_id"] = P.paragraph_uid + "_" + P.difficulty_level
sm = spacy.load(args[1] if len(args) > 1 else "en_core_web_sm")
trf = spacy.load(args[2] if len(args) > 2 else "en_core_web_trf")
docs_sm = list(sm.pipe(P.paragraph.tolist()))
docs_trf = list(trf.pipe(P.paragraph.tolist(), batch_size=8))
rows = []
for tag, docs, w, ls in [("sm_w15_l30", docs_sm, 15, 30), ("sm_w10_l30", docs_sm, 10, 30), ("sm_w20_l30", docs_sm, 20, 30),
                         ("sm_w15_l25", docs_sm, 15, 25), ("sm_w15_l35", docs_sm, 15, 35), ("trf_w15_l30", docs_trf, 15, 30)]:
    d = pd.DataFrame([F.features_for(x, w, ls) for x in docs])
    d.insert(0, "variant", tag); d.insert(1, "version_id", P.version_id.values); rows.append(d)
pd.concat(rows).to_csv(D / "feature_variants.csv", index=False)
X = np.stack([np.asarray(d._.trf_data.last_hidden_layer_state.dataXd).mean(0) for d in docs_trf]).astype("float32")
np.savez_compressed(D / "roberta_mean_embeddings.npz", version_id=np.array(P.version_id.tolist(), dtype="U80"), X=X)
print("saved", len(P), "versions")
