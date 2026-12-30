# ICEEICT 2027, paper 2312

Code and derived data for "LoadLens: Cognitive-Load-Inspired Text Indices Evaluated on Reading Comprehension and Eye Movements".

In the paper the two indices are called the content-density index (CDI) and the presentation index (PRI). In the older
scripts and files of this repository they are named `intrinsic_index` / ICL and `extraneous_index` / ECL.

| # | Run from the repository root | Produces |
|---|---|---|
| 1 | `python conference_analysis_v2.py` | `results/conference_v2/`: main results, five models, learning curves, pairwise test, fold assignments, out-of-fold predictions |
| 2 | `python iceeict2027/build_variants.py path/to/paragraphs.csv` | feature values under two parsers and other thresholds, RoBERTa embeddings (already in `iceeict2027/data/`) |
| 3 | `python iceeict2027/revision_analysis.py` | `iceeict2027/results/`: version and transformer baselines, single-feature tests, noise ceiling, robustness |
| 4 | `Rscript iceeict2027/mixed_models.R` | reading-level mixed models |
| 5 | `python iceeict2027/make_figures.py` | Figs. 2 and 3 |

Steps 1, 3, 4 and 5 need only the files in this repository. Python 3.12 or later, numpy, pandas, scikit-learn 1.8, matplotlib;
R 4.5 or later with lme4.

`data/reading_question_ids.csv` says which question each reading answered. It is derived from OneStop Eye Movements
(Berzak et al., 2025, CC BY 4.0). The paragraph texts (CC BY-SA 4.0) are not included.
