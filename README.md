# Code for "Intrinsic, not extraneous, cognitive load predicts comprehension"

Reproduces every number and figure in the paper. Python 3.11+ and R 4.x.

Data: OneStop Eye Movements, ordinary reading sub-corpus (https://osf.io/zn9sq/, CC BY 4.0),
downloaded with `pymovements` (`pm.Dataset('OneStop', path=...).download()`).

Run in this order (paths are set at the top of each script, default `C:\loadlens`):

| # | Script | Produces |
|---|---|---|
| 1 | `extract_onestop.py` | word- and reading-level measures from the 5.6 GB reading-measures file |
| 2 | `clean_paragraphs.py` | the 324 paragraph versions (162 paragraphs x original/redesigned) |
| 3 | `build_paragraph_measures.py` | paragraph-level reading measures and a sanity check |
| 4 | `compute_features.py` | the 14 load features and the ICL/ECL indices (spaCy, `en_core_web_sm`) |
| 5 | `prepare_analysis.py` | analysis-ready files, exclusions, split-half reader skill |
| 6 | `analysis.R` | all models (lme4, lmerTest); `results/analysis_report.txt` and tables |
| 7 | `make_figures.py` | Figures 2–6 and supplementary numbers |

Python packages: pandas, numpy, scipy, polars, pyarrow, spacy, matplotlib, pymovements.
R packages (installed automatically by `analysis.R`): lme4, lmerTest.
