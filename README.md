# Is endometriosis detection limited by the algorithm or by the data?

Final project, Machine Learning. We train the same family of classifiers
(Logistic Regression, SVM, Random Forest, a Decision Tree reference, and two
ensembles: soft voting and stacking) on two very different endometriosis
datasets and compare what they can and cannot learn.

| Dataset | Source | Samples | Features | Label |
|---|---|---|---|---|
| Endometrial gene expression | NCBI GEO **GSE51981** (Tamaresis et al., *Endocrinology* 2014) | 148 women | ~54k microarray probes (HG-U133 Plus 2.0) | endometriosis vs no endometriosis (normal or other pelvic pathology) |
| Clinical symptom table | Kaggle "Endometriosis Dataset" | 10,000 rows | 6 (Age, BMI, pain level, menstrual irregularity, hormone abnormality, infertility) | Diagnosis 0/1 |

All models are trained from scratch with scikit-learn; no pre-trained models are used.

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.13 and scikit-learn 1.9. Any Python ≥ 3.10 with scikit-learn ≥ 1.4 should work.

## 2. Get the data (not included in the repo)

Put the files in `data/`:

| File | Where to get it |
|---|---|
| `GSE51981_series_matrix.txt.gz` | https://ftp.ncbi.nlm.nih.gov/geo/series/GSE51nnn/GSE51981/matrix/GSE51981_series_matrix.txt.gz |
| `GPL570.annot.gz` *(optional, adds gene symbols)* | https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL570/annot/GPL570.annot.gz |
| `structured_endometriosis_data.csv` | Kaggle → search "Endometriosis Dataset" (10,000 rows, columns listed above) |

## 3. Reproduce every result

```bash
python run_experiments.py \
    --gene    data/GSE51981_series_matrix.txt.gz \
    --annot   data/GPL570.annot.gz \
    --symptom data/structured_endometriosis_data.csv
```

Runtime is roughly 15–20 minutes on a 2-core laptop. All randomness is seeded (`SEED = 42`
in `src/models.py`), so reruns give the same numbers. Use `--quick` for a 5-minute
smoke test with one CV repeat; its numbers are less precise and are **not** the ones reported.
You can also run a single dataset by passing only `--gene` or only `--symptom`.

Outputs:
* `results/*.csv|json`: every number shown on the slides
* `figures/*.png`: every plot shown on the slides

## 4. Code layout

```
src/data.py         loaders: GEO series-matrix parser, label/phase extraction, Kaggle CSV
src/models.py       pipelines + hyper-parameter grids for each algorithm
src/evaluate.py     nested CV, soft-voting & stacking ensembles, metrics, corrected t-test
run_experiments.py  all experiments and figures
tests/make_fake_data.py  writes FAKE files in the same format (pipeline testing only)
```

## 5. Methods in one paragraph

**Evaluation** is nested cross-validation. The outer loop (5-fold × 3 repeats for genes,
5-fold × 2 repeats for symptoms) estimates performance. The inner 5-fold (3-fold for
symptoms) `GridSearchCV` picks hyper-parameters by AUC. **Gene preprocessing** sits inside the
pipeline so it is re-fit on each training fold: keep the 5,000 most variable probes →
standardise → ANOVA-F `SelectKBest` (k tuned in {50, 200, 1000}) → classifier.
**Ensembles** are rebuilt inside every outer fold from the tuned base models (LogReg, SVM, RF).
*Soft voting* averages their probabilities. *Stacking* trains a logistic-regression
meta-learner on inner out-of-fold base predictions. Models are compared with the
Nadeau–Bengio corrected resampled t-test.

| Experiment | Output |
|---|---|
| Main comparison, 6 models × 2 datasets | `*_summary.csv`, `*_roc.png`, `*_metrics.png`, `*_confusion.png`, `comparison_auc.png` |
| Statistical tests vs best model | `*_ttests.csv` |
| Ensemble diversity (prediction correlation) | `*_diversity.png/json` |
| PCA: disease vs menstrual-cycle phase | `gene_pca.png`, `gene_pca_eta2.csv` |
| Number of genes needed (k sweep) | `gene_k_sweep.png/csv` |
| Data-leakage demonstration | `gene_leakage.png/csv` |
| Permutation test (100 shuffles) | `gene_permutation.png/json` |
| Subgroups: cycle phase, normal vs other-pathology controls | `gene_subgroup_auc.csv`, `gene_scores_by_group.png` |
| Most stable biomarker genes | `gene_top_genes.png/csv` |
| Symptom EDA, univariate AUC, correlations | `symptom_eda.png`, `symptom_corr.png`, `symptom_univariate_auc.csv` |
| Feature engineering (polynomial terms) | `symptom_feature_engineering.csv` |
| Permutation feature importance | `symptom_importance.png/csv` |
| Learning curves, both datasets | `learning_curves.png`, `*_learning_curve.csv` |
| Regularisation sensitivity (C) | `validation_curve_C.png/csv` |

## 6. Sanity check without the real data

```bash
python tests/make_fake_data.py tests/fake
python run_experiments.py --gene tests/fake/GSE51981_series_matrix.txt.gz \
    --annot tests/fake/GPL570.annot.gz --symptom tests/fake/structured_endometriosis_data.csv --quick
```
