# Mushroom classification under missing data

**ML in Biology & Medicine - group course project**  
Yash Kashyap, Joyce Xie, Shiyin Wang

This study examines how categorical missing-data imputation affects mushroom edibility classification, and how predictive performance changes when additional values are randomly removed. The repository reorganizes the original consolidated Python/R appendix into separate modules while retaining its mushroom-specific experimental design.

## Research questions

- How accurately do mode and categorical k-nearest-neighbor (KNN) imputation reconstruct masked observations?
- How do imputation choice and classifier choice affect predictive performance?
- How robust are the six model–imputation configurations to additional missingness?
- How much predictive information is captured by odor and spore-print color alone?

## Experimental design

| Component | Specification |
| --- | --- |
| Dataset | UCI Mushroom (dataset 73), 8,124 observations and 22 categorical predictors |
| Partitioning | Stratified 80:20 train/test split; 5 stratified folds on the training set; seed 42 |
| Imputation | Most frequent category and categorical KNN (k = 20) |
| Classifiers | Decision tree (rpart), random forest (ranger, 300 trees), L1-regularized logistic regression (glmnet) |
| Model selection | Maximum mean five-fold validation ROC-AUC |
| Additional missingness | 10%, 20%, 30% of observed values, independently masked per column; seeds 42–44 |
| Robustness | 3 models × 2 imputations × 3 rates × 3 seeds × 5 folds = 270 evaluations, using baseline-selected hyperparameters |
| Metrics | Accuracy, ROC-AUC, sensitivity, specificity, confusion counts; exact binomial intervals for selected held-out metrics |
| Interpretation | Feature importance, LASSO coefficients, two-feature lookup classifiers, multiple correspondence analysis |

The held-out test partition is reserved for a separate final evaluation. The robustness study masks both training and validation inputs, rather than simulating inference-only missingness. The 0% additional-missingness baseline may still contain naturally missing values before imputation.

## Repository structure

```text
mushroom_analysis.py       # Stage-based command-line entry point
mushroom_study/
  config.py                # Original fixed experimental parameters
  data.py                  # UCI loading and partition extraction
  missingness.py           # Random masking
  imputation.py           # Mode and categorical KNN implementations
  baseline.py             # Imputation benchmark and partition generation
  robustness.py           # Shared robustness input generation
  features.py             # Reduced features, MCA, heatmap
  evaluation.py           # Held-out exact confidence intervals
  r_runner.py             # Python-to-R execution
r/
  tree_models.R           # Shared preparation, metrics, tree/forest tuning
  robustness_models.R     # Tree/forest robustness analysis
  group_comparison.R      # Paired model comparison
  group_analysis.R        # LASSO, combined robustness, interpretation
  run.R                   # R stage entry point
  install_packages.R      # R dependency installation
tests/                     # Small synthetic-data smoke tests
results/                   # Reserved for verified summary results
```

## Run locally

Requires Python 3.10+ and R. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
Rscript r/install_packages.R
```

Preserve the original 24-file partition archive if available. To use it:

```bash
python mushroom_analysis.py --stage baseline --workdir mushroom_results --archive /path/to/imputed_datasets.zip
python mushroom_analysis.py --stage robustness --workdir mushroom_results
python mushroom_analysis.py --stage features --workdir mushroom_results
```

The robustness stage also needs access to the original raw dataset (fetched via `ucimlrepo` by default). Alternatively, add `--raw-csv /path/to/raw.csv` to the relevant commands. The CSV must preserve the original feature names and row order and include the `poisonous` target.

If the archive is unavailable, regenerate it with `--stage imputation`, followed by the commands above without `--archive`. `--stage all` runs imputation, baseline modeling, robustness and feature analysis in one command, but **not** held-out evaluation. The full run can be computationally intensive.

After model settings and analyses are locked, run the optional final stage:

```bash
python mushroom_analysis.py --stage final --workdir mushroom_results
```

Do not use held-out results to choose or retune a model. Final evaluation reports all six prespecified configurations; if highlighting a winner, use the validation-based selection.

## Testing

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The tests cover masking, imputation behavior, partition archive validation and confidence-interval counts on synthetic data. The CI workflow runs these tests and checks R syntax. They do not establish numerical equivalence of the full experiment.

## Results and limitations

No original results tables, figures or partition archive accompany this source-only refactor. Add verified outputs in `results/` after reproducing the analysis. In particular:

- The supplied code fixes KNN at k = 20; the original k = 1–20 optimization is not included.
- The standardized LASSO implementation is included, but the earlier teammate implementation is unavailable.
- Tuning-fold scores are descriptive, not an independent estimate of generalization. The separately held-out test set is intended for final evaluation.
- The study uses one relatively separable dataset and simulated MCAR missingness; it does not establish robustness on other datasets or systematic missingness mechanisms.
- The original baseline and robustness KNN implementations are preserved separately; exact parity is not established across all edge cases (including tied distances and empty neighbor sets).
- Dependencies specify compatibility ranges, not the original pinned environment. The complete Python/R workflow must be rerun and compared with original outputs before making equivalence claims.
- This is an educational dataset study, not a tool for deciding whether a real mushroom is safe to eat.

## Attribution and Publication

This repository is based on a group final project for Machine Learning in Biology and Medicine at NYU. My primary contribution was the implementation, hyperparameter tuning, and evaluation of tree-based classification models.

I subsequently worked on consolidating the group's computational appendix into a unified Python–R workflow and restructuring it into a modular repository The original analytical contributions remain attributed to their respective authors.

Data source: [UCI Machine Learning Repository — Mushroom](https://archive.ics.uci.edu/dataset/73/mushroom). Confirm the dataset's reuse terms and obtain the necessary group and course permissions before publishing the repository or adding a code license. No new license is asserted in this draft.
