"""Baseline imputation benchmark and fold-specific partition generation."""

import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from .config import SEED
from .data import load_raw
from .missingness import benchmark_mask
from .imputation import fit_mode, apply_mode, baseline_apply_knn

def baseline_imputation(raw_csv=None):
    X, y = load_raw(raw_csv)
    X = X.replace("?", np.nan).reset_index(drop=True)
    y = y.reset_index(drop=True).rename("poisonous")
    print(f"{len(X):,} rows, {X.shape[1]} predictors")
    print(X.isna().sum())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(cv.split(X_train, y_train))

    rng = np.random.default_rng(SEED)
    rows = []

    for fold, (fit_idx, val_idx) in enumerate(folds, start=1):
        print(f"Running fold {fold}/{len(folds)}", flush=True)

        # hide extra values in both parts
        reference, _ = benchmark_mask(X_train.iloc[fit_idx], rng)
        truth = X_train.iloc[val_idx]
        validation, mask = benchmark_mask(truth, rng)

        # imputers learn from the fitting part only
        mode = apply_mode(fit_mode(reference), validation)
        knn = baseline_apply_knn(reference, validation)

        for method, imputed in {"Mode": mode, "KNN": knn}.items():
            correct = (imputed.eq(truth) & mask).sum()
            rows.append(pd.DataFrame({"Fold": fold, "Method": method,
                                      "Correct": correct, "Masked": mask.sum()})
                        .rename_axis("Feature").reset_index())

    scores = pd.concat(rows)
    fold_scores = scores.groupby(["Fold", "Method"])[["Correct", "Masked"]].sum()
    fold_scores["Accuracy"] = fold_scores["Correct"] / fold_scores["Masked"]
    fold_scores.reset_index().to_csv("imputation_cv_metrics.csv", index=False)
    print(fold_scores["Accuracy"].unstack().round(4))
    print(fold_scores["Accuracy"].groupby("Method").mean())
    if not Path("imputed_datasets.zip").exists():
        out = Path("imputed_dataset")
        out.mkdir(exist_ok=True)

        # impute with both methods using the training part only, then save with the label first
        def export(train, test, prefix, test_name):
            mode_model = fit_mode(train)
            sets = {
                "mode": (apply_mode(mode_model, train), apply_mode(mode_model, test)),
                "knn": (baseline_apply_knn(train, train), baseline_apply_knn(train, test)),
            }
            for method, (tr, te) in sets.items():
                for split, data in [("train", tr), (test_name, te)]:
                    assert not data.isna().any().any(), f"missing values in {prefix}_{method}_{split}"
                    pd.concat([y.loc[data.index], data], axis=1).to_csv(
                        out / f"{prefix}_{method}_{split}.csv", index=False)

        # one pair of files per CV fold, then the final train/test pair
        for fold, (fit_idx, val_idx) in enumerate(folds, start=1):
            export(X_train.iloc[fit_idx], X_train.iloc[val_idx], f"fold_{fold}", "test")
        export(X_train, X_test, "final", "test")

        shutil.make_archive("imputed_datasets", "zip", out)
