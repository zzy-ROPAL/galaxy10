"""Train and evaluate the five classical models on the handcrafted features (features_v1).

Models: multinomial logistic regression, k-nearest neighbors, RBF-kernel SVM, random forest, XGBoost.

Protocol (leakage-safe, matches docs/EXPERIMENT_PLAN.md):
  * Inputs are the RAW descriptor rows (54 scalars + 1,764 HOG values, NaNs kept).
  * Each candidate is `make_model_pipeline(estimator)` = median-impute + scale + HOG PCA(64) + model,
    so imputation / scaling / PCA are refitted inside every CV training fold.
  * Hyperparameters are chosen by 5-fold stratified CV on the 12,359 training rows only,
    scoring macro F1. Validation and test rows are never used for model selection.
  * The best configuration is refitted on the full training set and scored on validation and test.
  * Class imbalance: class_weight='balanced' (LR, SVM), 'balanced_subsample' (RF),
    balanced sample weights (XGBoost). kNN has no weighting option; it is reported as is.
    `--unweighted` reruns every model without balancing (imbalance ablation).

Outputs (per model) under results/classical/<model>[_unweighted]/:
  cv_results.csv        every grid point: params, mean/std CV macro F1, fit time
  best.json             best params, CV score, timings, environment
  validation_metrics.json, test_metrics.json, *_per_class.csv, *_predictions.npz

Usage:
  python train_classical.py                         # all five models, full grids
  python train_classical.py --models svm rf --grid fast
  python train_classical.py --unweighted            # imbalance ablation
"""
import argparse
import json
import platform
import time
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from galaxy_eval import (balanced_class_weights, load_split_indices, save_csv, save_json,
                         write_run_outputs)
from galaxy_features import make_model_pipeline, positions_for_original_indices

SEED = 42


def model_specs(weighted, grid):
    """Return {name: (estimator, param_grid)}. Keys in the grid refer to the pipeline step 'model'."""
    cw = "balanced" if weighted else None
    specs = {
        # L2-regularized multinomial LR = MAP estimate with a Gaussian prior; C = 1/lambda.
        "logreg": (LogisticRegression(max_iter=3000, class_weight=cw, random_state=SEED),
                   {"C": [0.01, 0.1, 1.0, 10.0]}),
        # kNN: k controls the bias-variance trade-off; distance weighting softens ties.
        "knn": (KNeighborsClassifier(n_jobs=1),
                {"n_neighbors": [5, 15, 31, 51], "weights": ["uniform", "distance"]}),
        # Soft-margin SVM with RBF kernel: C = slack penalty, gamma = kernel width.
        # 1/118 ~ 0.0085 is the 'scale' default for standardized inputs; search around it.
        "svm": (SVC(kernel="rbf", class_weight=cw, random_state=SEED, cache_size=1000),
                {"C": [1.0, 10.0, 100.0], "gamma": [0.003, 0.01, 0.03]}),
        # Random forest = bagging + random feature subsets (variance reduction).
        "rf": (RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample" if weighted else None,
                                      random_state=SEED, n_jobs=1),
               {"max_depth": [None, 20], "min_samples_leaf": [1, 3], "max_features": ["sqrt", 0.3]}),
    }
    try:
        from xgboost import XGBClassifier
        # Gradient boosting (sequential, bias reduction; AdaBoost's gradient-based relative).
        specs["xgb"] = (XGBClassifier(objective="multi:softprob", tree_method="hist", subsample=0.8,
                                      colsample_bytree=0.8, random_state=SEED, n_jobs=1,
                                      eval_metric="mlogloss"),
                        {"n_estimators": [300, 600], "max_depth": [4, 6], "learning_rate": [0.05, 0.1]})
    except ImportError:
        print("xgboost not installed: skipping XGBoost. `pip install xgboost` to include it.")
    if grid == "fast":  # quick check of the whole pipeline; not for reported results
        specs = {k: (est, {p: v[:1] for p, v in g.items()}) for k, (est, g) in specs.items()}
        for k, (est, _) in specs.items():
            if k == "rf":
                est.set_params(n_estimators=100)
            if k == "xgb":
                est.set_params(n_estimators=50)
    if grid == "extended":
        # The 'full' search put two winners on a grid edge (svm gamma=0.003 is its lowest value,
        # logreg C=10 its highest), so the optimum may lie outside the box. Add one step beyond
        # each of those edges and re-select by the same training-only CV. Selection never sees
        # validation or test rows, so this is not test-set tuning.
        specs["svm"][1]["gamma"] = [0.001] + specs["svm"][1]["gamma"]
        specs["logreg"][1]["C"] = specs["logreg"][1]["C"] + [100.0]
    return specs


def load_raw_features(root):
    path = root / "data/processed/features_v1/raw_features.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python build_features.py` first.")
    with np.load(path, allow_pickle=False) as d:
        return d["X"].astype(np.float32), d["y"].astype(np.int64), d["original_indices"].astype(np.int64)


def env_versions():
    out = {"python": platform.python_version()}
    for p in ["numpy", "scikit-learn", "xgboost", "scipy"]:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            pass
    return out


def run_model(name, estimator, grid, X, y, original, split, out_dir, weighted, n_jobs, cv_folds):
    out_dir.mkdir(parents=True, exist_ok=True)
    pos = {s: positions_for_original_indices(original, split[s]) for s in split}
    Xtr, ytr = X[pos["train"]], y[pos["train"]]
    pipe = make_model_pipeline(estimator)
    search = GridSearchCV(pipe, {f"model__{k}": v for k, v in grid.items()}, scoring="f1_macro",
                          cv=StratifiedKFold(cv_folds, shuffle=True, random_state=SEED),
                          n_jobs=n_jobs, refit=False, return_train_score=True, verbose=1)
    fit_params = {}
    if name == "xgb" and weighted:
        fit_params["model__sample_weight"] = balanced_class_weights(ytr)[ytr]
    t0 = time.time()
    search.fit(Xtr, ytr, **fit_params)
    cv_seconds = time.time() - t0

    res = search.cv_results_
    rows = []
    for i in range(len(res["params"])):
        row = {k.replace("model__", ""): (str(v) if v is None else v) for k, v in res["params"][i].items()}
        row.update(mean_cv_macro_f1=float(res["mean_test_score"][i]), std_cv_macro_f1=float(res["std_test_score"][i]),
                   mean_train_macro_f1=float(res["mean_train_score"][i]),
                   mean_fit_seconds=float(res["mean_fit_time"][i]), rank=int(res["rank_test_score"][i]))
        rows.append(row)
    save_csv(out_dir / "cv_results.csv", sorted(rows, key=lambda r: r["rank"]))

    best_params = search.best_params_
    final = clone(pipe).set_params(**best_params)
    if name == "svm":  # Platt scaling for probabilities (only on the final refit; slower)
        final.set_params(model__probability=True)
    t0 = time.time()
    final.fit(Xtr, ytr, **fit_params)
    refit_seconds = time.time() - t0

    metrics = {}
    for s in ("validation", "test"):
        t0 = time.time()
        proba = final.predict_proba(X[pos[s]])
        infer = time.time() - t0
        metrics[s] = write_run_outputs(out_dir, s, original[pos[s]], y[pos[s]], proba)
        metrics[s]["inference_seconds"] = infer
    save_json(out_dir / "best.json", {
        "model": name, "class_weighted": weighted,
        "best_params": {k.replace("model__", ""): v for k, v in best_params.items()},
        "best_cv_macro_f1": float(search.best_score_),
        "best_cv_macro_f1_std": float(res["std_test_score"][search.best_index_]),
        "cv_folds": cv_folds, "cv_seed": SEED, "grid_size": len(rows),
        "grid_search_seconds": cv_seconds, "refit_seconds": refit_seconds,
        "validation_macro_f1": metrics["validation"]["macro_f1"], "test_macro_f1": metrics["test"]["macro_f1"],
        "test_accuracy": metrics["test"]["accuracy"],
        "test_recall_disturbed": metrics["test"]["per_class"][0]["recall"],
        "test_recall_merging": metrics["test"]["per_class"][1]["recall"],
        "environment": env_versions(),
    })
    print(f"[{name}] best {best_params}  CV macroF1={search.best_score_:.4f}  "
          f"val={metrics['validation']['macro_f1']:.4f}  test={metrics['test']['macro_f1']:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--models", nargs="+", default=["logreg", "knn", "svm", "rf", "xgb"])
    ap.add_argument("--grid", choices=["full", "fast", "extended"], default="full")
    ap.add_argument("--unweighted", action="store_true", help="disable class balancing (imbalance ablation)")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--out", type=Path, default=None, help="default: <root>/results/classical")
    a = ap.parse_args()
    root = a.root.resolve()
    out = (a.out or root / "results/classical").resolve()
    X, y, original = load_raw_features(root)
    split = load_split_indices(root)
    specs = model_specs(not a.unweighted, a.grid)
    for name in a.models:
        if name not in specs:
            print(f"skip unknown/unavailable model: {name}")
            continue
        est, grid = specs[name]
        tag = name + ("_unweighted" if a.unweighted else "")
        run_model(name, est, grid, X, y, original, split, out / tag, not a.unweighted, a.n_jobs, a.cv_folds)


if __name__ == "__main__":
    main()
