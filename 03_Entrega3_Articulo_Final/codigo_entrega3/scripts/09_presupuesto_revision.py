"""Evalúa los modelos anidados con el mismo porcentaje de módulos revisados."""

import argparse
import ast
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import BALANCING, DATASETS, FOLDS_DIR, MODELS, N_REPEATS, N_SPLITS, RESULTS_DIR, SEED
from src.data import load_dataset
from src.pipelines import make_pipeline


def defects_in_budget(scores, labels, budget):
    """Cuenta defectos esperados cuando varias puntuaciones empatan en el corte."""
    cutoff = np.partition(scores, len(scores) - budget)[len(scores) - budget]
    ahead = scores > cutoff
    tied = scores == cutoff
    tied_fraction = (budget - ahead.sum()) / tied.sum()
    return float(labels[ahead].sum() + tied_fraction * labels[tied].sum())


def evaluate_fold(X, y, train, test, row, fraction):
    estimator = make_pipeline(row["model"], row["balancing"], SEED, ctgan_cuda=False)
    estimator.set_params(**{
        name: value if value == "sqrt" else ast.literal_eval(value)
        for name, value in json.loads(row["best_params"]).items()
    })
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(X.iloc[train], y.iloc[train])
    pred = estimator.predict_proba(X.iloc[test])[:, 1]
    labels = y.iloc[test].to_numpy()
    n_reviewed = math.ceil(fraction * len(test))
    detected = defects_in_budget(pred, labels, n_reviewed)
    auc = roc_auc_score(labels, pred)
    return {
        **{key: row[key] for key in ("dataset", "model", "balancing", "rep", "fold")},
        "n_test": len(test),
        "n_defects": int(labels.sum()),
        "n_reviewed": n_reviewed,
        "recall_at_budget": detected / labels.sum(),
        "precision_at_budget": detected / n_reviewed,
        "average_precision": average_precision_score(labels, pred),
        "auc": auc,
        "auc_delta_vs_anidado": auc - row["auc"],
        "mlp_iterations": estimator.named_steps["clf"].n_iter_ if row["model"] == "MLP" else None,
        "convergence_warning": any(issubclass(w.category, ConvergenceWarning) for w in caught),
    }


def run_dataset(dataset, fraction, parallel):
    X, y = load_dataset(dataset)
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    folds = {divmod(i, N_SPLITS): split for i, split in enumerate(cv.split(X, y))}
    rows = []
    for model in MODELS:
        for balancing in BALANCING:
            src = FOLDS_DIR / "anidado" / f"{dataset}_{model}_{balancing}.csv"
            df = pd.read_csv(src)
            if len(df) != len(folds) or set(zip(df.rep, df.fold)) != set(folds):
                raise ValueError(f"Particiones externas incompletas o repetidas en {src}")
            rows.extend(df.to_dict("records"))
    return pd.DataFrame(parallel(
        delayed(evaluate_fold)(X, y, *folds[row["rep"], row["fold"]], row, fraction)
        for row in rows
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()

    folder = FOLDS_DIR / "presupuesto_revision"
    folder.mkdir(parents=True, exist_ok=True)
    outputs = []
    with Parallel(n_jobs=args.n_jobs) as parallel:
        for dataset in args.datasets:
            path = folder / f"{dataset}.csv"
            if path.exists():
                df = pd.read_csv(path)
                expected = {(model, balancing, rep, fold) for model in MODELS for balancing in BALANCING
                            for rep in range(N_REPEATS) for fold in range(N_SPLITS)}
                observed = set(zip(df.model, df.balancing, df.rep, df.fold))
                if len(df) != len(expected) or observed != expected or set(df.dataset) != {dataset}:
                    raise ValueError(f"Resultado parcial o inconsistente en {path}")
            else:
                df = run_dataset(dataset, 0.10, parallel)
                temporary = path.with_suffix(".tmp")
                df.to_csv(temporary, index=False)
                temporary.replace(path)
            outputs.append(df)
            print(f"{dataset}: {len(df)} evaluaciones de presupuesto de revisión", flush=True)

    summary = (pd.concat(outputs).groupby(["dataset", "model", "balancing"], as_index=False)
               .agg(recall_at_budget=("recall_at_budget", "mean"),
                    precision_at_budget=("precision_at_budget", "mean"),
                    average_precision=("average_precision", "mean"),
                    auc=("auc", "mean"),
                    max_abs_auc_delta=("auc_delta_vs_anidado", lambda col: col.abs().max()),
                    convergence_warnings=("convergence_warning", "sum")))
    filename = "presupuesto_revision_10pct.csv" if set(args.datasets) == set(DATASETS) else (
        "presupuesto_revision_10pct_" + "_".join(args.datasets) + ".csv"
    )
    summary.to_csv(RESULTS_DIR / filename, index=False)
