"""Paso 7: RQ3, aprendizaje con 10, 20 y 30 % de etiquetas.

Usa las mismas 50 particiones externas que los pasos anteriores. En cada
partición: selecciona los módulos a etiquetar (aleatoria o K-Means), entrena
los métodos de src/semisupervised.py y evalúa en la partición de prueba
completa. Guarda un CSV por conjunto en results/folds/rq3/.

Ejemplos:
  python scripts/07_experimento_rq3.py
  python scripts/07_experimento_rq3.py --datasets CM1 --repeats 1 --n-jobs 2
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.metrics import geometric_mean_score
from joblib import Parallel, delayed
from sklearn.metrics import (f1_score, matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.pipeline import make_pipeline as sk_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (DATASETS, FOLDS_DIR, LABEL_FRACTIONS, N_REPEATS,  # noqa: E402
                        N_SPLITS, SEED, SELECTIONS, SEMI_METHODS)
from src.data import load_dataset  # noqa: E402
from src.pipelines import signed_log1p  # noqa: E402
from src.semisupervised import fit_semi, select_labeled  # noqa: E402


def scores(model, X, y):
    proba = model.predict_proba(X)[:, 1]
    pred = model.predict(X)
    return {
        "n_prior_predictions": getattr(model, "n_prior_predictions_", 0),
        "auc": roc_auc_score(y, proba),
        "f1": f1_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "gmean": geometric_mean_score(y, pred),
    }


def run_fold(i, train, test, X, y):
    warnings.filterwarnings("ignore")
    rep, fold = i // N_SPLITS, i % N_SPLITS
    prep = sk_pipeline(FunctionTransformer(signed_log1p), StandardScaler()).fit(X[train])
    Xtr, Xte = prep.transform(X[train]), prep.transform(X[test])
    ytr, yte = y[train], y[test]
    seed = SEED + i
    rows = []
    t0 = time.time()
    model, _ = fit_semi("completo", Xtr, ytr, np.arange(len(ytr)), SEED)
    rows.append({"method": "completo", "selection": "-", "fraction": 1.0, "n_labeled": len(ytr),
                 "pos_labeled": int(ytr.sum()), "degenerado": False,
                 "fit_time": time.time() - t0, **scores(model, Xte, yte)})
    for frac in LABEL_FRACTIONS:
        n_lab = max(2, int(round(frac * len(ytr))))
        for sel in SELECTIONS:
            labeled = select_labeled(Xtr, n_lab, sel, seed)
            for method in SEMI_METHODS:
                t0 = time.time()
                model, degenerate = fit_semi(method, Xtr, ytr, labeled, SEED)
                rows.append({"method": method, "selection": sel, "fraction": frac,
                             "n_labeled": n_lab, "pos_labeled": int(ytr[labeled].sum()),
                             "degenerado": degenerate, "fit_time": time.time() - t0,
                             **scores(model, Xte, yte)})
    df = pd.DataFrame(rows)
    df.insert(0, "fold", fold)
    df.insert(0, "rep", rep)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--repeats", type=int, default=N_REPEATS)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_dir = FOLDS_DIR / ("rq3" if args.repeats == N_REPEATS else f"rq3_prueba_{args.repeats}rep")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        out = out_dir / f"{name}.csv"
        if out.exists() and not args.overwrite:
            print(f"[saltado] {out.name}", flush=True)
            continue
        Xdf, ys = load_dataset(name)
        X, y = Xdf.to_numpy(), ys.to_numpy()
        cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=args.repeats, random_state=SEED)
        t0 = time.time()
        parts = Parallel(n_jobs=args.n_jobs)(
            delayed(run_fold)(i, tr, te, X, y) for i, (tr, te) in enumerate(cv.split(X, y)))
        df = pd.concat(parts, ignore_index=True)
        df.insert(0, "dataset", name)
        temporary = out.with_suffix(".tmp")
        df.to_csv(temporary, index=False)
        temporary.replace(out)
        view = df.groupby(["method", "selection", "fraction"])["mcc"].mean().round(3)
        print(f"rq3 {name}: {time.time() - t0:.0f} s, degenerados={int(df.degenerado.sum())}\n"
              f"{view.to_string()}", flush=True)
