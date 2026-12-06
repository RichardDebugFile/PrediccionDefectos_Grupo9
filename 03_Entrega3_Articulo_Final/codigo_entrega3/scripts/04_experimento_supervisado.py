"""Paso 4: RQ1 (MLP vs. líneas base) y RQ2 (sin balanceo, SMOTE y CTGAN).

Dos modos de ajuste:
  --ajuste fijo      hiperparámetros fijos (los de la Entrega 2); sirve de ablación
  --ajuste anidado   búsqueda de hiperparámetros con validación cruzada interna

Validación cruzada estratificada 10 x 5 con las mismas particiones para todas
las configuraciones. Guarda un CSV por configuración en results/folds/<ajuste>/
y salta las que ya existen, así que se puede interrumpir y retomar.

Ejemplos:
  python scripts/04_experimento_supervisado.py --ajuste anidado
  python scripts/04_experimento_supervisado.py --ajuste fijo --balancing ctgan
  python scripts/04_experimento_supervisado.py --ajuste anidado --datasets CM1 --repeats 1
"""

import argparse
import ast
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (BALANCING, DATASETS, FOLDS_DIR, MODELS, N_REPEATS,  # noqa: E402
                        N_SPLITS, RESULTS_DIR, SEED)
from src.data import load_dataset  # noqa: E402
from src.metrics import SCORING  # noqa: E402
from src.pipelines import TunedPipeline, make_pipeline  # noqa: E402


def split_signature(index):
    return hashlib.sha256(np.asarray(index, dtype=np.int64).tobytes()).hexdigest()


def read_smote_tuning(path, name, model, cv, X, y):
    df = pd.read_csv(path).set_index(["rep", "fold"])
    indices = list(cv.split(X, y))
    expected = {divmod(i, N_SPLITS) for i in range(len(indices))}
    if (len(df) != len(expected) or set(df.index) != expected
            or set(df.dataset) != {name} or set(df.model) != {model}
            or set(df.balancing) != {"smote"} or set(df.ajuste) != {"anidado"}):
        raise ValueError(f"El ajuste de SMOTE no coincide con la corrida CTGAN: {path}")
    parameters = {}
    for i, (train, _) in enumerate(indices):
        saved = json.loads(df.loc[divmod(i, N_SPLITS), "best_params"])
        parameters[split_signature(X.index[train])] = {
            k: v if v == "sqrt" else ast.literal_eval(v) for k, v in saved.items()
        }
    return parameters


class TunedWithSavedSmote(TunedPipeline):
    """Reajusta con CTGAN después de reutilizar la búsqueda interna SMOTE."""

    def __init__(self, model, seed, ctgan_cuda, params_by_split):
        super().__init__(model=model, balancing="ctgan", seed=seed, ctgan_cuda=ctgan_cuda)
        self.params_by_split = params_by_split

    def fit(self, X, y):
        self.best_params_ = self.params_by_split[split_signature(X.index)]
        self.pipeline_ = make_pipeline(self.model, self.balancing, self.seed, self.ctgan_cuda)
        self.pipeline_.set_params(**self.best_params_).fit(X, y)
        self.classes_ = self.pipeline_.classes_
        return self


def run_config(name, X, y, model, balancing, ajuste, n_jobs, repeats, cuda,
               reuse_smote_from=None):
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=repeats, random_state=SEED)
    if reuse_smote_from is not None:
        params = read_smote_tuning(reuse_smote_from, name, model, cv, X, y)
        est = TunedWithSavedSmote(model, SEED, cuda, params)
    elif ajuste == "anidado":
        est = TunedPipeline(model=model, balancing=balancing, seed=SEED, ctgan_cuda=cuda)
    else:
        est = make_pipeline(model, balancing, SEED, ctgan_cuda=cuda)
    res = cross_validate(est, X, y, cv=cv, scoring=SCORING, n_jobs=n_jobs,
                         error_score="raise", return_estimator=(ajuste == "anidado"))
    n = len(res["fit_time"])
    df = pd.DataFrame({
        "dataset": name, "model": model, "balancing": balancing, "ajuste": ajuste,
        "rep": [i // N_SPLITS for i in range(n)],
        "fold": [i % N_SPLITS for i in range(n)],
        "fit_time": res["fit_time"],
    })
    for metric in SCORING:
        df[metric] = res[f"test_{metric}"]
    if ajuste == "anidado":
        df["best_params"] = [json.dumps({k: str(v) for k, v in e.best_params_.items()})
                             for e in res["estimator"]]
    if reuse_smote_from is not None:
        df["tuning_reused_from"] = reuse_smote_from.name
    return df


def save_run_info():
    import imblearn
    import numpy
    import scipy
    import sklearn
    info = {"python": platform.python_version(), "numpy": numpy.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__, "imbalanced-learn": imblearn.__version__,
            "seed": SEED, "cv": f"RepeatedStratifiedKFold({N_SPLITS} x {N_REPEATS})"}
    try:
        import ctgan
        import torch
        info.update({"ctgan": ctgan.__version__, "torch": torch.__version__,
                     "cuda_disponible": torch.cuda.is_available()})
    except ImportError:
        pass
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ajuste", choices=["fijo", "anidado"], default="anidado")
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--balancing", nargs="+", default=BALANCING)
    parser.add_argument("--n-jobs", type=int, default=-1, help="núcleos para la validación cruzada")
    parser.add_argument("--repeats", type=int, default=N_REPEATS,
                        help="repeticiones (5 en los resultados finales; menos solo para pruebas)")
    parser.add_argument("--cpu", action="store_true", help="entrena CTGAN en CPU aunque haya GPU")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--reusar-ajuste-smote", action="store_true",
                        help="CTGAN reutiliza la búsqueda anidada SMOTE de la misma corrida")
    args = parser.parse_args()

    out_dir = FOLDS_DIR / args.ajuste if args.repeats == N_REPEATS else \
        FOLDS_DIR / f"{args.ajuste}_prueba_{args.repeats}rep"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_run_info()
    for name in args.datasets:
        X, y = load_dataset(name)
        for model in args.models:
            for balancing in args.balancing:
                out = out_dir / f"{name}_{model}_{balancing}.csv"
                if out.exists() and not args.overwrite:
                    print(f"[saltado] {out.name}", flush=True)
                    continue
                t0 = time.time()
                smote = out_dir / f"{name}_{model}_smote.csv"
                reuse = smote if (args.reusar_ajuste_smote and args.ajuste == "anidado"
                                  and balancing == "ctgan" and smote.exists()) else None
                df = run_config(name, X, y, model, balancing, args.ajuste,
                                args.n_jobs, args.repeats, not args.cpu,
                                reuse_smote_from=reuse)
                temporary = out.with_suffix(".tmp")
                df.to_csv(temporary, index=False)
                temporary.replace(out)
                print(f"{args.ajuste:7s} {name:4s} {model:3s} {balancing:5s}  "
                      f"AUC={df.auc.mean():.3f}  MCC={df.mcc.mean():.3f}  "
                      f"recall={df.recall.mean():.3f}  ({time.time() - t0:.0f} s)", flush=True)
