"""Paso 8: diagnóstico de calidad de las muestras sintéticas de CTGAN.

Para cada partición de entrenamiento (las mismas 50 del experimento) recupera de
cache/ las muestras que generó CTGAN y las compara con los módulos reales de esa
partición, ya transformados y escalados:

  dist_centro_rel  distancia entre el centro de las muestras sintéticas y el de los
                   defectuosos reales, dividida por la distancia entre los centros de
                   defectuosos y no defectuosos (0 = mismo centro; 1 = tan lejos como
                   la otra clase)
  vecino_def_ctgan % de muestras sintéticas cuyo módulo real más cercano es defectuoso
  vecino_def_smote lo mismo para las muestras de SMOTE (referencia)
  vecino_def_real  lo mismo para los defectuosos reales (excluyéndose a sí mismos)

Uso: python scripts/08_calidad_ctgan.py [--cache-dir cache]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.pipeline import make_pipeline as sk_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (CACHE_DIR, CTGAN_EPOCHS, DATASETS, N_REPEATS,  # noqa: E402
                        N_SPLITS, RESULTS_DIR, SEED)
from src.data import load_dataset  # noqa: E402
from src.pipelines import signed_log1p  # noqa: E402
from src.samplers import CTGANOversampler  # noqa: E402


def neighbor_defect_rate(Z, y, points, exclude_self=False):
    k = 2 if exclude_self else 1
    idx = NearestNeighbors(n_neighbors=k).fit(Z).kneighbors(points)[1][:, k - 1]
    return float(y[idx].mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    args = parser.parse_args()

    sampler = CTGANOversampler(epochs=CTGAN_EPOCHS, random_state=SEED)
    rows, missing = [], 0
    for name in DATASETS:
        Xdf, ys = load_dataset(name)
        cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
        for i, (tr, _) in enumerate(cv.split(Xdf, ys)):
            prep = sk_pipeline(FunctionTransformer(signed_log1p), StandardScaler())
            Z = np.asarray(prep.fit_transform(Xdf.iloc[tr]), dtype=float)
            y = np.asarray(ys.iloc[tr]).astype(int)
            path = args.cache_dir / f"{sampler._key(Z, y)}.npy"
            if not path.exists():
                missing += 1
                continue
            S = np.load(path)
            Sm = SMOTE(random_state=SEED).fit_resample(Z, y)[0][len(y):]
            c_min, c_maj = Z[y == 1].mean(0), Z[y == 0].mean(0)
            rows.append({
                "dataset": name, "particion": i,
                "dist_centro_rel": np.linalg.norm(S.mean(0) - c_min) / np.linalg.norm(c_maj - c_min),
                "vecino_def_ctgan": neighbor_defect_rate(Z, y, S),
                "vecino_def_smote": neighbor_defect_rate(Z, y, Sm),
                "vecino_def_real": neighbor_defect_rate(Z, y, Z[y == 1], exclude_self=True),
                "proporcion_def": float(y.mean()),
            })
    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "calidad_ctgan_particiones.csv", index=False)
    summary = df.groupby("dataset").mean(numeric_only=True).drop(columns="particion")
    summary.insert(0, "particiones", df.groupby("dataset").size())
    summary.round(3).to_csv(RESULTS_DIR / "calidad_ctgan.csv")
    print(summary.round(3).to_string())
    if missing:
        print(f"\nAviso: {missing} particiones sin muestras en la caché (ejecutar antes el paso 4 con CTGAN).")
