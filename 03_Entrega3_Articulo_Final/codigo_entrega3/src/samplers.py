"""Sobremuestreo generativo con CTGAN, compatible con los Pipeline de imbalanced-learn.

CTGAN (Xu et al., 2019) es una GAN condicional para datos tabulares
(Goodfellow et al., 2014). Aquí se entrena solo con los módulos defectuosos de
la partición de entrenamiento y genera los módulos sintéticos necesarios para
igualar ambas clases. Igual que SMOTE, se ejecuta solo durante el ajuste
(fit_resample), nunca sobre la partición de prueba.

Las muestras generadas se guardan en caché por huella de los datos de entrada,
de modo que LR, RF y MLP reutilizan las mismas muestras sintéticas en cada
partición (comparación justa y tres veces menos entrenamientos de la GAN).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator


class CTGANOversampler(BaseEstimator):
    def __init__(self, epochs=300, random_state=None, cache_dir=None, cuda=True, n_threads=1):
        self.epochs = epochs
        self.random_state = random_state
        self.cache_dir = cache_dir
        self.cuda = cuda
        self.n_threads = n_threads

    def _key(self, X, y) -> str:
        h = hashlib.sha1()
        h.update(np.ascontiguousarray(X).tobytes())
        h.update(np.ascontiguousarray(y).tobytes())
        h.update(f"{self.epochs}|{self.random_state}".encode())
        return h.hexdigest()

    def _generate(self, X_min: np.ndarray, n_new: int) -> np.ndarray:
        import torch
        from ctgan import CTGAN

        torch.set_num_threads(self.n_threads)
        cols = [f"x{i}" for i in range(X_min.shape[1])]
        # batch_size debe ser múltiplo de pac (10)
        batch = 100 if len(X_min) < 500 else 500
        gan = CTGAN(epochs=self.epochs, batch_size=batch, cuda=self.cuda, verbose=False)
        if self.random_state is not None:
            gan.set_random_state(self.random_state)
        gan.fit(pd.DataFrame(X_min, columns=cols))
        return gan.sample(n_new)[cols].to_numpy(dtype=float)

    def fit_resample(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        n_new = int((y == 0).sum() - (y == 1).sum())
        if n_new <= 0:
            return X, y
        synth = None
        path = None
        if self.cache_dir is not None:
            path = Path(self.cache_dir) / f"{self._key(X, y)}.npy"
            if path.exists():
                synth = np.load(path)
        if synth is None:
            synth = self._generate(X[y == 1], n_new)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, synth)
        return np.vstack([X, synth]), np.concatenate([y, np.ones(len(synth), dtype=int)])
