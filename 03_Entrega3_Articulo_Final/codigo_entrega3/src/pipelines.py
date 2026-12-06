"""Modelos y pipelines.

Todo el preprocesamiento y el balanceo viven dentro de un Pipeline de
imbalanced-learn. Así, en cada partición de la validación cruzada, la
transformación, el escalado y el sobremuestreo (SMOTE o CTGAN) se ajustan solo
con los datos de entrenamiento y nunca tocan la partición de prueba.
"""

from __future__ import annotations

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .config import CACHE_DIR, CTGAN_EPOCHS, INNER_SPLITS, PARAM_GRIDS, TUNING_SCORING
from .samplers import CTGANOversampler


def signed_log1p(X):
    """log(1 + x) que conserva el signo; en D'' todos los valores son >= 0."""
    X = np.asarray(X, dtype=float)
    return np.sign(X) * np.log1p(np.abs(X))


def make_model(name: str, seed: int):
    if name == "LR":
        return LogisticRegression(max_iter=2000)
    if name == "RF":
        return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1)
    if name == "MLP":
        # Sin early_stopping: en scikit-learn la parada temprana vigila la
        # exactitud de un 10 % interno, lo que con clases desbalanceadas detiene
        # el entrenamiento demasiado pronto (Entrega 2, CM1: AUC 0,60).
        return MLPClassifier(
            hidden_layer_sizes=(32,),
            activation="relu",
            solver="adam",
            alpha=1e-3,
            max_iter=1000,
            random_state=seed,
        )
    raise ValueError(f"Modelo desconocido: {name}")


def make_sampler(balancing: str, seed: int, ctgan_cuda: bool = True):
    if balancing == "none":
        return None
    if balancing == "smote":
        return SMOTE(random_state=seed)
    if balancing == "ctgan":
        return CTGANOversampler(epochs=CTGAN_EPOCHS, random_state=seed,
                                cache_dir=str(CACHE_DIR), cuda=ctgan_cuda)
    raise ValueError(f"Balanceo desconocido: {balancing}")


def make_pipeline(model: str, balancing: str, seed: int, ctgan_cuda: bool = True) -> Pipeline:
    steps = [
        ("log", FunctionTransformer(signed_log1p)),
        ("scale", StandardScaler()),
    ]
    sampler = make_sampler(balancing, seed, ctgan_cuda)
    if sampler is not None:
        steps.append(("balance", sampler))
    steps.append(("clf", make_model(model, seed)))
    return Pipeline(steps)


class TunedPipeline(ClassifierMixin, BaseEstimator):
    """Pipeline con ajuste de hiperparámetros por validación cruzada interna.

    Dentro de cada partición externa de entrenamiento se busca la mejor
    combinación de PARAM_GRIDS[model] con INNER_SPLITS particiones internas y,
    con ella, se reentrena el pipeline completo. La partición externa de prueba
    nunca participa en la búsqueda (validación cruzada anidada).

    Con CTGAN, la búsqueda interna usa SMOTE como sustituto: entrenar una GAN
    por cada combinación y partición interna multiplicaría el cómputo por ~30.
    El modelo final sí se entrena con CTGAN.
    """

    def __init__(self, model="MLP", balancing="none", seed=42, ctgan_cuda=True):
        self.model = model
        self.balancing = balancing
        self.seed = seed
        self.ctgan_cuda = ctgan_cuda

    def fit(self, X, y):
        surrogate = "smote" if self.balancing == "ctgan" else self.balancing
        search = GridSearchCV(
            make_pipeline(self.model, surrogate, self.seed),
            param_grid=PARAM_GRIDS[self.model],
            cv=StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=self.seed),
            scoring=TUNING_SCORING,
            n_jobs=1,
            refit=False,
            error_score="raise",
        )
        search.fit(X, y)
        self.best_params_ = search.best_params_
        self.pipeline_ = make_pipeline(self.model, self.balancing, self.seed, self.ctgan_cuda)
        self.pipeline_.set_params(**self.best_params_)
        self.pipeline_.fit(X, y)
        self.classes_ = self.pipeline_.classes_
        return self

    def predict(self, X):
        return self.pipeline_.predict(X)

    def predict_proba(self, X):
        return self.pipeline_.predict_proba(X)
