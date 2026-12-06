"""RQ3: aprendizaje con pocas etiquetas.

Escenario: de cada partición de entrenamiento solo se conoce la etiqueta de una
fracción de los módulos (10, 20 o 30 %). Los atributos de todos los módulos sí
están disponibles, por eso el escalado se ajusta con toda la partición de
entrenamiento (sin usar etiquetas ni la partición de prueba).

Selección de los módulos a etiquetar (sin conocer sus etiquetas):
  - aleatoria: muestreo aleatorio simple.
  - kmeans: K-Means con k = número de módulos a etiquetar; se etiqueta el módulo
    más cercano a cada centroide (muestras representativas).

Métodos:
  - parcial: MLP entrenado solo con los módulos etiquetados.
  - autoentrenamiento: SelfTrainingClassifier con el MLP (pseudoetiquetas con
    probabilidad >= umbral).
  - propagacion: LabelPropagation con grafo de k vecinos (Zhu y Ghahramani, 2002).
  - completo: MLP con el 100 % de las etiquetas (cota superior).
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin
from sklearn.semi_supervised import LabelPropagation, SelfTrainingClassifier

from .config import SELF_TRAINING_THRESHOLD
from .pipelines import make_model


class ConstantModel:
    """Se usa cuando las muestras etiquetadas tienen una sola clase:
    ningún clasificador puede aprender y se predice esa clase para todo."""

    def __init__(self, value: int):
        self.value = int(value)

    def predict(self, X):
        return np.full(len(X), self.value)

    def predict_proba(self, X):
        p = np.zeros((len(X), 2))
        p[:, self.value] = 1.0
        return p


class LabelPropagationWithPrior(LabelPropagation):
    """Usa la prevalencia etiquetada si ningún vecino aporta una distribución."""

    def fit(self, X, y):
        super().fit(X, y)
        known = np.asarray(y)[np.asarray(y) != -1]
        self.labeled_prior_ = np.array([(known == k).mean() for k in self.classes_])
        return self

    def predict_proba(self, X):
        with np.errstate(invalid="ignore", divide="ignore"):
            probabilities = super().predict_proba(X)
        missing = np.isnan(probabilities).all(axis=1)
        self.n_prior_predictions_ = int(missing.sum())
        probabilities[missing] = self.labeled_prior_
        return probabilities


def select_labeled(X: np.ndarray, n_labeled: int, strategy: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(X)
    if strategy == "aleatoria":
        return np.sort(rng.choice(n, size=n_labeled, replace=False))
    if strategy == "kmeans":
        km = KMeans(n_clusters=n_labeled, n_init=1, random_state=seed).fit(X)
        idx = np.unique(pairwise_distances_argmin(km.cluster_centers_, X))
        if len(idx) < n_labeled:  # dos centroides con el mismo vecino más cercano
            rest = np.setdiff1d(np.arange(n), idx)
            idx = np.concatenate([idx, rng.choice(rest, n_labeled - len(idx), replace=False)])
        return np.sort(idx)
    raise ValueError(f"Selección desconocida: {strategy}")


def fit_semi(method: str, X: np.ndarray, y: np.ndarray, labeled: np.ndarray, seed: int):
    """Devuelve (modelo ajustado, degenerado) para un método de RQ3."""
    if method == "completo":
        return make_model("MLP", seed).fit(X, y), False
    y_lab = y[labeled]
    if len(np.unique(y_lab)) < 2:
        return ConstantModel(y_lab[0]), True
    if method == "parcial":
        return make_model("MLP", seed).fit(X[labeled], y_lab), False
    y_semi = np.full(len(y), -1)
    y_semi[labeled] = y_lab
    if method == "autoentrenamiento":
        model = SelfTrainingClassifier(make_model("MLP", seed),
                                       threshold=SELF_TRAINING_THRESHOLD, max_iter=10)
        return model.fit(X, y_semi), False
    if method == "propagacion":
        model = LabelPropagationWithPrior(kernel="knn", n_neighbors=7, max_iter=2000)
        return model.fit(X, y_semi), False
    raise ValueError(f"Método desconocido: {method}")
