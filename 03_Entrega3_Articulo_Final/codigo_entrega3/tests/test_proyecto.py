"""Pruebas rápidas: datos esperados, ausencia de fuga de datos y estadística.

Uso: python -m pytest -q
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import EXPECTED, RAW_DIR  # noqa: E402
from src.data import load_arff, load_dataset, quality_report  # noqa: E402
from src.pipelines import make_pipeline, signed_log1p  # noqa: E402
from src.stats import cliffs_delta, holm  # noqa: E402

needs_data = pytest.mark.skipif(not (RAW_DIR / "CM1.arff").exists(),
                                 reason="ejecuta antes scripts/01_descargar_datos.py")


@needs_data
@pytest.mark.parametrize("name", list(EXPECTED))
def test_conteos_y_calidad(name):
    q = quality_report(load_arff(RAW_DIR / f"{name}.arff"))
    assert (q["modules"], q["features"], q["defective"]) == EXPECTED[name]
    assert q["duplicates"] == 0 and q["inconsistent_groups"] == 0
    assert q["missing"] == 0 and q["negative_values"] == 0


@needs_data
def test_escalado_se_ajusta_solo_con_entrenamiento():
    X, y = load_dataset("CM1")
    train, test = np.arange(0, 250), np.arange(250, len(X))
    pipe = make_pipeline("LR", "none", seed=0).fit(X.iloc[train], y.iloc[train])
    esperado = signed_log1p(X.iloc[train]).mean(axis=0)
    assert np.allclose(pipe.named_steps["scale"].mean_, esperado)
    assert not np.allclose(pipe.named_steps["scale"].mean_, signed_log1p(X).mean(axis=0))


@needs_data
def test_smote_no_toca_la_particion_de_prueba():
    X, y = load_dataset("CM1")
    pipe = make_pipeline("LR", "smote", seed=0).fit(X.iloc[:250], y.iloc[:250])
    # En predicción, SMOTE se omite: sale una predicción por cada módulo de prueba
    assert len(pipe.predict(X.iloc[250:])) == len(X) - 250
    # En entrenamiento sí balancea: misma cantidad de módulos por clase
    Xs = pipe.named_steps["scale"].transform(pipe.named_steps["log"].transform(X.iloc[:250]))
    _, ys = pipe.named_steps["balance"].fit_resample(Xs, y.iloc[:250])
    assert ys.sum() == (len(ys) - ys.sum())


def test_cliffs_delta_y_holm():
    assert cliffs_delta([2, 3, 4], [0, 0, 1]) == 1.0
    assert cliffs_delta([1, 2], [1, 2]) == 0.0
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


@needs_data
def test_ctgan_balancea_y_usa_cache(tmp_path):
    from src.samplers import CTGANOversampler
    X, y = load_dataset("CM1")
    Xs = signed_log1p(X.iloc[:200])
    ys = y.iloc[:200].to_numpy()
    s = CTGANOversampler(epochs=1, random_state=0, cache_dir=str(tmp_path), cuda=False)
    Xr, yr = s.fit_resample(Xs, ys)
    assert yr.sum() == len(yr) - yr.sum()
    assert np.allclose(Xr[:200], Xs)  # los datos reales no cambian
    assert len(list(tmp_path.glob("*.npy"))) == 1
    Xr2, _ = s.fit_resample(Xs, ys)  # segunda vez: misma muestra desde la caché
    assert np.allclose(Xr, Xr2)


def test_seleccion_de_etiquetas():
    from src.semisupervised import select_labeled
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    for strategy in ["aleatoria", "kmeans"]:
        idx = select_labeled(X, 30, strategy, seed=1)
        assert len(idx) == 30 and len(np.unique(idx)) == 30


def test_modelo_constante_si_una_sola_clase():
    from src.semisupervised import fit_semi
    X = np.random.default_rng(0).normal(size=(50, 3))
    y = np.zeros(50, dtype=int)
    y[:5] = 1
    model, degenerado = fit_semi("parcial", X, y, np.arange(10, 20), seed=0)
    assert degenerado and roc_auc_score(y, model.predict_proba(X)[:, 1]) == 0.5


def test_propagacion_usa_prevalencia_si_el_componente_no_tiene_etiquetas():
    from src.semisupervised import fit_semi

    X = np.r_[np.arange(8), 100 + np.arange(8)].reshape(-1, 1).astype(float)
    y = np.array([0, 0, 1] + [0] * 13)
    labeled = np.array([0, 1, 2])
    model, degenerado = fit_semi("propagacion", X, y, labeled, seed=42)
    probabilities = model.predict_proba([[0.1], [103.0]])
    assert not degenerado and model.n_prior_predictions_ == 1
    assert np.allclose(probabilities.sum(axis=1), 1)
    assert np.allclose(probabilities[1], [2 / 3, 1 / 3])
    assert model.predict([[103.0]])[0] == 0
