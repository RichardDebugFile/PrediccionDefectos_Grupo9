"""Paso 5: tablas de resultados y pruebas estadísticas.

Genera en results/:
  resumen_<ajuste>.csv              media y d. e. por conjunto, modelo y balanceo
  rq1_<ajuste>.csv                  MLP vs. LR y RF, sin balanceo
  rq2_<ajuste>.csv                  SMOTE vs. ninguno, CTGAN vs. ninguno y CTGAN vs. SMOTE
  ablacion_ajuste.csv               anidado vs. fijo (si existen ambos)
  resumen_rq3.csv, rq3_comparaciones.csv, rq3_degenerados.csv

Uso:
  python scripts/05_analisis.py
  python scripts/05_analisis.py --ajustes anidado_prueba_1rep --rq3 rq3_prueba_1rep
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATASETS, FOLDS_DIR, METRICS, N_SPLITS, RESULTS_DIR  # noqa: E402
from src.data import load_dataset  # noqa: E402
from src.stats import (cliffs_delta, corrected_ttest_p, delta_magnitude,  # noqa: E402
                       holm, wilcoxon_p)

SIZES = {}


def n_modules(dataset):
    if dataset not in SIZES:
        SIZES[dataset] = len(load_dataset(dataset)[1])
    return SIZES[dataset]


def read_dir(name):
    d = FOLDS_DIR / name
    parts = sorted(d.glob("*.csv")) if d.exists() else []
    return pd.concat([pd.read_csv(p) for p in parts], ignore_index=True) if parts else None


def compare(folds, pairs, family):
    """folds necesita las columnas dataset, config, rep y fold.
    pairs: lista de (dataset, config_a, config_b)."""
    rows = []
    for dataset, a, b in pairs:
        sa = folds[(folds.dataset == dataset) & (folds.config == a)].sort_values(["rep", "fold"])
        sb = folds[(folds.dataset == dataset) & (folds.config == b)].sort_values(["rep", "fold"])
        if sa.empty or sb.empty or len(sa) != len(sb):
            continue
        n = n_modules(dataset)
        n_test = n / N_SPLITS
        for metric in METRICS:
            va, vb = sa[metric].to_numpy(), sb[metric].to_numpy()
            d = cliffs_delta(va, vb)
            rows.append({
                "familia": family, "dataset": dataset, "a": a, "b": b, "metrica": metric,
                "media_a": va.mean(), "media_b": vb.mean(), "diferencia": va.mean() - vb.mean(),
                "p_wilcoxon": wilcoxon_p(va, vb),
                "p_t_corregida": corrected_ttest_p(va, vb, n - n_test, n_test),
                "delta_cliff": d, "magnitud": delta_magnitude(d),
            })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    for col in ["p_wilcoxon", "p_t_corregida"]:
        out[col + "_holm"] = out.groupby("metrica")[col].transform(lambda s: holm(s.to_numpy()))
    return out.round(4)


def supervised(ajuste):
    folds = read_dir(ajuste)
    if folds is None:
        print(f"[sin datos] results/folds/{ajuste}")
        return None
    folds["config"] = folds.model + "+" + folds.balancing
    summary = folds.groupby(["dataset", "model", "balancing"])[METRICS].agg(["mean", "std"]).round(4)
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.reset_index().to_csv(RESULTS_DIR / f"resumen_{ajuste}.csv", index=False)

    rq1 = compare(folds, [(d, "MLP+none", f"{b}+none") for d in DATASETS for b in ["LR", "RF"]], "RQ1")
    rq1.to_csv(RESULTS_DIR / f"rq1_{ajuste}.csv", index=False)
    pairs = [(d, f"{m}+{a}", f"{m}+{b}") for d in DATASETS for m in ["LR", "RF", "MLP"]
             for a, b in [("smote", "none"), ("ctgan", "none"), ("ctgan", "smote")]]
    compare(folds, pairs, "RQ2").to_csv(RESULTS_DIR / f"rq2_{ajuste}.csv", index=False)
    print(f"\n== {ajuste} ==")
    print(folds.groupby(["dataset", "model", "balancing"])[["auc", "mcc", "recall"]]
          .mean().round(3).to_string())
    return folds


def ablation(fijo, anidado):
    both = pd.concat([fijo.assign(config=fijo.config + "|fijo"),
                      anidado.assign(config=anidado.config + "|anidado")])
    pairs = [(d, f"{c}|anidado", f"{c}|fijo") for d in DATASETS for c in anidado.config.unique()]
    compare(both, pairs, "ablacion_ajuste").to_csv(RESULTS_DIR / "ablacion_ajuste.csv", index=False)


def rq3(name):
    folds = read_dir(name)
    if folds is None:
        print(f"[sin datos] results/folds/{name}")
        return
    folds["config"] = folds.method + "|" + folds.selection + "|" + folds.fraction.astype(str)
    keys = ["dataset", "method", "selection", "fraction"]
    summary = folds.groupby(keys)[METRICS].agg(["mean", "std"]).round(4)
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.reset_index().to_csv(RESULTS_DIR / "resumen_rq3.csv", index=False)
    if "n_prior_predictions" not in folds:
        folds["n_prior_predictions"] = 0
    folds["n_prior_predictions"] = folds["n_prior_predictions"].fillna(0).astype(int)
    (folds.groupby(keys, as_index=False)[["degenerado", "n_prior_predictions"]].sum()
     .to_csv(RESULTS_DIR / "rq3_degenerados.csv", index=False))

    fracs = sorted(folds.fraction[folds.method != "completo"].unique())
    pairs = []
    for d in DATASETS:
        for f in fracs:
            for m in ["parcial", "autoentrenamiento", "propagacion"]:
                pairs.append((d, f"{m}|kmeans|{f}", f"{m}|aleatoria|{f}"))
            for s in ["aleatoria", "kmeans"]:
                for m in ["autoentrenamiento", "propagacion"]:
                    pairs.append((d, f"{m}|{s}|{f}", f"parcial|{s}|{f}"))
    compare(folds, pairs, "RQ3").to_csv(RESULTS_DIR / "rq3_comparaciones.csv", index=False)
    print("\n== RQ3 (MCC medio) ==")
    print(folds.groupby(keys)["mcc"].mean().unstack("fraction").round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ajustes", nargs="+", default=["fijo", "anidado"])
    parser.add_argument("--rq3", default="rq3")
    args = parser.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 160)

    loaded = {a: supervised(a) for a in args.ajustes}
    if loaded.get("fijo") is not None and loaded.get("anidado") is not None:
        ablation(loaded["fijo"], loaded["anidado"])
    rq3(args.rq3)
    print(f"\nArchivos en {RESULTS_DIR}")
