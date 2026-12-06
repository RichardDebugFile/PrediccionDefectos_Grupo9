"""Paso 6: figuras para el artículo.

  figures/fig_<metrica>_balanceo_<ajuste>.png  métrica por conjunto y modelo, un panel por balanceo
  figures/fig_rq3_<metrica>.png                métrica frente a la fracción etiquetada, por conjunto

Uso:
  python scripts/06_figuras.py
  python scripts/06_figuras.py --ajuste anidado_prueba_1rep --rq3 rq3_prueba_1rep --metrica auc
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATASETS, FIGURES_DIR, FOLDS_DIR, MODELS  # noqa: E402

# Paleta categórica validada (orden fijo) + forma de marcador como segunda codificación
MODEL_STYLE = {
    "LR": {"color": "#2a78d6", "marker": "o", "label": "Regresión logística"},
    "RF": {"color": "#eb6834", "marker": "s", "label": "Bosque aleatorio"},
    "MLP": {"color": "#1baf7a", "marker": "^", "label": "MLP"},
}
SEMI_STYLE = {
    "parcial": {"color": "#2a78d6", "marker": "o", "label": "MLP solo etiquetados"},
    "autoentrenamiento": {"color": "#eb6834", "marker": "s", "label": "Autoentrenamiento"},
    "propagacion": {"color": "#1baf7a", "marker": "^", "label": "Propagación de etiquetas"},
}
BAL_TITLES = {"none": "Sin balanceo", "smote": "SMOTE", "ctgan": "CTGAN"}
NOMBRES = {"auc": "AUC-ROC", "mcc": "MCC", "f1": "F1", "recall": "Exhaustividad",
           "gmean": "G-mean", "precision": "Precisión"}
COMMA = FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))


def style_axes(ax):
    ax.grid(axis="y", color="#e4e3df", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def read_dir(name):
    d = FOLDS_DIR / name
    parts = sorted(d.glob("*.csv")) if d.exists() else []
    return pd.concat([pd.read_csv(p) for p in parts], ignore_index=True) if parts else None


def fig_balanceo(ajuste, metric):
    folds = read_dir(ajuste)
    if folds is None:
        print(f"[sin datos] {ajuste}")
        return
    agg = folds.groupby(["dataset", "model", "balancing"])[metric].agg(["mean", "std"])
    bals = [b for b in ["none", "smote", "ctgan"] if b in folds.balancing.unique()]
    fig, axes = plt.subplots(1, len(bals), figsize=(3.4 * len(bals), 3.0), sharey=True, squeeze=False)
    offsets = {"LR": -0.22, "RF": 0.0, "MLP": 0.22}
    for ax, bal in zip(axes[0], bals):
        for model in MODELS:
            pts = [(i + offsets[model], agg.loc[(d, model, bal)])
                   for i, d in enumerate(DATASETS) if (d, model, bal) in agg.index]
            if not pts:
                continue
            s = MODEL_STYLE[model]
            ax.errorbar([p[0] for p in pts], [p[1]["mean"] for p in pts],
                        yerr=[p[1]["std"] for p in pts], fmt=s["marker"], color=s["color"],
                        markersize=6, markeredgecolor="#fcfcfb", markeredgewidth=0.8,
                        elinewidth=1.2, capsize=0, label=s["label"])
        ax.set_title(BAL_TITLES[bal], fontsize=10)
        ax.set_xticks(range(len(DATASETS)))
        ax.set_xticklabels(DATASETS)
        style_axes(ax)
        if metric == "mcc":
            ax.axhline(0, color="#8a8986", linewidth=0.8)
    axes[0][0].set_ylabel(f"{NOMBRES[metric]} (media ± d. e.)")
    axes[0][0].yaxis.set_major_formatter(COMMA)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out = FIGURES_DIR / f"fig_{metric}_balanceo_{ajuste}.png"
    fig.savefig(out, dpi=300, facecolor="white")
    print(f"Figura: {out}")


def fig_rq3(name, metric):
    folds = read_dir(name)
    if folds is None:
        print(f"[sin datos] {name}")
        return
    mean = folds.groupby(["dataset", "method", "selection", "fraction"])[metric].mean()
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6), sharex=True, sharey=True)
    for ax, d in zip(axes.flat, DATASETS):
        if (d, "completo", "-", 1.0) in mean.index:
            ax.axhline(mean.loc[(d, "completo", "-", 1.0)], color="#52514e", linewidth=1.0,
                       linestyle=":", label="MLP con 100 % de etiquetas")
        for m, s in SEMI_STYLE.items():
            for sel, ls in [("kmeans", "-"), ("aleatoria", "--")]:
                sub = mean.loc[d, m, sel] if (d, m, sel) in mean.index.droplevel(3) else None
                if sub is None:
                    continue
                ax.plot([100 * f for f in sub.index], sub.values, ls, color=s["color"],
                        marker=s["marker"], markersize=5, linewidth=1.5,
                        label=f"{s['label']} ({'K-Means' if sel == 'kmeans' else 'aleatoria'})")
        ax.set_title(d, fontsize=10)
        ax.set_xticks([10, 20, 30])
        style_axes(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel(NOMBRES[metric])
        ax.yaxis.set_major_formatter(COMMA)
    for ax in axes[1, :]:
        ax.set_xlabel("% de módulos etiquetados")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    out = FIGURES_DIR / f"fig_rq3_{metric}.png"
    fig.savefig(out, dpi=300, facecolor="white")
    print(f"Figura: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ajuste", default="anidado")
    parser.add_argument("--rq3", default="rq3")
    parser.add_argument("--metrica", default="mcc", choices=list(NOMBRES))
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 10, "axes.edgecolor": "#8a8986",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig_balanceo(args.ajuste, args.metrica)
    fig_rq3(args.rq3, args.metrica)
