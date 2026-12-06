"""Configuración central del proyecto (rutas, conjuntos de datos y protocolo)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "MDP_D2"  # versión depurada D'' de NASA MDP
RESULTS_DIR = ROOT / "results"
FOLDS_DIR = RESULTS_DIR / "folds"  # un subdirectorio por experimento
FIGURES_DIR = ROOT / "figures"
CACHE_DIR = ROOT / "cache"  # muestras sintéticas de CTGAN (se reutilizan entre modelos)

# Conjuntos seleccionados en el Entregable 1 (Tabla 1)
DATASETS = ["CM1", "JM1", "KC1", "PC1", "PC3", "PC4"]

# Réplica pública de los datos de Shepperd et al. (mantenida por C. Tantithamthavorn).
# %27%27 = D'' codificado para URL.
REPLICA_URL = (
    "https://raw.githubusercontent.com/klainfo/NASADefectDataset/9a25ad697a4f3177ea541392e9ed21005d5f7aa1/"
    "CleanedData/MDP/D%27%27/{name}.arff"
)
# Archivo oficial (figshare, CC BY 4.0). Se descarga a mano y se compara con
# scripts/02_verificar_datos.py --figshare-dir <carpeta con los .arff D''>
FIGSHARE_DOI = "https://doi.org/10.6084/m9.figshare.6071675.v1"

# Conteos esperados de la versión D'': (módulos, atributos, defectuosos).
EXPECTED = {
    "CM1": (327, 37, 42),
    "JM1": (7720, 21, 1612),
    "KC1": (1162, 21, 294),
    "PC1": (679, 37, 55),
    "PC3": (1053, 37, 130),
    "PC4": (1270, 37, 176),
}

# Protocolo de evaluación: validación cruzada estratificada 10 x 5
SEED = 42
N_SPLITS = 10
N_REPEATS = 5

MODELS = ["LR", "RF", "MLP"]
BALANCING = ["none", "smote", "ctgan"]
METRICS = ["auc", "f1", "recall", "precision", "mcc", "gmean"]

# Ajuste de hiperparámetros (validación cruzada anidada, 3 particiones internas)
INNER_SPLITS = 3
TUNING_SCORING = "roc_auc"
PARAM_GRIDS = {
    "LR": {"clf__C": [0.01, 0.1, 1.0, 10.0]},
    "RF": {"clf__max_features": ["sqrt", 0.5], "clf__min_samples_leaf": [1, 5]},
    "MLP": {"clf__hidden_layer_sizes": [(16,), (32,), (64, 32)],
            "clf__alpha": [1e-4, 1e-3, 1e-2]},
}

# CTGAN (Xu et al., 2019): se entrena solo con los módulos defectuosos de cada
# partición de entrenamiento y genera los que faltan para igualar las clases.
CTGAN_EPOCHS = 300

# RQ3: escasez de etiquetas
LABEL_FRACTIONS = [0.1, 0.2, 0.3]
SELECTIONS = ["aleatoria", "kmeans"]
SEMI_METHODS = ["parcial", "autoentrenamiento", "propagacion"]
SELF_TRAINING_THRESHOLD = 0.9
