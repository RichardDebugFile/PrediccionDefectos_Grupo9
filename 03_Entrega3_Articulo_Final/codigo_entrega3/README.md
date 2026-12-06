# Predicción de defectos de software bajo desbalance de clases y escasez de etiquetas - Entrega 3

Proyecto semestral de ISWZ3402 Inteligencia Artificial II (UDLA) - Grupo 9:
Enzo Cortez, Ricardo Hidalgo y Sebastián Panchi.

Código experimental completo del artículo final. Parte del proyecto de la
Entrega 2 y agrega el ajuste de hiperparámetros, el sobremuestreo con CTGAN y
los experimentos con pocas etiquetas (RQ3).

## Preguntas de investigación y experimentos

| Pregunta | Experimento | Script |
|---|---|---|
| RQ1 | MLP vs. regresión logística (LR) y bosque aleatorio (RF), con ajuste anidado | `04_experimento_supervisado.py --ajuste anidado` |
| RQ2 | Sin balanceo vs. SMOTE vs. CTGAN, para cada modelo | `04_experimento_supervisado.py` |
| Ablación | Hiperparámetros fijos (Entrega 2) vs. ajuste anidado | `04_experimento_supervisado.py --ajuste fijo` |
| RQ3 | 10, 20 y 30 % de etiquetas; selección aleatoria vs. K-Means; MLP solo con etiquetados, autoentrenamiento y propagación de etiquetas | `07_experimento_rq3.py` |
| Diagnóstico de revisión | Comparación bajo el mismo presupuesto de revisión y registro de convergencia | `09_presupuesto_revision.py` |

## Estado

- `results/folds/fijo/` contiene las 54 configuraciones con hiperparámetros
  fijos, incluidas las tres estrategias de balanceo.
- `results/folds/anidado/` contiene las 54 configuraciones, con 50
  particiones por configuración.
- `results/folds/rq3/` contiene los seis conjuntos, con 19 condiciones por
  partición y 5.700 evaluaciones en total.
- El diagnóstico de revisión incluye las 2.700 particiones del ajuste anidado.
  Los reajustes reprodujeron el AUC original de cada partición, con una
  diferencia absoluta máxima inferior a 1e-9.

## Resultados principales

Los promedios de esta sección dan el mismo peso a cada uno de los seis conjuntos.

- **RQ1, ajuste anidado sin balanceo.** El MLP obtuvo el mayor AUC en CM1,
  PC1 y PC3. El AUC general fue 0,8035 para el MLP, 0,8045 para el bosque
  aleatorio y 0,7956 para la regresión logística. Ninguna de las doce
  comparaciones de AUC del MLP frente a las líneas base fue significativa con
  la prueba t corregida y Holm. El MLP obtuvo el mayor MCC medio en esta
  condición (0,3121).
- **RQ2, regla de clasificación predeterminada.** Regresión logística con
  SMOTE logró la mayor exhaustividad media (70,53 %) y el mayor MCC medio
  (0,3367). SMOTE aumentó la exhaustividad en las 18 comparaciones contra
  el mismo modelo sin balanceo. Doce diferencias fueron significativas.
- **Presupuesto de revisión común.** Al revisar el 10 % de cada partición,
  redondeado hacia arriba, el MLP sin balanceo registró la mayor exhaustividad
  media (36,43 %) y la mayor precisión promedio (AP, 0,4938) entre las nueve
  configuraciones. El bosque aleatorio sin balanceo obtuvo 34,90 % de
  exhaustividad y regresión logística con SMOTE, 33,48 %. Esta comparación
  de promedios es descriptiva.
- **Convergencia.** Se registraron advertencias en 133 de los 900 reajustes
  del MLP. En PC3, sin balanceo, fueron 45 de 50.
- **RQ3.** Con el 30 % de las etiquetas y selección K-Means, el MLP con
  autoentrenamiento obtuvo un AUC medio de 0,7642. El MLP supervisado con
  el 100 % de las etiquetas obtuvo 0,7942. La propagación usó la prevalencia
  etiquetada para 103 predicciones con vecinos sin distribución.

Las tablas están en [results/](results/) y las gráficas en [figures/](figures/).

## Instalación

Requiere Python 3.10 o superior.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

CTGAN usa PyTorch. Funciona en CPU; para usar la GPU, instalen antes la versión de
PyTorch con CUDA siguiendo https://pytorch.org/get-started/locally/ (las tarjetas
RTX serie 50 necesitan una versión compilada para CUDA 12.8 o superior). Si hay GPU,
CTGAN la usa automáticamente; con `--cpu` se fuerza la CPU.

## Ejecución

Desde la carpeta raíz del proyecto:

```bash
python scripts/01_descargar_datos.py
python scripts/02_verificar_datos.py
python scripts/03_eda.py

# Resultados finales (largos: conviene dejarlos corriendo de noche)
python scripts/04_experimento_supervisado.py --ajuste fijo --balancing ctgan
python scripts/04_experimento_supervisado.py --ajuste anidado
python scripts/07_experimento_rq3.py

python scripts/05_analisis.py
python scripts/06_figuras.py
python scripts/06_figuras.py --metrica auc
python scripts/08_calidad_ctgan.py
python scripts/09_presupuesto_revision.py
python -m pytest -q
```

Cada experimento guarda un CSV por configuración (o por conjunto en RQ3) y salta
lo que ya existe: si se corta, basta con volver a lanzarlo. `--n-jobs` fija los
núcleos (por defecto, todos).

El diagnóstico de revisión se ejecuta después del ajuste anidado. Reajusta cada
modelo con los hiperparámetros ya seleccionados dentro de su partición de
entrenamiento y ordena los módulos de prueba por la puntuación de defecto.
El presupuesto es el 10 % de cada partición de prueba, redondeado hacia arriba.
Con empates en el corte reporta el número esperado de defectos bajo selección
uniforme entre los empatados. Guarda exhaustividad, precisión, AP, AUC, el
cambio de AUC respecto al CSV original y advertencias de convergencia.

**Tiempo de cómputo.** En la nube de prueba (2 núcleos), el ajuste anidado de las
9 configuraciones de CM1 con una sola repetición tardó unos 6 minutos y RQ3 sobre
CM1 con una repetición, poco más de 1 minuto. JM1 tiene unas 24 veces más módulos
y concentra la mayor parte del tiempo. Para probar rápido: `--datasets CM1 --repeats 1`
(guarda en carpetas `*_prueba_*`, separadas de los resultados finales); luego
`python scripts/05_analisis.py --ajustes anidado_prueba_1rep --rq3 rq3_prueba_1rep`.

## Estructura

```
src/
  config.py         rutas, conjuntos, protocolo, grillas de hiperparámetros, parámetros de CTGAN y RQ3
  data.py           descarga, lectura .arff y control de calidad
  pipelines.py      preprocesamiento + balanceo + modelo; TunedPipeline (ajuste anidado)
  samplers.py       sobremuestreo con CTGAN compatible con imbalanced-learn
  semisupervised.py selección de módulos a etiquetar y métodos de RQ3
  metrics.py        AUC, F1, exhaustividad, precisión, MCC y G-mean
  stats.py          Wilcoxon, prueba t corregida, delta de Cliff y Holm
scripts/            pasos 01 a 07
tests/              pruebas con pytest
results/folds/      métricas por partición: fijo/, anidado/, rq3/
cache/              muestras sintéticas de CTGAN (se puede borrar)
```

## Decisiones metodológicas

Además de las de la Entrega 2 (datos D'', pipeline sin fuga de datos, particiones
pareadas, Wilcoxon + prueba t corregida, delta de Cliff y Holm):

- **Ajuste anidado.** Dentro de cada partición externa de entrenamiento se elige la
  mejor combinación de hiperparámetros con 3 particiones internas, usando AUC-ROC
  (no depende del umbral y es más estable en particiones pequeñas). Se ajustan los
  tres modelos, no solo el MLP, para que la comparación sea justa. Grillas en
  `src/config.py`. Los hiperparámetros elegidos en cada partición quedan en la
  columna `best_params`.
- **CTGAN.** Se entrena solo con los módulos defectuosos de la partición de
  entrenamiento (ya transformados y escalados) y genera los que faltan para igualar
  las clases. Las muestras se guardan en `cache/` y LR, RF y MLP usan las mismas en
  cada partición. En el ajuste anidado, la búsqueda interna usa SMOTE como sustituto
  de CTGAN (entrenar una GAN por cada combinación multiplicaría el cómputo por ~30);
  el modelo final sí se entrena con CTGAN. La opción `--reusar-ajuste-smote`
  recupera los hiperparámetros de la búsqueda ya ejecutada en las mismas
  particiones, con los mismos datos, versiones y grilla. El CSV marca esas
  corridas en `tuning_reused_from`. Su `fit_time` mide el reajuste con CTGAN,
  sin contabilizar de nuevo la búsqueda compartida.
- **RQ3.** Los módulos a etiquetar se eligen sin conocer su etiqueta (aleatoria o el
  más cercano a cada centroide de K-Means con k = número de etiquetas). Si los
  elegidos son todos de una clase, ningún modelo puede aprender: se predice esa clase
  (AUC = 0,5) y se marca `degenerado = True`; se reporta como hallazgo. El MLP de RQ3
  usa la configuración fija para aislar el efecto de las etiquetas.
  En propagación de etiquetas, si un módulo de prueba solo tiene vecinos con
  distribución nula, se usa la prevalencia de las etiquetas conocidas del
  entrenamiento. El CSV registra cuántos módulos requirieron esa estimación en
  `n_prior_predictions`.

## Hallazgo sobre los datos

La descarga usa el mismo commit de la réplica que la Entrega 2. Se comprobaron
las huellas SHA-256 de los seis ARFF locales contra esa entrega antes de
reanudar los experimentos.

D'' conserva 7 módulos de PC4 con `LOC_TOTAL = 0` pero `NUMBER_OF_LINES` entre 1 y
38 (Petrić et al., 2016). Se mantienen; decidir si se eliminan y declararlo.
