# Segmentación de manzanas

Proyecto de visión por computador para segmentar manzanas en imágenes y comparar varios métodos clásicos de procesamiento y agrupamiento. Las predicciones se evalúan frente a las máscaras de referencia, tanto en el conjunto completo de prueba como por clase de color.

## Métodos

- **Otsu**: umbralización global automática.
- **Watershed**: segmentación por regiones a partir de marcadores y transformada de distancia.
- **K-means**: agrupamiento de intensidades; selecciona los grupos más claros.
- **Gaussian Mixture Model (GMM)**: agrupamiento probabilístico de intensidades.
- **Mean Shift**: agrupamiento de intensidades mediante estimación de densidad.

Las máscaras se limpian con operaciones morfológicas, eliminación de componentes pequeños y relleno de huecos.

## Datos y preprocesamiento

Los scripts esperan las imágenes PNG y sus máscaras con nombres coincidentes en:

```text
data/
  images/
  masks/
```

La división estratificada se basa en los identificadores de los archivos: `img_000.png` a `img_065.png` pertenecen a la clase verde y los identificadores desde `img_066.png` a la roja. El preprocesamiento suaviza la imagen en el espacio de color Lab, selecciona el canal `a*` o `b*` según el color y normaliza el resultado a escala de grises. El umbral de clasificación se lee de `data/preprocess_params.json`.

## Instalación

Se recomienda Python 3.10 o posterior. Desde la raíz del repositorio, instala las dependencias:

```bash
python -m pip install -r requirements.txt
```

## Ejecución

Ejecuta los comandos desde la raíz del repositorio y en este orden:

```bash
python src/split_dataset.py
python src/preprocess.py
python src/tune.py
python src/evaluate.py
```

1. `split_dataset.py` crea una división estratificada reproducible de entrenamiento y prueba (70/30, semilla 42) en `data/train` y `data/test`.
2. `preprocess.py` genera las imágenes monocromas en `preprocessed/` dentro de cada división.
3. `tune.py` busca los mejores parámetros de Watershed, K-means, GMM y Mean Shift usando el IoU medio del conjunto de entrenamiento. Guarda los parámetros en `best_params.json`.
4. `evaluate.py` evalúa los cinco métodos sobre el conjunto de prueba y guarda las máscaras predichas y las métricas en `results/`.

**Aviso:** volver a ejecutar `split_dataset.py` elimina y reconstruye `data/train` y `data/test`. Si se han guardado cambios propios en esas carpetas, respáldalos antes de ejecutar el script.

## Resultados

`results/test_results.json` contiene, para cada método:

- IoU medio global y separado para manzanas rojas y verdes.
- Precisión y recall medios.
- Los parámetros usados durante la segmentación.

Las máscaras predichas se guardan en `results/pred_<metodo>/`. El cálculo trata los valores mayores que cero como primer plano.

## Estructura del proyecto

```text
best_params.json             Parámetros de segmentación optimizados
data/
  images/                    Imágenes de entrada
  masks/                     Máscaras de referencia
  train/                     División de entrenamiento y datos preprocesados
  test/                      División de prueba y datos preprocesados
  preprocess_params.json     Umbral usado en el preprocesamiento
src/
  split_dataset.py           División reproducible del conjunto de datos
  preprocess.py              Preprocesamiento de imágenes
  segment_functions.py       Implementación de los métodos de segmentación
  postprocess.py             Limpieza de máscaras
  tune.py                    Búsqueda de hiperparámetros
  evaluate.py                Evaluación y guardado de resultados
results/                     Métricas y máscaras predichas
tests/                       Notebooks de pruebas y exploración
```