# Segmentación de manzanas mediante métodos clásicos de Visión por Computador

Proyecto de visión por computador para segmentar manzanas en imágenes aéreas y comparar métodos clásicos de procesamiento de imágenes. El flujo prepara y divide el conjunto de datos, preprocesa las imágenes, ajusta los parámetros sobre entrenamiento y evalúa las segmentaciones frente a máscaras de referencia.

## Contenido

- [Objetivo y métodos](#objetivo-y-métodos)
- [Datos](#datos)
- [Requisitos e instalación](#requisitos-e-instalación)
- [Ejecución](#ejecución)
- [Resultados y métricas](#resultados-y-métricas)
- [Estructura del repositorio](#estructura-del-repositorio)

## Objetivo y métodos

El objetivo es obtener una máscara binaria por imagen, con el objeto segmentado en blanco y el fondo en negro. Los cinco métodos evaluados son:

| Método | Descripción |
| --- | --- |
| Otsu | Calcula un umbral global automáticamente. |
| Watershed | Usa umbralización, transformada de distancia y marcadores para separar regiones. |
| K-means | Agrupa los píxeles por intensidad y conserva los grupos de mayor intensidad. |
| GMM | Ajusta una mezcla de gaussianas a las intensidades y selecciona sus componentes más claros. |
| Mean Shift | Agrupa intensidades mediante estimación de densidad y selecciona los grupos más claros. |

Después de la segmentación se limpian las máscaras mediante apertura morfológica, eliminación de componentes pequeños y relleno de huecos.

## Datos

Los scripts usan rutas relativas a la raíz del repositorio. La entrada esperada es un conjunto de imágenes y máscaras PNG con el mismo nombre:

```text
data/
  images/
    img_000.png
    ...
  masks/
    img_000.png
    ...
```

El repositorio contiene 100 imágenes y 100 máscaras en estas carpetas. La clase se obtiene del identificador del archivo: los índices inferiores a 66 se consideran verdes y los índices desde 66, rojos. La división estratificada reservada para evaluación contiene 70 imágenes de entrenamiento y 30 de prueba, manteniendo la proporción entre clases.

También existe `dataset_manzanas/`, pero los scripts actuales leen `data/images/` y `data/masks/`. Si se quiere usar otro conjunto de datos, hay que copiarlo a la estructura esperada o modificar las rutas de los scripts.

### Preprocesamiento

El script convierte cada imagen BGR al espacio Lab, aplica un filtro bilateral y usa el percentil 99 del canal `b*` para clasificar el color. El umbral actual se encuentra en `data/preprocess_params.json` (`b_p99_thresh: 190.0`). Para imágenes clasificadas como rojas se normaliza el canal `a*`; para las verdes, el canal `b*`. El resultado es una imagen monocromática de 8 bits para los algoritmos de segmentación.

## Requisitos e instalación

Se recomienda Python 3.10 o posterior. Las dependencias del proyecto están enumeradas en `requirements.txt`.

En Windows, desde la raíz del repositorio:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

En macOS o Linux, la activación del entorno virtual se realiza con:

```bash
source .venv/bin/activate
```

## Ejecución

Los nombres actuales de los scripts llevan prefijos numéricos. Ejecuta los comandos desde la raíz del repositorio y en el orden indicado:

```bash
python src/01-split_dataset.py
python src/02-preprocess.py
python src/03-tune.py
python src/04-evaluate.py
```

1. **División (`01-split_dataset.py`)**: separa las imágenes de `data/images/` y sus máscaras en `data/train/` y `data/test/`. Usa una proporción de prueba del 30 % y una semilla de 42.
2. **Preprocesamiento (`02-preprocess.py`)**: procesa las imágenes de ambas particiones y guarda los resultados en sus subcarpetas `preprocessed/`. Informa de discrepancias entre la clase inferida por color y la indicada por el identificador del archivo.
3. **Ajuste (`03-tune.py`)**: busca los parámetros que maximizan el IoU medio en entrenamiento para Watershed, K-means, GMM y Mean Shift. Guarda los parámetros seleccionados en `best_params.json`. Otsu no requiere ajuste.
4. **Evaluación (`04-evaluate.py`)**: aplica los cinco métodos a `data/test/`, guarda las máscaras predichas bajo `results/pred_<metodo>/` y escribe el resumen en `results/test_results.json`.

**Importante:** al ejecutarse, `01-split_dataset.py` elimina y vuelve a crear `data/train/` y `data/test/`. Haz una copia de cualquier contenido propio en esas carpetas antes de repetir la división. Si los archivos de entrenamiento, prueba y preprocesamiento ya existen y no se quiere regenerar la división, se puede empezar por `02-preprocess.py`.

## Resultados y métricas

`results/test_results.json` guarda para cada método:

- `iou_global`: media del IoU por imagen en el conjunto de prueba.
- `iou_red` y `iou_green`: medias del IoU por imagen para cada clase, asignada según el identificador del archivo.
- `precision` y `recall`: medias de estas métricas por imagen.
- `params`: parámetros usados por el método (`{}` para Otsu).

Las máscaras se comparan como binarias: todo píxel mayor que cero se considera primer plano. Si la predicción y la referencia están vacías, las tres métricas de esa imagen valen 1.

### Resultados guardados actualmente

La siguiente tabla resume los valores que ya están guardados en `results/test_results.json`. Al volver a ejecutar el ajuste y la evaluación, los resultados pueden cambiar.

| Método | IoU rojas | IoU verdes | IoU global | Precisión | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Otsu | 0.0371 | 0.0918 | 0.0736 | 0.0739 | 0.9656 |
| Watershed | 0.1785 | 0.4555 | 0.3632 | 0.6621 | 0.5231 |
| K-means | 0.3038 | 0.4764 | 0.4189 | 0.7451 | 0.5399 |
| GMM | 0.1560 | 0.4350 | 0.3420 | 0.7193 | 0.5208 |
| Mean Shift | 0.1147 | 0.4426 | 0.3333 | 0.5711 | 0.5297 |

En esta ejecución almacenada, K-means obtiene el IoU global más alto. Estos valores describen únicamente los artefactos actuales del repositorio; no son una garantía sobre otras divisiones o conjuntos de datos.

## Estructura del repositorio

```text
.
├── data/
│   ├── images/                  Imágenes originales usadas por los scripts
│   ├── masks/                   Máscaras de referencia
│   ├── preprocess_params.json   Umbral de clasificación por color
│   ├── train/                   Partición de entrenamiento
│   └── test/                    Partición de prueba
├── dataset_manzanas/            Otra copia del conjunto de datos
├── results/
│   ├── pred_<metodo>/           Máscaras predichas por método
│   ├── best_params.json         Diccionario de parámetros optimizados
│   └── test_results.json        Métricas de evaluación
├── src/
│   ├── 01-split_dataset.py      División estratificada
│   ├── 02-preprocess.py         Preprocesamiento
│   ├── 03-tune.py               Búsqueda de parámetros
│   ├── 04-evaluate.py           Evaluación
│   ├── segment_functions.py     Algoritmos de segmentación
│   └── postprocess.py           Limpieza de máscaras
├── tests/                       Notebooks de pruebas y exploración
├── requirements.txt             Dependencias de Python
├── memoria_v2.docx              Memoria del proyecto
└── proyecto-VC1.pdf             Documento PDF del proyecto
```

Los notebooks de `tests/` son material de experimentación; no constituyen una suite automatizada que se ejecute con los comandos anteriores.
