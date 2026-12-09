import os
import json
import cv2 as cv
import numpy as np

TRAIN_DIR = "data/train"
TEST_DIR = "data/test"
PARAMS_PATH = "data/preprocess_params.json"


def load_preprocess_params(params_path: str = PARAMS_PATH) -> float:
    """Lee el umbral calibrado del canal ``b*`` desde un archivo JSON.

    Args:
        params_path: Ruta del JSON que contiene la clave ``b_p99_thresh``.

    Returns:
        Umbral ``b*`` convertido a ``float``.
    """
    with open(params_path, "r") as f:
        params = json.load(f)
    return float(params.get("b_p99_thresh"))


def preprocess_array(img_bgr: np.ndarray, b_p99_thresh: float) -> tuple[np.ndarray, bool]:
    """Suaviza una imagen, elige un canal Lab y lo normaliza para segmentación.

    La decisión entre los canales ``a*`` y ``b*`` se basa en el percentil 99 de
    ``b*`` comparado con el umbral calibrado.

    Args:
        img_bgr: Imagen de color en el orden de canales BGR de OpenCV.
        b_p99_thresh: Umbral calibrado usado para distinguir árboles rojos y
            verdes.

    Returns:
        Tupla con la imagen monocanal normalizada a ``uint8`` y un booleano que
        indica si se clasificó como árbol rojo.
    """

    img_lab = cv.cvtColor(img_bgr, cv.COLOR_BGR2LAB)
    img_smooth = cv.bilateralFilter(img_lab, d=9, sigmaColor=25, sigmaSpace=50)

    a = img_smooth[:, :, 1] 
    b = img_smooth[:, :, 2]

    is_red_tree = bool(np.percentile(b, 99) < b_p99_thresh)

    if is_red_tree:
        # Manzana roja: se aisla la cromaticidad roja en el canal a*
        out = cv.normalize(a, None, alpha=0, beta=255, norm_type=cv.NORM_MINMAX)

    else:
        # Manzana verde: se aisla la cromaticidad verde en el canal b*
        out = cv.normalize(b, None, alpha=0, beta=255, norm_type=cv.NORM_MINMAX)
    
    return out.astype(np.uint8), is_red_tree

def preprocess_image(img_path: str, b_p99_thresh: float) -> np.ndarray:
    """Lee y preprocesa una imagen guardada en disco.

    Args:
        img_path: Ruta del archivo de imagen.
        b_p99_thresh: Umbral calibrado usado por :func:`preprocess_array`.

    Returns:
        Mapa preprocesado monocanal de tipo ``uint8``.

    Raises:
        FileNotFoundError: Si OpenCV no puede leer la imagen indicada.
    """
    img_bgr = cv.imread(img_path, cv.IMREAD_COLOR)

    if img_bgr is None:
        raise FileNotFoundError(f"No se ha podido leer la imagen: {img_path}")
    
    processed, _ = preprocess_array(img_bgr, b_p99_thresh)
    return processed


def process_split(split_dir: str, b_p99_thresh: float) -> None:
    """Preprocesa las imágenes PNG de una partición y guarda sus resultados.

    Args:
        split_dir: Directorio de la partición, que contiene la carpeta
            ``images``.
        b_p99_thresh: Umbral calibrado usado para seleccionar el canal de color.

    Returns:
        ``None``. Escribe las imágenes monocanal en ``preprocessed`` e informa
        de discrepancias entre la clasificación predicha y el identificador.
    """
    in_dir = os.path.join(split_dir, "images")
    out_dir = os.path.join(split_dir, "preprocessed")
    os.makedirs(out_dir, exist_ok=True)

    errors = []
    count = 0

    for fname in sorted(os.listdir(in_dir)):
        if not fname.endswith(".png"):
            continue

        img_bgr = cv.imread(os.path.join(in_dir, fname), cv.IMREAD_COLOR)
        processed, pred_red = preprocess_array(img_bgr, b_p99_thresh)
        cv.imwrite(os.path.join(out_dir, fname), processed)
        count += 1

        img_id = int(fname.split("_")[1].split(".")[0])
        true_red = img_id >= 66
        if pred_red != true_red:
            errors.append((fname, "pred_red" if pred_red else "pred_green"))

    print(f"[{split_dir}] Imagenes procesadas: {count} | Discrepancias de canal: {len(errors)} -> {errors}")


if __name__ == "__main__":
    b_thresh = load_preprocess_params(PARAMS_PATH)
    print(f"Usando el umbral de calibrado b* (P99) = {b_thresh:.2f}\n")

    process_split(TRAIN_DIR, b_thresh)
    process_split(TEST_DIR, b_thresh)