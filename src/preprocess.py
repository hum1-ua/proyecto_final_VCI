import os
import json
import cv2 as cv
import numpy as np

TRAIN_DIR = "data/train"
TEST_DIR = "data/test"
PARAMS_PATH = "data/preprocess_params.json"


def load_preprocess_params(params_path: str = PARAMS_PATH) -> float:
    """
    Lee el archivo JSON de parametros de preprocesamiento y devuelve el umbral calibrado 
    b* (percentil 99)
    """
    with open(params_path, "r") as f:
        params = json.load(f)
    return float(params.get("b_p99_thresh"))


def preprocess_array(img_bgr: np.ndarray, b_p99_thresh: float) -> tuple[np.ndarray, bool]:
    """
    Selecciona el cana a* o b* segun el umbral de p99 calibrado y lo normaliza a [0, 255]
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
    """
    Lee la imagen de entrada y devuelve su mapa preprocesado de un solo canal
    """
    img_bgr = cv.imread(img_path, cv.IMREAD_COLOR)

    if img_bgr is None:
        raise FileNotFoundError(f"No se ha podido leer la imagen: {img_path}")
    
    processed, _ = preprocess_array(img_bgr, b_p99_thresh)
    return processed


def process_split(split_dir: str, b_p99_thresh: float) -> None:
    """
    Preprocesa todas las imagenes de la particion (tran o test) y guarda dichas imagenes
    preprocesadas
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