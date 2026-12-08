import json
import os
import cv2
import numpy as np
from sklearn.metrics import jaccard_score, precision_score, recall_score

from segment_functions import otsu_segmentation, watershed_segmentation, kmeans_segmentation, gmm_segmentation, meanshift_segmentation

TEST_DIR = "data/test"
PREPROC_SUBDIR = "preprocessed"
GT_SUBDIR = "masks"  # Cambia a "gt" o "labels" si tu carpeta se llama distinto
BEST_PARAMS_PATH = "best_params.json"
RESULTS_PATH = "results"

METHODS = {
    "otsu": otsu_segmentation,
    "watershed": watershed_segmentation,
    "kmeans": kmeans_segmentation,
    "gmm": gmm_segmentation,
    "meanshift": meanshift_segmentation,
}


def compute_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float]:
    """Calcula IoU, precisión y recall entre dos máscaras.

    Args:
        pred_mask: Máscara predicha; cualquier valor mayor que cero cuenta como
            primer plano.
        gt_mask: Máscara de referencia, interpretada con el mismo criterio.

    Returns:
        Diccionario con las métricas ``iou``, ``precision`` y ``recall``.
        Si ambas máscaras están vacías, las tres métricas valen 1.
    """
    y_pred = (pred_mask > 0).ravel()
    y_true = (gt_mask > 0).ravel()

    if not np.any(y_true) and not np.any(y_pred):
        return {"iou": 1.0, "precision": 1.0, "recall": 1.0}

    return {
        "iou": float(jaccard_score(y_true, y_pred, zero_division=0.0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0.0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0.0)),
    }


def load_test_samples(split_dir: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Carga las imágenes preprocesadas y máscaras de referencia de prueba.

    Args:
        split_dir: Directorio de la partición que contiene ``preprocessed`` y
            ``masks``.

    Returns:
        Lista ordenada de tuplas ``(nombre, imagen, máscara)`` en escala de
        grises.

    Raises:
        FileNotFoundError: Si no se puede leer la imagen o la máscara de una
            muestra.
    """
    prep_dir = os.path.join(split_dir, PREPROC_SUBDIR)
    gt_dir = os.path.join(split_dir, GT_SUBDIR)
    samples = []

    for fname in sorted(os.listdir(prep_dir)):
        if not fname.endswith(".png"):
            continue
        img = cv2.imread(os.path.join(prep_dir, fname), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(os.path.join(gt_dir, fname), cv2.IMREAD_GRAYSCALE)
        if img is None or gt is None:
            raise FileNotFoundError(f"Falta imagen o máscara GT para: {fname}")
        samples.append((fname, img, gt))

    return samples


def evaluate_all(
    samples: list[tuple[str, np.ndarray, np.ndarray]],
    best_params: dict[str, dict],
    save_masks: bool = True,
) -> dict[str, dict]:
    """Evalúa todos los métodos y resume sus métricas en las muestras recibidas.

    Args:
        samples: Muestras de prueba como tuplas ``(nombre, imagen, máscara)``.
        best_params: Parámetros optimizados por método; Otsu no requiere una
            entrada en este diccionario.
        save_masks: Si es ``True``, guarda las predicciones bajo ``results``.

    Returns:
        Diccionario por método con parámetros y medias de IoU global, IoU por
        clase, precisión y recall.

    Raises:
        KeyError: Si faltan los parámetros optimizados de algún método distinto
            de Otsu.
    """
    all_results = {}

    print("=== Resultados finales en TEST ===")
    for method_name, seg_fn in METHODS.items():
        if method_name != "otsu" and method_name not in best_params:
            raise KeyError(
                f"Faltan los parámetros de '{method_name}' en '{BEST_PARAMS_PATH}'. Ejecuta tune.py primero."
            )

        params = best_params.get(method_name, {})
        out_dir = os.path.join(RESULTS_PATH, f"pred_{method_name}")
        if save_masks:
            os.makedirs(out_dir, exist_ok=True)

        red_ious, green_ious = [], []
        all_ious, all_prec, all_rec = [], [], []

        for fname, img, gt in samples:
            pred = seg_fn(img, **params)
            if save_masks:
                cv2.imwrite(os.path.join(out_dir, fname), pred)

            m = compute_metrics(pred, gt)
            all_ious.append(m["iou"])
            all_prec.append(m["precision"])
            all_rec.append(m["recall"])

            # El identificador de archivo determina a qué clase de color se
            # atribuye la métrica de esta imagen.
            img_id = int(fname.split("_")[1].split(".")[0])
            if img_id >= 66:
                red_ious.append(m["iou"])
            else:
                green_ious.append(m["iou"])

        summary = {
            "params": params,
            "iou_red": float(np.mean(red_ious)) if red_ious else 0.0,
            "iou_green": float(np.mean(green_ious)) if green_ious else 0.0,
            "iou_global": float(np.mean(all_ious)),
            "precision": float(np.mean(all_prec)),
            "recall": float(np.mean(all_rec)),
        }
        all_results[method_name] = summary

        print(
            f"[{method_name:10s}] "
            f"IoU Rojas: {summary['iou_red']:.4f} | "
            f"IoU Verdes: {summary['iou_green']:.4f} | "
            f"IoU Global: {summary['iou_global']:.4f} | "
            f"Prec: {summary['precision']:.4f} | "
            f"Rec: {summary['recall']:.4f}"
        )

    return all_results


if __name__ == "__main__":
    with open(BEST_PARAMS_PATH, "r") as f:
        best_params = json.load(f)

    test_samples = load_test_samples(TEST_DIR)
    results = evaluate_all(test_samples, best_params, save_masks=True)

    os.makedirs(RESULTS_PATH, exist_ok=True)
    with open(os.path.join(RESULTS_PATH, "test_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nMétricas finales guardadas en '{RESULTS_PATH}'")