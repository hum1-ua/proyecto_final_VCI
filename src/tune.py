import json
import os
import cv2
import numpy as np
from sklearn.metrics import jaccard_score
from sklearn.model_selection import ParameterGrid

from segment_functions import segment_watershed
# Cuando tu compañera añada los otros métodos, impórtalos aquí:
# from segment_functions import segment_kmeans, segment_gmm, segment_meanshift

TRAIN_DIR = "data/train"
PREPROC_SUBDIR = "preprocessed"
GT_SUBDIR = "masks"  # Cambia a "gt" o "labels" si tu carpeta se llama distinto
BEST_PARAMS_PATH = "best_params.json"

SEARCH_SPACES = {
    "watershed": {
        "func": segment_watershed,
        "grid": {
            "fg_percentile": [90.0, 92.0, 94.0, 96.0],
            "dist_ratio": [0.3, 0.4, 0.5],
            "kernel_size": [3, 5],
            "open_iter": [1, 2, 3],
            "dilate_iter": [1, 2, 3],
        },
    },
    # Descomenta cada bloque cuando importes su función arriba:
    # "kmeans": {
    #     "func": segment_kmeans,
    #     "grid": {
    #         "k": [2, 3, 4],
    #         "top_clusters": [1, 2],
    #     },
    # },
    # "gmm": {
    #     "func": segment_gmm,
    #     "grid": {
    #         "k": [2, 3, 4],
    #         "cov_type": ["full", "tied"],
    #         "top_clusters": [1, 2],
    #     },
    # },
    # "meanshift": {
    #     "func": segment_meanshift,
    #     "grid": {
    #         "bandwidth": [15.0, 25.0, 35.0],
    #         "min_intensity": [180.0, 200.0, 220.0],
    #     },
    # },
}


def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    y_pred = (pred_mask > 0).ravel()
    y_true = (gt_mask > 0).ravel()
    if not np.any(y_true) and not np.any(y_pred):
        return 1.0
    return float(jaccard_score(y_true, y_pred, zero_division=0.0))


def load_train_samples(split_dir: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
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


def tune_all(samples: list[tuple[str, np.ndarray, np.ndarray]]) -> dict[str, dict]:
    best_results = {}

    for method_name, cfg in SEARCH_SPACES.items():
        seg_fn = cfg["func"]
        print(f"\n=== Optimizando {method_name.upper()} ===")
        best_iou = -1.0
        best_params = None

        for params in ParameterGrid(cfg["grid"]):
            if "k" in params and "top_clusters" in params and params["top_clusters"] >= params["k"]:
                continue

            ious = [compute_iou(seg_fn(img, **params), gt) for _, img, gt in samples]
            mean_iou = float(np.mean(ious))
            print(f"  {params} -> IoU Train: {mean_iou:.4f}")

            if mean_iou > best_iou:
                best_iou = mean_iou
                best_params = dict(params)

        if best_params is not None:
            best_results[method_name] = best_params
            print(f"--> Mejor {method_name}: {best_params} (IoU={best_iou:.4f})")

    return best_results


if __name__ == "__main__":
    train_samples = load_train_samples(TRAIN_DIR)
    best_params = tune_all(train_samples)

    with open(BEST_PARAMS_PATH, "w") as f:
        json.dump(best_params, f, indent=2)

    print(f"\nParámetros óptimos guardados en '{BEST_PARAMS_PATH}'")