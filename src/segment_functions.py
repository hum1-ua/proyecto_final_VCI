import cv2
import numpy as np


#OTSU
def segment_otsu(img_gray: np.ndarray) -> np.ndarray:
    """Segmentación binaria mediante umbral automático de Otsu."""
    _, mask = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask


#WATERSHED
def segment_watershed(
    img_gray: np.ndarray,
    fg_percentile: float = 94.0,
    dist_ratio: float = 0.4,
) -> np.ndarray:
    # 1. Umbral alto por percentil en lugar de Otsu para evitar capturar el follaje
    thresh_val = np.percentile(img_gray, fg_percentile)
    _, thresh = cv2.threshold(img_gray, thresh_val, 255, cv2.THRESH_BINARY)

    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

    # Dilatación mínima para no expandir manchas hacia las hojas
    sure_bg = cv2.dilate(opening, kernel, iterations=1)

    # 2. Semillas interiores
    dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    if dist.max() == 0:
        return np.zeros_like(img_gray)

    _, sure_fg = cv2.threshold(dist, dist_ratio * dist.max(), 255, 0)
    sure_fg = sure_fg.astype(np.uint8)

    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    img_3ch = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(img_3ch, markers)

    return np.where(markers > 1, 255, 0).astype(np.uint8)



# TO DO: GMM, KMEANS, MEAN SHIFT CLUSTERING
# FUNCION QUE RECIBA LA IMAGEN PREPROCESADA Y DEVUELVA LA MASCARA DE PREDICCIÓN USANDO LOS HIPERPARÁMETROS ÓPTIMOS
# LUEGO ESTAS FUNCIONES SE USAN EN evaluate.py COMO UN PIPELINE COMÚN