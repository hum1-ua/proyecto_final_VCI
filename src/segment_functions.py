import cv2
import numpy as np


# OTSU
def segment_otsu(img_gray: np.ndarray) -> np.ndarray:
    """Segmentación binaria mediante umbral automático de Otsu."""
    _, mask = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask


# WATERSHED
def segment_watershed(
    img_gray: np.ndarray,
    fg_percentile: float = 94.0,
    dist_ratio: float = 0.4,
    kernel_size: int = 3,
    open_iter: int = 2,
    dilate_iter: int = 1,
) -> np.ndarray:
    """Segmenta frutos mediante umbral por percentil, transformada de distancia y Watershed."""
    thresh_val = float(np.percentile(img_gray, fg_percentile))
    _, thresh = cv2.threshold(img_gray, thresh_val, 255, cv2.THRESH_BINARY)

    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=open_iter)
    sure_bg = cv2.dilate(opening, kernel, iterations=dilate_iter)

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
# FUNCIONES QUE RECIBAN LA IMAGEN PREPROCESADA JUNTO CON PARAMETROS CLAVE Y DEVUELVA LA MASCARA BINARIA DE PREDICCIÓN 
# LUEGO ESTAS FUNCIONES SE USAN EN tune.py para determinar los hiperparametros optimos (excepto otsu) 
# y FINALMENTE en evaluate.py CON LOS PARAMETROS OPTIMOS