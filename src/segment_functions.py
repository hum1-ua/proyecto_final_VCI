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


## KMEANS
def kmeans_segmentation(img_gray: np.ndarray, k: int = 3) -> np.ndarray:
    """Segmentación mediante K-means clustering."""
    Z = img_gray.reshape((-1, 1))
    Z = np.float32(Z)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(Z, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

    segmented_img = centers[labels.flatten()].reshape(img_gray.shape)
    segmented_img = np.uint8(segmented_img)

    # Umbral para obtener máscara binaria
    _, mask = cv2.threshold(segmented_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask


# GMM
def gmm_segmentation(img_gray: np.ndarray, k: int = 2) -> np.ndarray:
    """Segmentación mediante Gaussian Mixture Model (GMM)."""
    from sklearn.mixture import GaussianMixture

    Z = img_gray.reshape((-1, 1))
    gmm = GaussianMixture(n_components=k, covariance_type='full', random_state=0)
    gmm.fit(Z)

    labels = gmm.predict(Z)
    segmented_img = labels.reshape(img_gray.shape)

    # Umbral para obtener máscara binaria
    mask = np.where(segmented_img == segmented_img.max(), 255, 0).astype(np.uint8)
    return mask

# Mean Shift Clustering
def meanshift_segmentation(img_gray: np.ndarray, bandwidth: float = 30.0) -> np.ndarray:
    """Segmentación mediante Mean Shift clustering."""
    from sklearn.cluster import MeanShift

    Z = img_gray.reshape((-1, 1))
    ms = MeanShift(bandwidth=bandwidth)
    ms.fit(Z)

    labels = ms.labels_
    segmented_img = labels.reshape(img_gray.shape)

    # Umbral para obtener máscara binaria
    mask = np.where(segmented_img == segmented_img.max(), 255, 0).astype(np.uint8)
    return mask


# TO DO: GMM, KMEANS, MEAN SHIFT CLUSTERING
# FUNCIONES QUE RECIBAN LA IMAGEN PREPROCESADA JUNTO CON PARAMETROS CLAVE Y DEVUELVA LA MASCARA BINARIA DE PREDICCIÓN 
# LUEGO ESTAS FUNCIONES SE USAN EN tune.py para determinar los hiperparametros optimos (excepto otsu) 
# y FINALMENTE en evaluate.py CON LOS PARAMETROS OPTIMOS