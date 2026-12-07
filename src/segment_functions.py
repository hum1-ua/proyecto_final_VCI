import cv2 as cv
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.cluster import MeanShift
from postprocess import postprocess_mask


# OTSU
def otsu_segmentation(img_gray: np.ndarray) -> np.ndarray:
    """Segmentacion binaria mediante umbral automatico de Otsu"""
    _, mask = cv.threshold(img_gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    clean_mask = postprocess_mask(mask)
    return clean_mask


# WATERSHED
def watershed_segmentation(
    img_gray: np.ndarray,
    fg_percentile: float = 94.0,
    dist_ratio: float = 0.4,
    kernel_size: int = 3,
    open_iter: int = 2,
    dilate_iter: int = 1,
) -> np.ndarray:
    """Segmenta frutos mediante umbral por percentil, transformada de distancia y Watershed"""
    thresh_val = float(np.percentile(img_gray, fg_percentile))
    _, thresh = cv.threshold(img_gray, thresh_val, 255, cv.THRESH_BINARY)

    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    opening = cv.morphologyEx(thresh, cv.MORPH_OPEN, kernel, iterations=open_iter)
    sure_bg = cv.dilate(opening, kernel, iterations=dilate_iter)

    dist = cv.distanceTransform(opening, cv.DIST_L2, 5)
    if dist.max() == 0:
        return np.zeros_like(img_gray)

    _, sure_fg = cv.threshold(dist, dist_ratio * dist.max(), 255, 0)
    sure_fg = sure_fg.astype(np.uint8)

    unknown = cv.subtract(sure_bg, sure_fg)
    _, markers = cv.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    img_3ch = cv.cvtColor(img_gray, cv.COLOR_GRAY2BGR)
    markers = cv.watershed(img_3ch, markers)

    mask = np.where(markers > 1, 255, 0).astype(np.uint8)
    clean_mask = postprocess_mask(mask)

    return clean_mask



# KMEANS
def kmeans_segmentation(img_gray: np.ndarray, k, top_clusters) -> np.ndarray:
    """
    Segmenta la img en escala de grises agrupando los pixeles por intensidad mediante KMeans 
    y devuelve la union de los top_clusters clusters de mayor intensidad
    """
    Z = np.float32(img_gray.reshape((-1, 1)))   # Nx1 cada muestra solo tiene un car, la intensidad

    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 100, 0.1)
    _, labels, centers = cv.kmeans(Z, k, None, criteria, 3, cv.KMEANS_PP_CENTERS)   # data, k, criteria, attemps, flags

    top = np.argsort(centers.ravel())[::-1][:top_clusters]

    # Mascara binaria con img_gray
    mask = np.where(np.isin(labels.reshape(img_gray.shape), top), 255, 0).astype(np.uint8)
    clean_mask = postprocess_mask(mask)
    return clean_mask


# GMM
def gmm_segmentation(img_gray: np.ndarray, k, top_clusters, cov_type, n_samples: int = 1000) -> np.ndarray:
    """
    Ajusta GMM de k comp a una muestra de pixeles en escala de grises y genera una mascara binaria
    uniendo los top_clusters de mayor media, es decir, el objeto mas claro que el fondo ese el fruto. 
    Para mejorar la eficiencia precalcula la clasificacion en una tabla de 256 niveles
    """
    
    rng = np.random.default_rng(0)
    pixels = img_gray.ravel()
    sample = rng.choice(pixels, size=min(n_samples, pixels.size), replace=False)

    gmm = GaussianMixture(n_components=k, covariance_type=cov_type, random_state=0)
    gmm.fit(sample.reshape(-1, 1).astype(np.float64))

    levels = np.arange(256, dtype=np.float64).reshape(-1, 1)

    top = np.argsort(gmm.means_.ravel())[::-1][:top_clusters]
    lut = np.where(np.isin(gmm.predict(levels), top), 255, 0).astype(np.uint8)
    clean_mask = postprocess_mask(lut[img_gray])
    return clean_mask


# Mean Shift Clustering
def meanshift_segmentation(img_gray: np.ndarray, bandwidth, top_clusters, n_samples: int = 1000) -> np.ndarray:
    """
    Ajusta MSC a una muestra de pixeles en escala de grises y genera una mascara binaria con los
    top_clusters de mayor intensidad, es decir, el objeto mas claro que el fondo ese el fruto.
    Si los clustests encontrados son menos que top_clusters devuelve una mascara vacia.
    Para mejorar la eficiencia precalcula la clasificacion en una tabla de 256 niveles
    """

    rng = np.random.default_rng(0)
    pixels = img_gray.ravel()
    sample = rng.choice(pixels, size=min(n_samples, pixels.size), replace=False)

    ms = MeanShift(bandwidth=bandwidth, bin_seeding=True)
    ms.fit(sample.reshape(-1, 1).astype(np.float64))

    levels = np.arange(256, dtype=np.float64).reshape(-1, 1)
    centers = ms.cluster_centers_.ravel()
    if len(centers) <= top_clusters:
        return np.zeros_like(img_gray)

    top = np.argsort(centers)[::-1][:top_clusters]
    lut = np.where(np.isin(ms.predict(levels), top), 255, 0).astype(np.uint8)
    clean_mask = postprocess_mask(lut[img_gray])
    return clean_mask
