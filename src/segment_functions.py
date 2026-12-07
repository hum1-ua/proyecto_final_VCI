import cv2
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.cluster import MeanShift

# OTSU
def otsu_segmentation(img_gray: np.ndarray) -> np.ndarray:
    """Segmentación binaria mediante umbral automático de Otsu."""
    _, mask = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask


# WATERSHED
def watershed_segmentation(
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
def kmeans_segmentation(img_gray: np.ndarray, k: int = 3, top_clusters: int = 1) -> np.ndarray:
    """K-means. Máscara = unión de los `top_clusters` clusters más brillantes."""
    Z = np.float32(img_gray.reshape((-1, 1)))

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1)
    _, labels, centers = cv2.kmeans(Z, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

    top = np.argsort(centers.ravel())[::-1][:top_clusters]
    return np.where(np.isin(labels.reshape(img_gray.shape), top), 255, 0).astype(np.uint8)


# GMM
def gmm_segmentation(
    img_gray: np.ndarray,
    k: int = 2,
    top_clusters: int = 1,
    cov_type: str = "full",
    n_samples: int = 10000,
) -> np.ndarray:
    """GMM. Máscara = unión de los `top_clusters` componentes de mayor media."""

    rng = np.random.default_rng(0)
    pixels = img_gray.ravel()
    sample = rng.choice(pixels, size=min(n_samples, pixels.size), replace=False)

    gmm = GaussianMixture(n_components=k, covariance_type=cov_type, random_state=0)
    gmm.fit(sample.reshape(-1, 1).astype(np.float64))

    levels = np.arange(256, dtype=np.float64).reshape(-1, 1)
    top = np.argsort(gmm.means_.ravel())[::-1][:top_clusters]
    lut = np.where(np.isin(gmm.predict(levels), top), 255, 0).astype(np.uint8)
    return lut[img_gray]


# Mean Shift Clustering
def meanshift_segmentation(
    img_gray: np.ndarray,
    bandwidth: float = 30.0,
    top_clusters: int = 1,
    n_samples: int = 10000,
) -> np.ndarray:
    """Mean Shift. Máscara = unión de los `top_clusters` clusters de mayor intensidad."""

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
    return lut[img_gray]
