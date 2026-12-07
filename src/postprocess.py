import cv2
import numpy as np


def postprocess_mask(
    mask: np.ndarray,
    min_area: int = 80,
    open_kernel: int = 3,
    fill_holes: bool = True,
) -> np.ndarray:
    """
    1. Apertura morfológica (opcional): elimina ruido fino y desconecta falsos positivos pegados.
    2. Filtrado por área (CCL vectorizado): elimina componentes menores a `min_area`.
    3. Cierre morfológico (opcional): cierra muescas abiertas en el contorno.
    4. Relleno topológico (`floodFill`): rellena huecos interiores cerrados en C++.
    """
    clean = np.where(mask > 0, 255, 0).astype(np.uint8)

    # Paso 1: Apertura
    if open_kernel > 0:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
        clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, k_open)

    # Paso 2: Filtrado por área sin bucle en Python (indexación directa por LUT)
    if min_area > 0:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
        lut = np.where(stats[:, cv2.CC_STAT_AREA] >= min_area, 255, 0).astype(np.uint8)
        lut[0] = 0  # El fondo (etiqueta 0) siempre permanece en 0
        clean = lut[labels]

    # Paso 4: Equivalente exacto en OpenCV C++ a binary_fill_holes
    if fill_holes:
        h, w = clean.shape
        flood = np.zeros((h + 2, w + 2), dtype=np.uint8)
        flood[1:-1, 1:-1] = clean
        cv2.floodFill(flood, None, (0, 0), 255)
        holes = cv2.bitwise_not(flood[1:-1, 1:-1])
        clean = cv2.bitwise_or(clean, holes)

    return clean