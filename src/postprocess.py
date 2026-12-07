import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

def postprocess_mask(
    mask: np.ndarray,
    min_area: int = 80,
    open_kernel: int = 3,
    fill_holes: bool = True,
) -> np.ndarray:
    """
    1. Apertura morfológica (opcional): elimina ruido fino y desconecta falsos positivos pegados.
    2. Filtrado por área (CCL): elimina componentes conectadas menores a `min_area` (falsos positivos).
    3. Cierre morfológico (opcional): cierra muescas abiertas en el contorno antes del relleno.
    4. Relleno topológico (`binary_fill_holes`): rellena cualquier hueco interior cerrado sin ensanchar bordes.
    """
    clean = (mask > 0).astype(np.uint8) * 255

    # Paso 1: Apertura para romper conexiones finas y quitar ruido puntual
    if open_kernel > 0:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
        clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, k_open)

    # Paso 2: Eliminar falsos positivos pequeños mediante Connected Component Labeling
    if min_area > 0:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
        filtered = np.zeros_like(clean)
        for label_id in range(1, num_labels):
            if stats[label_id, cv2.CC_STAT_AREA] >= min_area:
                filtered[labels == label_id] = 255
        clean = filtered

    # Paso 4: Relleno exacto de cavidades interiores cerradas
    if fill_holes:
        clean = binary_fill_holes(clean > 0).astype(np.uint8) * 255

    return clean

