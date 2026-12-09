import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

def postprocess_mask(
    mask: np.ndarray,
    min_area: int = 80,
    open_kernel: int = 3,
    fill_holes: bool = True,
) -> np.ndarray:
    """Limpia una máscara binaria con operaciones morfológicas y topológicas.

    Aplica apertura para quitar ruido fino, elimina componentes conectados
    pequeños y, opcionalmente, rellena los huecos interiores.

    Args:
        mask: Máscara de entrada; los valores mayores que cero se consideran
            primer plano.
        min_area: Área mínima en píxeles para conservar una componente. Un valor
            menor o igual que cero desactiva este filtrado.
        open_kernel: Tamaño del elemento estructurante elíptico. Un valor menor
            o igual que cero desactiva la apertura.
        fill_holes: Indica si se deben rellenar los huecos interiores cerrados.

    Returns:
        Máscara binaria ``uint8`` con valores 0 y 255.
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

    # Paso 3: Relleno exacto de cavidades interiores cerradas
    if fill_holes:
        clean = binary_fill_holes(clean > 0).astype(np.uint8) * 255

    return clean

