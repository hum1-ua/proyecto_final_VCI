import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

image_dir = Path("data/test/images")
mask_dir = Path("data/test/masks")
with open("data/preprocess_params.json", "r", encoding="utf-8") as params_file:
    b_p99_thresh = json.load(params_file)["b_p99_thresh"]


def select_representative_image(is_red):
    """Elige la imagen de la clase con mas componentes de manzana en su mascara."""
    candidates = []
    for image_path in sorted(image_dir.glob("img_*.png")):
        image_id = int(image_path.stem.split("_")[1])
        if (image_id >= 66) != is_red:
            continue

        mask_path = mask_dir / image_path.name
        if not mask_path.is_file():
            continue
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"No se pudo leer la mascara: {mask_path}")

        foreground = (mask > 127).astype(np.uint8)
        component_count, _, stats, _ = cv2.connectedComponentsWithStats(
            foreground, connectivity=8
        )
        min_area = max(100, int(foreground.size * 0.001))
        apple_count = sum(
            stats[label, cv2.CC_STAT_AREA] >= min_area
            for label in range(1, component_count)
        )
        candidates.append((apple_count, int(foreground.sum()), image_path.name, image_path))

    if not candidates:
        class_name = "roja" if is_red else "verde"
        raise FileNotFoundError(f"No hay imagenes y mascaras disponibles para la clase {class_name}.")

    # El numero de regiones anotadas favorece escenas con varias manzanas distinguibles.
    return max(candidates, key=lambda candidate: candidate[:3])[3]


examples = [
    ("Verde", select_representative_image(is_red=False)),
    ("Roja", select_representative_image(is_red=True)),
]
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.suptitle("Comparacion del preprocesado adaptativo por canal", fontsize=14)

for row, (class_name, image_path) in enumerate(examples):
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {image_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # Replica el suavizado y la seleccion adaptativa de canal de src/preprocess.py.
    image_lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    image_smooth = cv2.bilateralFilter(
        image_lab, d=9, sigmaColor=25, sigmaSpace=50
    )
    channel_a = image_smooth[:, :, 1]
    channel_b = image_smooth[:, :, 2]
    if np.percentile(channel_b, 99) < b_p99_thresh:
        selected_channel = channel_a
        channel_name = "a*"
    else:
        selected_channel = channel_b
        channel_name = "b*"

    processed = cv2.normalize(
        selected_channel,
        None,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
    )

    axes[row, 0].imshow(image_rgb)
    axes[row, 0].set_title(f"Ejemplo Manzana {class_name}\nImagen Original (RGB)")
    axes[row, 1].imshow(selected_channel, cmap="gray", vmin=0, vmax=255)
    axes[row, 1].set_title(
        f"Ejemplo Manzana {class_name}\nCanal seleccionado tras Filtro Bilateral ({channel_name})"
    )
    axes[row, 2].imshow(processed, cmap="gray", vmin=0, vmax=255)
    axes[row, 2].set_title(
        f"Ejemplo Manzana {class_name}\nMapa Preprocesado Final (Normalizado [0, 255])"
    )
    for axis in axes[row]:
        axis.axis("off")

    print(f"Ejemplo {class_name}: {image_path.name}, canal {channel_name}")

fig.tight_layout()
output_path = Path("plots/preprocess_comparison.png")
output_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output_path, bbox_inches="tight", dpi=300)
plt.show()
print(f"Figura guardada en: {output_path}")
