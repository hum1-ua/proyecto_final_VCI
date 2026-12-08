import cv2
import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
from scipy.ndimage import binary_fill_holes

project_root = Path.cwd()
if not (project_root / "data/test/preprocessed").is_dir():
    project_root = project_root.parent
preprocessed_dir = project_root / "data/test/preprocessed"

with open(project_root / "best_params.json", "r", encoding="utf-8") as params_file:
    kmeans_params = json.load(params_file)["kmeans"]
k = kmeans_params["k"]
top_clusters = kmeans_params["top_clusters"]

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1)
candidates = []
for image_path in sorted(preprocessed_dir.glob("*.png")):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {image_path}")

    # Reproduce K-Means sin el posprocesado y fija la semilla para comparar muestras.
    cv2.setRNGSeed(42)
    samples = np.float32(image.reshape((-1, 1)))
    _, labels, centers = cv2.kmeans(
        samples, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    brightest_clusters = np.argsort(centers.ravel())[::-1][:top_clusters]
    raw_mask = np.where(
        np.isin(labels.reshape(image.shape), brightest_clusters), 255, 0
    ).astype(np.uint8)

    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        raw_mask, connectivity=8
    )
    small_component_count = sum(
        stats[label, cv2.CC_STAT_AREA] < 80
        for label in range(1, component_count)
    )
    filled_raw = binary_fill_holes(raw_mask > 0)
    hole_pixel_count = int(np.count_nonzero(filled_raw & (raw_mask == 0)))

    if small_component_count > 0 and hole_pixel_count > 0:
        # El producto favorece muestras que muestran claramente ambos efectos.
        score = small_component_count * hole_pixel_count
        candidates.append(
            (score, small_component_count, hole_pixel_count, image_path.name, raw_mask)
        )

if not candidates:
    raise RuntimeError(
        "No se encontro una mascara K-Means con componentes menores de 80 px y huecos interiores."
    )

_, small_component_count, hole_pixel_count, selected_filename, raw_mask = max(
    candidates, key=lambda candidate: candidate[:4]
)

# Paso 1: mascara bruta ya calculada.
raw_mask = (raw_mask > 0).astype(np.uint8) * 255

# Paso 2: apertura morfologica con elemento estructurante eliptico 3x3.
opening_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
opened_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, opening_kernel)

# Paso 3: conserva solo las componentes con area igual o superior a 80 pixeles.
component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
    opened_mask, connectivity=8
)
area_filtered_mask = np.zeros_like(opened_mask)
for label in range(1, component_count):
    if stats[label, cv2.CC_STAT_AREA] >= 80:
        area_filtered_mask[labels == label] = 255

# Paso 4: rellena los huecos interiores de las componentes conservadas.
final_mask = binary_fill_holes(area_filtered_mask > 0).astype(np.uint8) * 255

stages = [
    (raw_mask, "1. M\u00e1scara Bruta (K-Means)"),
    (opened_mask, "2. Apertura Morfol\u00f3gica (3\u00d73)"),
    (area_filtered_mask, "3. Filtrado por \u00c1rea CCL (\u2265 80 px)"),
    (final_mask, "4. Relleno Topol\u00f3gico (Final)"),
]
fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
fig.suptitle(
    f"Secuencia del posprocesado morfol\u00f3gico y topol\u00f3gico: {selected_filename}",
    fontsize=13,
)
for axis, (mask, title) in zip(axes, stages):
    axis.imshow(mask, cmap="gray", vmin=0, vmax=255)
    axis.set_title(title)
    axis.axis("off")

fig.tight_layout()
output_path = project_root / "src/plots/postprocess_steps.png"
output_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output_path, bbox_inches="tight", dpi=300)
plt.show()
print(
    f"Imagen: {selected_filename} | K-Means k={k}, top_clusters={top_clusters} | "
    f"componentes pequenas={small_component_count}, pixeles de huecos={hole_pixel_count}"
)
print(f"Figura guardada en: {output_path}")
