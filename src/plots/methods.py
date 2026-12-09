import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import jaccard_score

project_root = os.getcwd()
if not os.path.isdir(os.path.join(project_root, "data", "test", "images")):
    project_root = os.path.dirname(project_root)

original_dir = os.path.join(project_root, "data", "test", "images")
gt_dir = os.path.join(project_root, "data", "test", "masks")
method_dirs = {
    "Otsu": os.path.join(project_root, "results", "pred_otsu"),
    "Watershed": os.path.join(project_root, "results", "pred_watershed"),
    "K-Means": os.path.join(project_root, "results", "pred_kmeans"),
    "GMM": os.path.join(project_root, "results", "pred_gmm"),
    "Mean Shift": os.path.join(project_root, "results", "pred_meanshift"),
}
method_order = ["Otsu", "Watershed", "K-Means", "GMM", "Mean Shift"]
samples = []

for filename in sorted(os.listdir(original_dir)):
    if not filename.lower().endswith(".png"):
        continue
    image_id = int(filename.split("_")[1].split(".")[0])
    image_bgr = cv2.imread(os.path.join(original_dir, filename), cv2.IMREAD_COLOR)
    gt = cv2.imread(os.path.join(gt_dir, filename), cv2.IMREAD_GRAYSCALE)
    if image_bgr is None or gt is None:
        raise FileNotFoundError(f"Falta la imagen original o la mascara GT: {filename}")

    gt_binary = gt > 0
    predictions = {}
    ious = {}
    foreground_ratios = {"Ground Truth": float(np.mean(gt_binary))}
    for method in method_order:
        pred_path = os.path.join(method_dirs[method], filename)
        prediction = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
        if prediction is None:
            raise FileNotFoundError(f"Falta la prediccion de {method}: {pred_path}")
        prediction_binary = prediction > 0
        predictions[method] = prediction
        ious[method] = float(
            jaccard_score(
                gt_binary.ravel(), prediction_binary.ravel(), zero_division=0.0
            )
        )
        foreground_ratios[method] = float(np.mean(prediction_binary))

    samples.append(
        {
            "filename": filename,
            "image_id": image_id,
            "image_bgr": image_bgr,
            "gt": gt,
            "predictions": predictions,
            "ious": ious,
            "foreground_ratios": foreground_ratios,
        }
    )

if not samples:
    raise FileNotFoundError(f"No hay imagenes PNG en {original_dir}")

kmeans_mean = float(np.mean([sample["ious"]["K-Means"] for sample in samples]))


def choose_representative(is_red):
    """Elige una muestra con IoU K-Means alto y mayor contraste entre metodos.

    Args:
        is_red: ``True`` para seleccionar manzanas rojas; ``False`` para verdes.

    Returns:
        Registro de la muestra seleccionada, con imagenes, mascaras e IoU por metodo.
    """
    group = [sample for sample in samples if (sample["image_id"] >= 66) == is_red]
    if not group:
        raise ValueError("No hay muestras para la clase solicitada.")

    group_mean = float(np.mean([sample["ious"]["K-Means"] for sample in group]))
    eligible = [
        sample
        for sample in group
        if sample["ious"]["K-Means"] >= group_mean - 0.02
    ]
    if is_red:
        eligible = [
            sample
            for sample in eligible
            if sample["foreground_ratios"]["Otsu"] > sample["foreground_ratios"]["Ground Truth"]
            and sample["foreground_ratios"]["GMM"] < sample["foreground_ratios"]["Ground Truth"]
            and sample["foreground_ratios"]["Mean Shift"] < sample["foreground_ratios"]["Ground Truth"]
        ]
    else:
        eligible = [
            sample
            for sample in eligible
            if sample["foreground_ratios"]["Otsu"] > sample["foreground_ratios"]["Ground Truth"]
        ]
    if not eligible:
        raise ValueError("No hay una muestra con el contraste de sobre/subsegmentacion solicitado.")

    def contrast_score(sample):
        ratios = sample["foreground_ratios"]
        ious = sample["ious"]
        otsu_oversegmentation = max(
            0.0, ratios["Otsu"] - ratios["Ground Truth"]
        )
        score = otsu_oversegmentation + max(0.0, ious["K-Means"] - ious["Otsu"])
        if is_red:
            gmm_undersegmentation = max(
                0.0, ratios["Ground Truth"] - ratios["GMM"]
            )
            meanshift_undersegmentation = max(
                0.0, ratios["Ground Truth"] - ratios["Mean Shift"]
            )
            score += gmm_undersegmentation + meanshift_undersegmentation
            score += max(0.0, ious["K-Means"] - ious["GMM"])
            score += max(0.0, ious["K-Means"] - ious["Mean Shift"])
        return score

    return max(
        eligible,
        key=lambda sample: (
            contrast_score(sample),
            sample["ious"]["K-Means"],
            sample["filename"],
        ),
    )


green_sample = choose_representative(is_red=False)
red_sample = choose_representative(is_red=True)
selected_samples = [green_sample, red_sample]

fig, axes = plt.subplots(2, 7, figsize=(21, 6.5))
row_titles = ["Ejemplo Manzana Verde", "Ejemplo Manzana Roja"]
column_titles = [
    "Original (RGB)",
    "Ground Truth",
    f"Otsu\n(IoU: {green_sample['ious']['Otsu']:.2f})",
    f"Watershed\n(IoU: {green_sample['ious']['Watershed']:.2f})",
    f"K-Means\n(IoU: {green_sample['ious']['K-Means']:.2f})",
    f"GMM\n(IoU: {green_sample['ious']['GMM']:.2f})",
    f"Mean Shift\n(IoU: {green_sample['ious']['Mean Shift']:.2f})",
]

for row, sample in enumerate(selected_samples):
    image_rgb = cv2.cvtColor(sample["image_bgr"], cv2.COLOR_BGR2RGB)
    axes[row, 0].imshow(image_rgb)
    axes[row, 1].imshow(sample["gt"], cmap="gray", vmin=0, vmax=255)
    for column, method in enumerate(method_order, start=2):
        axes[row, column].imshow(
            sample["predictions"][method], cmap="gray", vmin=0, vmax=255
        )

    current_titles = column_titles.copy()
    if row == 1:
        current_titles[2:] = [
            f"{method}\n(IoU: {sample['ious'][method]:.2f})"
            for method in method_order
        ]
    for column, title in enumerate(current_titles):
        axes[row, column].set_title(
            f"{row_titles[row]}\n{title}", fontsize=8
        )
        axes[row, column].axis("off")

fig.suptitle(
    f"Comparaci\u00f3n final de los metodos: verde {green_sample['filename']} "
    f"| roja {red_sample['filename']}",
    fontsize=13,
)
fig.tight_layout(rect=[0, 0, 1, 0.93])
output_path = os.path.join(project_root, "src", "plots", "methods_comparison.png")
os.makedirs(os.path.dirname(output_path), exist_ok=True)
fig.savefig(output_path, bbox_inches="tight", dpi=300)
plt.show()
print(
    f"Verde: {green_sample['filename']} (IoU K-Means="
    f"{green_sample['ious']['K-Means']:.3f}); roja: {red_sample['filename']} "
    f"(IoU K-Means={red_sample['ious']['K-Means']:.3f}); media="
    f"{kmeans_mean:.3f}"
)
print(f"Figura guardada en: {output_path}")
