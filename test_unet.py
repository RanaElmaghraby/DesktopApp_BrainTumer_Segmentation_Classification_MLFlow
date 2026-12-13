import sys
import os
import cv2
import numpy as np
import onnxruntime as ort

from pathlib import Path
from PySide6.QtWidgets import QApplication, QFileDialog


# =====================================
# PATHS
# =====================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "UNet.onnx"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


# =====================================
# CHECK MODEL
# =====================================

if not MODEL_PATH.exists():
    raise FileNotFoundError("UNet.onnx not found!")

print("Loading U-Net ONNX...")

session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

print("Model loaded successfully!")


# =====================================
# SELECT MRI IMAGE
# =====================================

app = QApplication(sys.argv)

image_path, _ = QFileDialog.getOpenFileName(
    None,
    "Select Brain MRI",
    str(Path.home() / "Pictures"),
    "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
)

if not image_path:
    print("No image selected.")
    sys.exit(0)


# =====================================
# LOAD IMAGE
# =====================================

image = cv2.imread(image_path)

if image is None:
    raise ValueError("Cannot read selected image.")

original_height, original_width = image.shape[:2]

image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)


# =====================================
# PREPROCESSING
# Same as Kaggle Training
# =====================================

resized = cv2.resize(
    image_rgb,
    (256, 256),
    interpolation=cv2.INTER_LINEAR
)

input_tensor = resized.astype(
    np.float32
) / 255.0

input_tensor = np.transpose(
    input_tensor,
    (2, 0, 1)
)

input_tensor = np.expand_dims(
    input_tensor,
    axis=0
)


# =====================================
# U-NET PREDICTION
# =====================================

print("Running U-Net...")

prediction = session.run(
    [output_name],
    {input_name: input_tensor}
)[0]

probability = prediction[0, 0]

binary_mask = (
    probability > 0.5
).astype(np.uint8)

print("Prediction completed!")


# =====================================
# CREATE MASK
# =====================================

mask_image = binary_mask * 255

# Probability visualization
probability_image = np.clip(
    probability * 255,
    0,
    255
).astype(np.uint8)


# =====================================
# CREATE RED OVERLAY
# =====================================

overlay = resized.copy()

red_image = np.zeros_like(resized)
red_image[:, :, 0] = 255

blended = cv2.addWeighted(
    resized,
    0.55,
    red_image,
    0.45,
    0
)

overlay[binary_mask == 1] = (
    blended[binary_mask == 1]
)


# =====================================
# SAVE RESULTS
# =====================================

filename = Path(image_path).stem

mask_path = OUTPUT_DIR / f"{filename}_mask.png"
overlay_path = OUTPUT_DIR / f"{filename}_overlay.png"
probability_path = OUTPUT_DIR / f"{filename}_probability.png"

cv2.imwrite(
    str(mask_path),
    mask_image
)

cv2.imwrite(
    str(overlay_path),
    cv2.cvtColor(
        overlay,
        cv2.COLOR_RGB2BGR
    )
)

cv2.imwrite(
    str(probability_path),
    probability_image
)


# =====================================
# RESULTS
# =====================================

tumor_pixels = int(
    np.sum(binary_mask)
)

total_pixels = binary_mask.size

print("\n" + "=" * 45)
print("U-NET PREDICTION RESULTS")
print("=" * 45)

print("Original Image:", original_width, "x", original_height)
print("Model Input:", input_tensor.shape)
print("Model Output:", prediction.shape)

print("Tumor Pixels:", tumor_pixels)
print(
    "Mask Percentage:",
    round(tumor_pixels / total_pixels * 100, 2),
    "%"
)

print("\nSaved Results:")
print(mask_path)
print(overlay_path)
print(probability_path)

print("\nU-NET TEST COMPLETED SUCCESSFULLY!")

os.startfile(str(OUTPUT_DIR))
