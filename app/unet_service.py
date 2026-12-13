from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class UNetSegmentationService:
    """Run the trained U-Net ONNX model on one RGB MRI image."""

    INPUT_SIZE = (256, 256)
    THRESHOLD = 0.5

    def __init__(self, model_path):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"U-Net ONNX model was not found: {self.model_path}"
            )

        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    @staticmethod
    def _read_image(image_path):
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"MRI image was not found: {image_path}")
        encoded = np.fromfile(str(image_path), dtype=np.uint8)
        image_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError("The selected file is not a readable color image.")
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _save_rgb(path, image_rgb):
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        extension = Path(path).suffix or ".png"
        success, encoded = cv2.imencode(extension, image_bgr)
        if not success:
            raise OSError(f"Could not encode image: {path}")
        encoded.tofile(str(path))

    def predict(self, image_path, pixel_width_mm, pixel_height_mm, output_dir):
        pixel_width_mm = float(pixel_width_mm)
        pixel_height_mm = float(pixel_height_mm)
        if pixel_width_mm <= 0 or pixel_height_mm <= 0:
            raise ValueError("Pixel spacing values must be positive.")

        original_rgb = self._read_image(image_path)
        original_height, original_width = original_rgb.shape[:2]

        # Match the Kaggle notebook preprocessing exactly.
        resized_rgb = cv2.resize(
            original_rgb,
            self.INPUT_SIZE,
            interpolation=cv2.INTER_LINEAR,
        )
        input_tensor = resized_rgb.astype(np.float32) / 255.0
        input_tensor = np.transpose(input_tensor, (2, 0, 1))
        input_tensor = np.expand_dims(input_tensor, axis=0)
        input_tensor = np.ascontiguousarray(input_tensor, dtype=np.float32)

        prediction = self.session.run(
            [self.output_name],
            {self.input_name: input_tensor},
        )[0]

        if prediction.ndim != 4 or prediction.shape[0] != 1 or prediction.shape[1] != 1:
            raise RuntimeError(f"Unexpected U-Net output shape: {prediction.shape}")

        probability_small = prediction[0, 0].astype(np.float32)
        if not np.isfinite(probability_small).all():
            raise RuntimeError("U-Net returned non-finite prediction values.")

        mask_small = (probability_small >= self.THRESHOLD).astype(np.uint8)
        mask_original = cv2.resize(
            mask_small,
            (original_width, original_height),
            interpolation=cv2.INTER_NEAREST,
        )
        probability_original = cv2.resize(
            probability_small,
            (original_width, original_height),
            interpolation=cv2.INTER_LINEAR,
        )

        tumor_pixels = int(np.count_nonzero(mask_original))
        tumor_area_mm2 = tumor_pixels * pixel_width_mm * pixel_height_mm
        mask_percentage = (
            100.0 * tumor_pixels / (original_width * original_height)
            if original_width and original_height else 0.0
        )

        overlay_rgb = original_rgb.copy()
        red_rgb = np.zeros_like(original_rgb)
        red_rgb[:, :, 0] = 255
        blended = cv2.addWeighted(original_rgb, 0.58, red_rgb, 0.42, 0)
        overlay_rgb[mask_original == 1] = blended[mask_original == 1]

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        mask_path = output_dir / "tumor_mask.png"
        overlay_path = output_dir / "tumor_overlay.png"
        probability_path = output_dir / "tumor_probability.png"

        mask_encoded = cv2.imencode(".png", mask_original * 255)[1]
        if mask_encoded is None:
            raise OSError("Could not encode the segmentation mask.")
        mask_encoded.tofile(str(mask_path))
        self._save_rgb(overlay_path, overlay_rgb)

        probability_image = np.clip(
            probability_original * 255.0, 0, 255
        ).astype(np.uint8)
        probability_encoded = cv2.imencode(".png", probability_image)[1]
        if probability_encoded is None:
            raise OSError("Could not encode the probability map.")
        probability_encoded.tofile(str(probability_path))

        return {
            "mask_path": str(mask_path),
            "overlay_path": str(overlay_path),
            "probability_path": str(probability_path),
            "tumor_pixels": tumor_pixels,
            "tumor_area_mm2": float(tumor_area_mm2),
            "mask_percentage": float(mask_percentage),
            "image_width": original_width,
            "image_height": original_height,
        }
