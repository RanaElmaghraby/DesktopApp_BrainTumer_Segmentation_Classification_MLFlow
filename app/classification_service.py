from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms


class BrainTumorEffNet(nn.Module):
    """Architecture matching the Kaggle BrainTumorEffNet notebook."""

    def __init__(self, num_classes=4):
        super().__init__()
        self.model = models.efficientnet_b0(weights=None)
        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)


class EfficientNetClassificationService:
    """EfficientNet-B0 ONNX classification + PyTorch Grad-CAM."""

    CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
    INPUT_SIZE = (224, 224)
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]

    def __init__(self, onnx_path, pth_path, device="cpu"):
        self.onnx_path = Path(onnx_path)
        self.pth_path = Path(pth_path)

        if not self.onnx_path.is_file():
            raise FileNotFoundError(
                f"EfficientNet ONNX model was not found: {self.onnx_path}"
            )
        if not self.pth_path.is_file():
            raise FileNotFoundError(
                f"EfficientNet PyTorch weights were not found: {self.pth_path}"
            )

        # Keep the .onnx.data sidecar in the same folder as the ONNX file.
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        self.device = torch.device(device)
        self.torch_model = BrainTumorEffNet(
            num_classes=len(self.CLASS_NAMES)
        ).to(self.device)

        state = torch.load(
            self.pth_path,
            map_location=self.device,
            weights_only=True,
        )
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        elif isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]

        self.torch_model.load_state_dict(state, strict=True)
        self.torch_model.eval()

        self.transform = transforms.Compose([
            transforms.Resize(self.INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.MEAN, std=self.STD),
        ])

        self.activations = None
        self.gradients = None
        self.target_layer = self.torch_model.model.features[-1]
        self._hook_handle = self.target_layer.register_forward_hook(
            self._capture_activations
        )

    def _capture_activations(self, module, inputs, output):
        self.activations = output
        output.register_hook(self._capture_gradients)

    def _capture_gradients(self, gradient):
        self.gradients = gradient

    @staticmethod
    def _save_rgb(path, image_rgb):
        path = Path(path)
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(path.suffix or ".png", image_bgr)
        if not ok:
            raise OSError(f"Could not encode image: {path}")
        encoded.tofile(str(path))

    def predict(self, image_path, output_dir):
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"MRI image was not found: {image_path}")

        # PIL RGB loading and torchvision preprocessing match the notebook.
        with Image.open(image_path) as source:
            original_pil = source.convert("RGB")

        original_rgb = np.asarray(original_pil, dtype=np.uint8).copy()
        original_width, original_height = original_pil.size
        resized_pil = transforms.Resize(self.INPUT_SIZE)(original_pil)
        resized_rgb = np.asarray(resized_pil, dtype=np.uint8).copy()

        tensor = self.transform(original_pil).unsqueeze(0)
        input_array = np.ascontiguousarray(tensor.numpy(), dtype=np.float32)

        # ONNX classification (the .onnx.data file must stay beside the .onnx).
        logits = self.session.run(
            [self.output_name],
            {self.input_name: input_array},
        )[0]
        logits = np.asarray(logits, dtype=np.float32)
        if logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] != 4:
            raise RuntimeError(f"Unexpected EfficientNet output shape: {logits.shape}")

        shifted = logits[0] - np.max(logits[0])
        exp_values = np.exp(shifted)
        probabilities = exp_values / np.sum(exp_values)
        predicted_index = int(np.argmax(probabilities))
        predicted_class = self.CLASS_NAMES[predicted_index]

        # Grad-CAM requires PyTorch gradients, so use the matching .pth weights.
        self.activations = None
        self.gradients = None
        self.torch_model.zero_grad(set_to_none=True)
        gradcam_input = tensor.to(self.device)
        torch_logits = self.torch_model(gradcam_input)
        torch_logits[0, predicted_index].backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM could not capture activations/gradients.")

        channel_weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((channel_weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam,
            size=self.INPUT_SIZE,
            mode="bilinear",
            align_corners=False,
        )
        cam = cam[0, 0].detach().cpu().numpy()

        cam_min = float(cam.min())
        cam_max = float(cam.max())
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam, dtype=np.float32)

        # Resize CAM to original image dimensions for display/reporting.
        cam_original = cv2.resize(
            cam.astype(np.float32),
            (original_width, original_height),
            interpolation=cv2.INTER_LINEAR,
        )
        heatmap_u8 = np.clip(cam_original * 255.0, 0, 255).astype(np.uint8)
        heatmap_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        gradcam_overlay = cv2.addWeighted(
            original_rgb, 0.58, heatmap_rgb, 0.42, 0
        )

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        heatmap_path = output_dir / "gradcam_heatmap.png"
        overlay_path = output_dir / "gradcam_overlay.png"
        self._save_rgb(heatmap_path, heatmap_rgb)
        self._save_rgb(overlay_path, gradcam_overlay)

        # Compare ONNX and PyTorch predicted classes as an additional check.
        torch_predicted_index = int(torch_logits.detach().argmax(dim=1).item())

        return {
            "predicted_class": predicted_class,
            "predicted_index": predicted_index,
            "confidence": float(probabilities[predicted_index]),
            "probabilities": {
                name: float(probabilities[i])
                for i, name in enumerate(self.CLASS_NAMES)
            },
            "gradcam_heatmap_path": str(heatmap_path),
            "gradcam_overlay_path": str(overlay_path),
            "image_width": original_width,
            "image_height": original_height,
            "onnx_pytorch_agree": predicted_index == torch_predicted_index,
        }

    def close(self):
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
