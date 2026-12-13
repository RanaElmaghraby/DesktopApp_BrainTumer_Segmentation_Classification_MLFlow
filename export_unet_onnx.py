from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort


# ============================================================
# 1. PROJECT PATHS
# ============================================================
# Put this script in the project root:
# D:\Projects\BrainTumorAI\export_unet_onnx.py
# The trained weights must be in:
# D:\Projects\BrainTumorAI\models\UNet_BrainTumor_best.pth

ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "models"
PTH_PATH = MODEL_DIR / "UNet_BrainTumor_best.pth"
ONNX_PATH = MODEL_DIR / "UNet.onnx"

IMAGE_SIZE = 256
INPUT_CHANNELS = 3


# ============================================================
# 2. ORIGINAL U-NET ARCHITECTURE FROM THE KAGGLE NOTEBOOK
# ============================================================
class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()

        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

        # Bottleneck
        self.bottleneck = nn.Conv2d(64, 256, kernel_size=3, padding=1)

        # Decoder
        self.up3 = nn.ConvTranspose2d(256, 64, kernel_size=2, stride=2)
        self.conv6 = nn.Conv2d(128, 64, kernel_size=3, padding=1)

        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.conv7 = nn.Conv2d(64, 32, kernel_size=3, padding=1)

        self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.conv8 = nn.Conv2d(32, 16, kernel_size=3, padding=1)

        self.output = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x):
        # Encoder
        c1 = self.relu(self.conv1(x))
        p1 = self.pool(c1)

        c2 = self.relu(self.conv2(p1))
        p2 = self.pool(c2)

        c3 = self.relu(self.conv3(p2))
        p3 = self.pool(c3)

        # Bottleneck
        b = self.relu(self.bottleneck(p3))

        # Decoder
        u3 = self.up3(b)
        m3 = torch.cat([u3, c3], dim=1)
        c6 = self.relu(self.conv6(m3))

        u2 = self.up2(c6)
        m2 = torch.cat([u2, c2], dim=1)
        c7 = self.relu(self.conv7(m2))

        u1 = self.up1(c7)
        m1 = torch.cat([u1, c1], dim=1)
        c8 = self.relu(self.conv8(m1))

        output = torch.sigmoid(self.output(c8))
        return output


# ============================================================
# 3. MAIN EXPORT AND VALIDATION
# ============================================================
def main():
    print("=" * 60)
    print("U-Net PyTorch to ONNX export")
    print("=" * 60)
    print(f"Project folder : {ROOT_DIR}")
    print(f"Weights file   : {PTH_PATH}")
    print(f"Output file    : {ONNX_PATH}")
    print()

    if not PTH_PATH.is_file():
        raise FileNotFoundError(
            "Could not find the U-Net weights file.\n"
            f"Expected file: {PTH_PATH}\n\n"
            "Make sure UNet_BrainTumor_best.pth is inside the models folder."
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Creating the original U-Net architecture...")
    model = UNet()

    print("[2/5] Loading trained weights...")
    # The Kaggle notebook saved model.state_dict(), so this is a state dict.
    try:
        state_dict = torch.load(
            PTH_PATH,
            map_location="cpu",
            weights_only=True
        )
    except TypeError:
        # Compatibility fallback for older PyTorch versions.
        state_dict = torch.load(PTH_PATH, map_location="cpu")

    # Handle a checkpoint wrapper if one exists.
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    elif isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]

    # Remove a DataParallel prefix if present.
    if isinstance(state_dict, dict) and state_dict:
        if all(key.startswith("module.") for key in state_dict.keys()):
            state_dict = {
                key.replace("module.", "", 1): value
                for key, value in state_dict.items()
            }

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    print("Trained weights loaded successfully.")

    print("[3/5] Exporting model to ONNX...")
    dummy_input = torch.randn(
        1,
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        dtype=torch.float32
    )

    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy_input,
            str(ONNX_PATH),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["mask"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "mask": {0: "batch_size"}
            },
            dynamo=False
        )

    print(f"ONNX file created: {ONNX_PATH}")

    print("[4/5] Checking ONNX model structure...")
    onnx_model = onnx.load(str(ONNX_PATH))
    onnx.checker.check_model(onnx_model)
    print("ONNX model structure is valid.")

    print("[5/5] Comparing PyTorch and ONNX outputs...")
    with torch.no_grad():
        pytorch_output = model(dummy_input).cpu().numpy()

    session = ort.InferenceSession(
        str(ONNX_PATH),
        providers=["CPUExecutionProvider"]
    )

    onnx_input_name = session.get_inputs()[0].name
    onnx_output_name = session.get_outputs()[0].name

    onnx_output = session.run(
        [onnx_output_name],
        {onnx_input_name: dummy_input.cpu().numpy()}
    )[0]

    max_difference = float(np.max(np.abs(pytorch_output - onnx_output)))
    mean_difference = float(np.mean(np.abs(pytorch_output - onnx_output)))
    outputs_match = np.allclose(
        pytorch_output,
        onnx_output,
        rtol=1e-3,
        atol=1e-5
    )

    print()
    print("=" * 60)
    print("EXPORT RESULTS")
    print("=" * 60)
    print(f"PyTorch input shape : {tuple(dummy_input.shape)}")
    print(f"PyTorch output shape: {tuple(pytorch_output.shape)}")
    print(f"ONNX output shape   : {tuple(onnx_output.shape)}")
    print(f"Maximum difference : {max_difference:.10f}")
    print(f"Mean difference    : {mean_difference:.10f}")
    print(f"Outputs match      : {outputs_match}")
    print(f"ONNX file size     : {ONNX_PATH.stat().st_size / (1024 * 1024):.2f} MB")
    print(f"Saved file         : {ONNX_PATH}")

    if not outputs_match:
        raise RuntimeError(
            "The ONNX model was exported, but its output did not match "
            "the PyTorch output within the selected tolerance. "
            "Do not integrate it into the application until this is investigated."
        )

    print("\nSUCCESS: U-Net ONNX export and numerical check completed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nERROR:")
        print(error)
        sys.exit(1)
