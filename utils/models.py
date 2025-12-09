import logging
from pathlib import Path
from typing import Literal

import openvino as ov
import torch
from huggingface_hub import hf_hub_download

from depth_anything_v2.dpt import DepthAnythingV2

logger = logging.getLogger(__name__)

ENCODER = "vits"
MODEL_TYPE = "Small"
MODEL_ID = f"depth_anything_v2_{ENCODER}"
MODEL_PATH = Path("models") / f"{MODEL_ID}.pth"
OV_MODEL_PATH = Path("models") / f"{MODEL_ID}.xml"
ONNX_MODEL_PATH = Path("models") / f"{MODEL_ID}.onnx"
MODEL_DIR = MODEL_PATH.parent


def download_model() -> None:
    """Download the original PyTorch model if it doesn't exist."""
    if not Path(MODEL_PATH).exists():
        logger.info("Downloading %s...", MODEL_ID)
        hf_hub_download(
            repo_id=f"depth-anything/Depth-Anything-V2-{MODEL_TYPE}",
            filename=f"{MODEL_ID}.pth",
            repo_type="model",
            local_dir=MODEL_DIR,
        )
        logger.info("Model downloaded to %s", MODEL_PATH)


def convert_model() -> None:
    """Convert PyTorch model to OpenVINO format. Requires original model to exist."""
    if not Path(MODEL_PATH).exists():
        msg = (
            f"Original model not found at {MODEL_PATH}. "
            "Please download it first using download_model()."
        )
        raise FileNotFoundError(msg)

    if not OV_MODEL_PATH.exists():
        logger.info("Converting model to OpenVINO format...")

        model = DepthAnythingV2(
            encoder=ENCODER,
            features=64,
            out_channels=[48, 96, 192, 384],
        )
        model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        model.eval()

        ov_model = ov.convert_model(model, example_input=torch.rand(1, 3, 518, 518))
        # Ensure the converted model has a static input shape so that hardware
        # plugins (VPUs / NPUs) receive concrete bounds during compilation.
        input_name = ov_model.inputs[0].get_any_name()
        ov_model.reshape({input_name: [1, 3, 518, 518]})


        ov.save_model(ov_model, str(OV_MODEL_PATH), compress_to_fp16=True)
        logger.info("Model converted and saved to %s", OV_MODEL_PATH)


def get_model(core: ov.Core, device: Literal["CPU", "GPU", "NPU"]) -> ov.CompiledModel:
    """Get the OpenVINO model, downloading and/or converting as needed."""
    # Download original model if it doesn't exist
    if not Path(MODEL_PATH).exists():
        download_model()

    # Convert to OpenVINO format if not already converted
    if not OV_MODEL_PATH.exists():
        convert_model()

    # Load and return the OpenVINO model
    return core.compile_model(str(OV_MODEL_PATH), device)
