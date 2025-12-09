import logging

import openvino as ov

from utils.models import get_model
from utils.video import process_webcam

logging.basicConfig(level=logging.INFO)

if __name__ == "__main__":
    core = ov.Core()

    # Use your NPU / GPU / CPU etc.
    compiled_model = get_model(core, device="NPU")

    # Run webcam loop
    process_webcam(compiled_model, camera_id=0)
