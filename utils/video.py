import logging
import time

import cv2
import numpy as np
import openvino as ov
from torchvision.transforms import Compose

from depth_anything_v2.util.transform import NormalizeImage, PrepareForNet, Resize

logger = logging.getLogger(__name__)

transform = Compose(
    [
        Resize(
            width=518,
            height=518,
            resize_target=False,
            ensure_multiple_of=14,
            resize_method="lower_bound",
            image_interpolation_method=cv2.INTER_CUBIC,
        ),
        NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        PrepareForNet(),
    ],
)

# Scale visualized frames if you want them smaller than webcam native res
SCALE_OUTPUT = 1


def _normalize_minmax(data: np.ndarray) -> np.ndarray:
    """Normalizes the values in `data` between 0 and 1"""
    return (data - data.min()) / (data.max() - data.min() + 1e-8)


def _convert_result_to_image(result: np.ndarray) -> np.ndarray:
    """
    Convert network result of floating point numbers to an RGB image with
    integer values from 0-255 by applying a colormap.

    `result` is expected to be a single network result in 1,H,W shape.
    """
    result = result.squeeze(0)
    result = _normalize_minmax(result)
    result = (result * 255).astype(np.uint8)
    # INFERNO colormap, BGR -> RGB
    return cv2.applyColorMap(result, cv2.COLORMAP_INFERNO)[:, :, ::-1]


def _to_rgb(image_data: np.ndarray) -> np.ndarray:
    """Convert image_data from BGR to RGB"""
    return cv2.cvtColor(image_data, cv2.COLOR_BGR2RGB)


def process_webcam(compiled_model: ov.CompiledModel, camera_id: int = 0) -> None:
    """
    Capture frames from webcam, run depth estimation and show result in real time.

    - compiled_model: OpenVINO compiled model from get_model(...)
    - camera_id: usually 0 for the built-in webcam on Linux
    """
    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        msg = (
            f"Could not open webcam with camera_id={camera_id}. "
            "On Ubuntu, check `v4l2-ctl --list-devices` or try camera_id=1,2,..."
        )
        raise RuntimeError(msg)

    logger.info("Webcam opened. Press 'q' in the window to quit.")

    target_frame_width = None
    target_frame_height = None

    # FPS stats
    last_time = time.perf_counter()
    fps_smooth = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.info("Failed to read frame from webcam.")
                break

            # Lazily set target size from first frame
            if target_frame_width is None or target_frame_height is None:
                h, w = frame.shape[:2]
                target_frame_width = int(w * SCALE_OUTPUT)
                target_frame_height = int(h * SCALE_OUTPUT)
                logger.info(
                    "Webcam frame size: %sx%s. Display size: %sx%s",
                    w,
                    h,
                    target_frame_width,
                    target_frame_height,
                )

            # Prepare input for model
            input_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) / 255.0
            input_image = transform({"image": input_image})["image"]
            input_image = np.expand_dims(input_image, 0)  # NCHW

            # Inference
            inference_start = time.perf_counter()
            result = compiled_model(input_image)[0]
            inference_end = time.perf_counter()
            inference_time = inference_end - inference_start
            inference_fps = 1.0 / inference_time if inference_time > 0 else 0.0

            # Convert result to color depth map
            result_frame = _to_rgb(_convert_result_to_image(result))

            # Resize original frame and depth frame
            frame_resized = cv2.resize(frame, (target_frame_width, target_frame_height))
            depth_resized = cv2.resize(
                result_frame,
                (target_frame_width, target_frame_height),
            )

            # Stack side by side
            stacked_frame = np.hstack((frame_resized, depth_resized))

            # Compute total FPS (display + inference)
            now = time.perf_counter()
            dt = now - last_time
            last_time = now
            instant_fps = 1.0 / dt if dt > 0 else 0.0
            fps_smooth = (
                fps_smooth * 0.9 + instant_fps * 0.1 if fps_smooth else instant_fps
            )

            # Draw FPS text
            text = f"Infer: {inference_fps:.1f} FPS | Display: {fps_smooth:.1f} FPS"
            cv2.putText(
                stacked_frame,
                text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            # Show window
            cv2.imshow(
                "Depth Anything v2 + OpenVino + NPU - Press 'q' to quit",
                stacked_frame,
            )

            # 1ms wait, check for 'q'
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Webcam released, windows closed.")
