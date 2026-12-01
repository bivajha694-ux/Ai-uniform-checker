"""Object Detection and Computer Vision Module.

Handles model loading, inference with Ultralytics YOLO, bounding box rendering,
taxonomy inspection, and transparent detection classification.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from PIL import Image

# Import configuration
from config import (
    DEFAULT_CUSTOM_MODEL_PATH,
    DEFAULT_PRETRAINED_MODEL_NAME,
    DEFAULT_UNIFORM_ITEMS,
    CLASS_NAME_ALIASES,
    VALID_CLASS_CANDIDATES,
    MODEL_STATUS_CUSTOM,
    MODEL_STATUS_PRETRAINED,
    MODEL_STATUS_MISSING,
    MODEL_STATUS_ERROR,
    THEME_COLORS,
)

# Safe import for ultralytics and torch to handle missing dependencies or DLL issues gracefully
try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
    ULTRALYTICS_ERROR = None
except Exception as e:
    YOLO = None
    ULTRALYTICS_AVAILABLE = False
    ULTRALYTICS_ERROR = str(e)

try:
    import cv2
    OPENCV_AVAILABLE = True
except Exception:
    cv2 = None
    OPENCV_AVAILABLE = False


@dataclass
class Detection:
    """Represents a single detected object in an image."""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixel coordinates


@dataclass
class ModelLoadResult:
    """Result of attempting to load a YOLO model."""
    success: bool
    model: Optional[Any] = None
    model_name: str = ""
    model_path: str = ""
    model_status: str = MODEL_STATUS_PRETRAINED  # custom, pretrained, missing, error
    is_custom: bool = False
    all_model_classes: List[str] = field(default_factory=list)
    supported_uniform_items: List[str] = field(default_factory=list)
    unsupported_uniform_items: List[str] = field(default_factory=list)
    status_message: str = ""
    error_message: Optional[str] = None
    recommendation: Optional[str] = None

    @property
    def supported_classes(self) -> List[str]:
        """Backward-compatible alias for all_model_classes."""
        return self.all_model_classes


@dataclass
class InferenceResult:
    """Comprehensive result of running detection on an image."""
    success: bool
    detections: List[Detection] = field(default_factory=list)
    person_detected: bool = False
    annotated_image: Optional[Image.Image] = None
    error_message: Optional[str] = None
    raw_class_names: List[str] = field(default_factory=list)


def get_model_classes(model: Any) -> List[str]:
    """
    Extract the actual class names supported by the loaded YOLO model.

    Returns:
        List of lowercase string class names.
    """
    if not hasattr(model, "names"):
        return []

    names_attr = model.names
    if isinstance(names_attr, dict):
        return [str(names_attr[k]).strip().lower() for k in sorted(names_attr.keys())]
    elif isinstance(names_attr, (list, tuple)):
        return [str(c).strip().lower() for c in names_attr]
    return []


def inspect_model_taxonomy(model: Any) -> Tuple[bool, List[str], List[str], List[str]]:
    """
    Examine the model's actual supported classes and determine which uniform
    checklist items can genuinely be verified versus which are unsupported.

    Returns:
        (is_custom, all_model_classes, supported_uniform_items, unsupported_uniform_items)
    """
    all_classes = get_model_classes(model)
    if not all_classes:
        return False, [], [], [item_info["label"] for item_info in DEFAULT_UNIFORM_ITEMS.values()]

    # Map candidate uniform classes
    supported_items: List[str] = []
    unsupported_items: List[str] = []

    for item_key, item_info in DEFAULT_UNIFORM_ITEMS.items():
        candidates = VALID_CLASS_CANDIDATES.get(item_key, [item_key])
        # Check if any candidate genuinely exists in the model's class list
        match_found = any(c in all_classes for c in candidates)
        if match_found:
            supported_items.append(item_info["label"])
        else:
            unsupported_items.append(item_info["label"])

    # Determine if this model is custom school-trained or a generic baseline (like COCO)
    # COCO has 80 classes, of which only "tie" matches school uniform items.
    # A custom school uniform model will have school_shirt, trousers, badge, etc.
    school_signatures = {
        "school_shirt", "uniform_shirt", "school_badge",
        "badge", "crest", "id_card", "trousers", "skirt",
        "uniform_pants", "uniform_skirt", "school_shoes"
    }
    school_matches = sum(1 for c in all_classes if c in school_signatures or any(s in c for s in school_signatures))

    # Custom model check: has school signatures or is a specialized taxonomy with multiple uniform items
    is_custom = school_matches >= 2 or (len(all_classes) < 30 and len(supported_items) >= 2)

    return is_custom, all_classes, supported_items, unsupported_items


def load_model(
    model_path_or_name: Optional[str] = None,
    fallback_to_pretrained: bool = True,
) -> ModelLoadResult:
    """
    Safely load a YOLO model from a custom weights file or fallback to pretrained.

    Args:
        model_path_or_name: Path to a .pt file or YOLO model identifier.
        fallback_to_pretrained: If True, loads yolov8n.pt when custom file is missing.

    Returns:
        ModelLoadResult with model instance, class taxonomy, and diagnostic status.
    """
    if not ULTRALYTICS_AVAILABLE:
        detail = f": {ULTRALYTICS_ERROR}" if ULTRALYTICS_ERROR else "."
        return ModelLoadResult(
            success=False,
            model_status=MODEL_STATUS_ERROR,
            error_message=f"The 'ultralytics' / 'torch' computer vision engine could not be loaded{detail}",
            recommendation=(
                "Ensure Microsoft Visual C++ 2015-2022 Redistributable (x64) is installed and "
                "run 'pip install -r requirements.txt'."
            ),
        )

    # Resolve target path
    target_path_str = (model_path_or_name or str(DEFAULT_CUSTOM_MODEL_PATH)).strip()
    is_explicit_pretrained = target_path_str.lower() in {
        DEFAULT_PRETRAINED_MODEL_NAME.lower(),
        "yolov8n",
        "yolov8s",
        "yolov8m",
        "yolov8l",
        "yolov8x",
    }
    target_path = Path(target_path_str)

    # 1. User requested a custom model file
    if not is_explicit_pretrained:
        if target_path.is_file():
            try:
                model = YOLO(str(target_path))
                is_custom, class_names, supported_items, unsupported_items = inspect_model_taxonomy(model)
                status = MODEL_STATUS_CUSTOM if is_custom else MODEL_STATUS_PRETRAINED

                status_msg = (
                    f"Loaded custom weights from '{target_path.name}' "
                    f"({len(class_names)} classes; {len(supported_items)} uniform items supported)."
                )

                return ModelLoadResult(
                    success=True,
                    model=model,
                    model_name=target_path.name,
                    model_path=str(target_path),
                    model_status=status,
                    is_custom=is_custom,
                    all_model_classes=class_names,
                    supported_uniform_items=supported_items,
                    unsupported_uniform_items=unsupported_items,
                    status_message=status_msg,
                )
            except Exception as e:
                return ModelLoadResult(
                    success=False,
                    model_name=target_path.name,
                    model_path=str(target_path),
                    model_status=MODEL_STATUS_ERROR,
                    error_message=f"Failed to load weights from '{target_path}': {str(e)}",
                    recommendation="Verify that the .pt file is a valid PyTorch YOLO weight checkpoint.",
                )
        else:
            # Custom file was requested but does NOT exist on disk
            if not fallback_to_pretrained:
                return ModelLoadResult(
                    success=False,
                    model_name=target_path.name,
                    model_path=str(target_path),
                    model_status=MODEL_STATUS_MISSING,
                    error_message=f"Custom model file '{target_path}' was not found on disk.",
                    status_message=f"Missing custom model weights: '{target_path}' does not exist.",
                    recommendation=(
                        "Train a YOLO model on school uniform items and place the resulting 'best.pt' "
                        "into the 'models/' directory, or switch to the Pretrained YOLOv8n option."
                    ),
                )
            # If fallback allowed, record that custom was missing and fall back
            missing_custom_note = f"Custom model '{target_path}' not found on disk. Falling back to {DEFAULT_PRETRAINED_MODEL_NAME} for general testing."

    # 2. Load standard pretrained model (yolov8n.pt)
    fallback_name = DEFAULT_PRETRAINED_MODEL_NAME
    try:
        model = YOLO(fallback_name)
        is_custom, class_names, supported_items, unsupported_items = inspect_model_taxonomy(model)

        status_msg = (
            f"Pretrained baseline '{fallback_name}' active (80 COCO classes). "
            "Detects generic objects (person, tie). School-specific uniform classes require a custom-trained model."
        )

        return ModelLoadResult(
            success=True,
            model=model,
            model_name=fallback_name,
            model_path=fallback_name,
            model_status=MODEL_STATUS_PRETRAINED,
            is_custom=False,
            all_model_classes=class_names,
            supported_uniform_items=supported_items,
            unsupported_uniform_items=unsupported_items,
            status_message=status_msg,
            recommendation=(
                "To verify custom items like School Shirt, Trousers, Skirt, and Badge, "
                "train a custom model and save it to 'models/best.pt'."
            ),
        )
    except Exception as e:
        return ModelLoadResult(
            success=False,
            model_name=fallback_name,
            model_status=MODEL_STATUS_ERROR,
            error_message=f"Could not load fallback model '{fallback_name}': {str(e)}",
            recommendation="Ensure internet access is available to download YOLO weights on initial run.",
        )


def validate_image(image_input: Any) -> Tuple[bool, Optional[Image.Image], Optional[str]]:
    """
    Validate and convert input into a standard RGB PIL Image.

    Supports PIL.Image, file-like upload objects, or numpy arrays.
    """
    if image_input is None:
        return False, None, "No image was provided."

    try:
        if isinstance(image_input, Image.Image):
            rgb_image = image_input.convert("RGB")
        elif isinstance(image_input, np.ndarray):
            if OPENCV_AVAILABLE and len(image_input.shape) == 3 and image_input.shape[2] == 3:
                rgb_array = cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)
                rgb_image = Image.fromarray(rgb_array)
            else:
                rgb_image = Image.fromarray(image_input).convert("RGB")
        elif hasattr(image_input, "read"):
            image_input.seek(0)
            pil_img = Image.open(image_input)
            rgb_image = pil_img.convert("RGB")
        else:
            return False, None, "Unsupported image data format."

        width, height = rgb_image.size
        if width < 30 or height < 30:
            return False, None, f"Image dimensions too small ({width}x{height}px)."

        return True, rgb_image, None
    except Exception as e:
        return False, None, f"Failed to decode image: {str(e)}"


def run_detection(
    model_result: ModelLoadResult,
    pil_image: Image.Image,
    confidence_threshold: float = 0.35,
) -> InferenceResult:
    """
    Run object detection on the provided PIL Image using the loaded model.

    Args:
        model_result: Result from load_model() containing the YOLO model.
        pil_image: RGB PIL image.
        confidence_threshold: Minimum confidence filter (0.0 to 1.0).

    Returns:
        InferenceResult containing list of Detections and annotated PIL image.
    """
    if not model_result.success or model_result.model is None:
        return InferenceResult(
            success=False,
            error_message="Object detection model is not loaded.",
        )

    try:
        img_np = np.array(pil_image)

        # Run inference through Ultralytics
        results = model_result.model.predict(
            source=img_np,
            conf=confidence_threshold,
            verbose=False,
        )

        detections: List[Detection] = []
        person_found = False
        raw_classes: List[str] = []

        if results and len(results) > 0:
            result = results[0]
            boxes = result.boxes

            for box in boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                xyxy = [int(v.item()) for v in box.xyxy[0]]

                class_label = result.names.get(cls_id, f"class_{cls_id}")
                class_label_str = str(class_label).lower().strip()
                raw_classes.append(class_label_str)

                if class_label_str == "person":
                    person_found = True

                detections.append(
                    Detection(
                        class_id=cls_id,
                        class_name=class_label_str,
                        confidence=conf,
                        bbox=(xyxy[0], xyxy[1], xyxy[2], xyxy[3]),
                    )
                )

        # In a custom school uniform model without an explicit "person" class,
        # detecting uniform items implies a student is in view
        if model_result.is_custom and len(detections) > 0:
            person_found = True

        annotated = render_annotations(pil_image, detections)

        return InferenceResult(
            success=True,
            detections=detections,
            person_detected=person_found,
            annotated_image=annotated,
            raw_class_names=raw_classes,
        )

    except Exception as e:
        return InferenceResult(
            success=False,
            error_message=f"Error during computer vision inference: {str(e)}",
        )


def render_annotations(
    pil_image: Image.Image,
    detections: List[Detection],
) -> Image.Image:
    """
    Render bounding boxes and labels onto the image.
    Uses OpenCV if installed, or PIL ImageDraw as fallback.
    """
    if not detections:
        return pil_image.copy()

    img_np = np.array(pil_image)

    if OPENCV_AVAILABLE:
        bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        h, w, _ = bgr.shape

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))

            canonical = CLASS_NAME_ALIASES.get(det.class_name, det.class_name)
            display_name = canonical.replace("_", " ").title()
            conf_str = f"{det.confidence * 100:.1f}%"
            label_text = f"{display_name} ({conf_str})"

            if det.class_name == "person":
                color_bgr = (255, 120, 30)  # Blue
            else:
                color_bgr = (40, 180, 50)   # Vivid green

            thickness = max(2, int(min(w, h) / 300))
            cv2.rectangle(bgr, (x1, y1), (x2, y2), color_bgr, thickness, lineType=cv2.LINE_AA)

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.45, min(w, h) / 1200)
            font_thickness = 1
            (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, font_thickness)

            badge_y1 = max(0, y1 - text_h - 10)
            badge_y2 = y1
            badge_x2 = min(w - 1, x1 + text_w + 10)

            cv2.rectangle(bgr, (x1, badge_y1), (badge_x2, badge_y2), color_bgr, -1)
            text_pos = (x1 + 5, badge_y2 - 5)
            cv2.putText(
                bgr,
                label_text,
                text_pos,
                font,
                font_scale,
                (255, 255, 255),
                font_thickness,
                lineType=cv2.LINE_AA,
            )

        rgb_result = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb_result)

    # Fallback to PIL ImageDraw
    from PIL import ImageDraw
    annotated = pil_image.copy()
    draw = ImageDraw.Draw(annotated)
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        draw.rectangle([x1, y1, x2, y2], outline="#16A34A", width=3)
        tag = f"{det.class_name.title()} ({det.confidence * 100:.1f}%)"
        draw.text((x1 + 4, max(0, y1 - 15)), tag, fill="#16A34A")

    return annotated
