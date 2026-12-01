"""Uniform Verification Rules and Taxonomy Mapping Module.

Evaluates raw object detection outputs against school uniform compliance
requirements and assigns one of three transparent states to each item:
  - DETECTED: Item identified with sufficient confidence by an appropriate model.
  - NOT DETECTED: Relevant view is clearly visible and model is trained for this
                  class, but no detection was found above threshold.
  - UNABLE TO VERIFY: Model missing/unsupported, image cropped or blurry,
                      or item class not in model taxonomy.

Also provides strict Taxonomy Mapping validation between model classes and
uniform checklist items to ensure generic objects (like 'person' or 'backpack')
are never falsely mapped to uniform items.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple, Any

from config import (
    DEFAULT_UNIFORM_ITEMS,
    VALID_CLASS_CANDIDATES,
    CLASS_NAME_ALIASES,
    MODEL_STATUS_CUSTOM,
    MODEL_STATUS_PRETRAINED,
    MODEL_STATUS_MISSING,
)

# Generic non-uniform classes from standard datasets (e.g., COCO) that must NEVER
# be mapped to school uniform items.
FORBIDDEN_GENERIC_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter",
    "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant",
    "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "suitcase",
    "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut",
    "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
}


class RequirementLevel(str, Enum):
    """Configuration level for a uniform item."""
    REQUIRED = "required"
    OPTIONAL = "optional"
    DISABLED = "disabled"


class ItemStatus(str, Enum):
    """Status classification for individual uniform items."""
    DETECTED = "DETECTED"
    NOT_DETECTED = "NOT DETECTED"
    UNABLE_TO_VERIFY = "UNABLE TO VERIFY"


class OverallStatus(str, Enum):
    """Overarching preliminary status of the uniform check."""
    PRELIMINARY_CHECK_COMPLETED = "Preliminary check completed"
    SOME_ITEMS_NEED_VERIFICATION = "Some items need verification"
    UNABLE_TO_COMPLETE_CHECK = "Unable to complete the check"


@dataclass
class ItemEvaluation:
    """Detailed evaluation result for a single uniform item."""
    item_key: str
    label: str
    status: ItemStatus
    requirement_level: RequirementLevel
    mapped_model_class: Optional[str] = None
    is_class_supported_by_model: bool = False
    confidence: Optional[float] = None
    min_confidence_required: float = 0.40
    reason: str = ""
    bounding_box: Optional[List[float]] = None

    @property
    def is_required(self) -> bool:
        """Convenience property for backward compatibility."""
        return self.requirement_level == RequirementLevel.REQUIRED


@dataclass
class UniformCheckResult:
    """Aggregated result of the uniform verification process."""
    overall_status: OverallStatus
    items: Dict[str, ItemEvaluation] = field(default_factory=dict)
    summary_message: str = ""
    is_model_custom: bool = False
    model_name: str = ""
    model_status: str = MODEL_STATUS_PRETRAINED
    detected_classes_count: int = 0
    total_required: int = 0
    passed_required: int = 0
    uncertain_items_count: int = 0
    notes: List[str] = field(default_factory=list)

    @property
    def is_successful(self) -> bool:
        """True if preliminary check completed without required item flags."""
        return self.overall_status == OverallStatus.PRELIMINARY_CHECK_COMPLETED


class TaxonomyMapper:
    """
    Manages and strictly validates mappings between model output classes
    and uniform checklist items.
    """

    def __init__(
        self,
        model_classes: Optional[List[str]] = None,
        custom_mapping: Optional[Dict[str, str]] = None,
    ):
        """
        Initialize the taxonomy mapper.

        Args:
            model_classes: The exact list of classes supported by the loaded model.
            custom_mapping: Optional dictionary mapping item_key -> model_class_name.
        """
        self.model_classes = [c.lower().strip() for c in (model_classes or [])]
        self.custom_mapping = {k: v.lower().strip() for k, v in (custom_mapping or {}).items()}
        self.active_mappings: Dict[str, Optional[str]] = {}
        self.mapping_notes: Dict[str, str] = {}
        self._resolve_all()

    def validate_mapping(
        self,
        item_key: str,
        proposed_class: str,
    ) -> Tuple[bool, str]:
        """
        Strictly validate whether a model class name can represent a uniform item.

        Rules:
          1. The proposed class MUST exist in the loaded model's classes.
          2. The proposed class must NOT be a generic forbidden object (e.g., person, car, backpack).
          3. The proposed class must be semantically related to the uniform item.
        """
        clean_prop = proposed_class.lower().strip()

        # Rule 1: Must exist in the model's taxonomy
        if clean_prop not in self.model_classes:
            return (
                False,
                f"Class '{proposed_class}' does not exist in the loaded model's {len(self.model_classes)} classes.",
            )

        # Rule 2: Cannot be a generic non-uniform class
        if clean_prop in FORBIDDEN_GENERIC_CLASSES:
            return (
                False,
                f"Generic object '{proposed_class}' cannot be mapped to uniform item '{item_key}'.",
            )

        # Rule 3: Must be a legitimate candidate for this item
        valid_candidates = VALID_CLASS_CANDIDATES.get(item_key, [item_key])
        clean_candidates = [c.lower() for c in valid_candidates]

        if clean_prop in clean_candidates:
            return True, f"Direct match to supported uniform class '{clean_prop}'."

        # Check keyword containment for user-trained variations (e.g. 'school_shirt_blue' contains 'shirt')
        item_keywords = {
            "school_shirt": ["shirt", "polo", "blouse", "top"],
            "trousers": ["trouser", "pant", "slack"],
            "skirt": ["skirt"],
            "tie": ["tie"],
            "belt": ["belt"],
            "id_card": ["id", "lanyard", "badge_card"],
            "shoes": ["shoe", "boot", "footwear"],
            "school_badge": ["badge", "crest", "logo"],
        }
        keywords = item_keywords.get(item_key, [item_key])
        if any(kw in clean_prop for kw in keywords):
            return True, f"Semantic keyword match '{clean_prop}' for '{item_key}'."

        return (
            False,
            f"Class '{proposed_class}' does not represent uniform item '{item_key}'.",
        )

    def _resolve_all(self):
        """Resolve mappings for all default uniform items."""
        for item_key in DEFAULT_UNIFORM_ITEMS.keys():
            # Check user override first
            if item_key in self.custom_mapping:
                proposed = self.custom_mapping[item_key]
                valid, msg = self.validate_mapping(item_key, proposed)
                if valid:
                    self.active_mappings[item_key] = proposed
                    self.mapping_notes[item_key] = f"User mapped: {msg}"
                    continue
                else:
                    self.mapping_notes[item_key] = f"Rejected mapping '{proposed}': {msg}"

            # Auto-detect from valid candidates
            candidates = VALID_CLASS_CANDIDATES.get(item_key, [item_key])
            matched_candidate = None
            for cand in candidates:
                if cand.lower() in self.model_classes:
                    matched_candidate = cand.lower()
                    break

            if matched_candidate:
                self.active_mappings[item_key] = matched_candidate
                self.mapping_notes[item_key] = f"Auto-mapped to model class '{matched_candidate}'."
            else:
                self.active_mappings[item_key] = None
                self.mapping_notes[item_key] = "No corresponding class exists in active model."

    def get_mapped_class(self, item_key: str) -> Optional[str]:
        """Return the validated model class for the given item key, or None."""
        return self.active_mappings.get(item_key)

    def is_item_supported(self, item_key: str) -> bool:
        """True if the item is genuinely supported by the model."""
        return self.active_mappings.get(item_key) is not None


class UniformRuleEngine:
    """Configurable rule engine for checking detected items against requirements."""

    def __init__(
        self,
        item_configs: Optional[Dict[str, Dict[str, Any]]] = None,
        model_classes: Optional[List[str]] = None,
        custom_mapping: Optional[Dict[str, str]] = None,
    ):
        """
        Initialize the rule engine.

        Args:
            item_configs: Dictionary specifying label and default settings.
            model_classes: Class names of the loaded YOLO model.
            custom_mapping: Optional mapping between item keys and model class names.
        """
        self.item_configs = item_configs or DEFAULT_UNIFORM_ITEMS
        self.mapper = TaxonomyMapper(model_classes=model_classes, custom_mapping=custom_mapping)

    def evaluate(
        self,
        raw_detections: List[Dict[str, Any]],
        model_is_custom: bool,
        model_name: str,
        person_detected: bool = True,
        image_quality_ok: bool = True,
        requirement_levels: Optional[Dict[str, str]] = None,
        confidence_thresholds: Optional[Dict[str, float]] = None,
    ) -> UniformCheckResult:
        """
        Evaluate raw detections against configured uniform requirements.

        Args:
            raw_detections: List of dicts with 'class_name', 'confidence', 'bbox'.
            model_is_custom: Whether the loaded model is custom school weights.
            model_name: Identifier/filename of the model.
            person_detected: Whether student/person was detected.
            image_quality_ok: Whether image was readable.
            requirement_levels: Dict mapping item_key -> 'required' | 'optional' | 'disabled'.
            confidence_thresholds: Dict mapping item_key -> float.

        Returns:
            UniformCheckResult with 3-state statuses and honest explanations.
        """
        notes: List[str] = []
        evaluations: Dict[str, ItemEvaluation] = {}

        # 1. Guard against unreadable images
        if not image_quality_ok:
            return UniformCheckResult(
                overall_status=OverallStatus.UNABLE_TO_COMPLETE_CHECK,
                items={},
                summary_message="The provided image could not be processed reliably. Please upload a clear photograph.",
                is_model_custom=model_is_custom,
                model_name=model_name,
                notes=["Image quality or format is insufficient for computer vision analysis."],
            )

        # 2. Guard against no student visible in frame
        if not person_detected:
            notes.append("No student was detected in the camera view. Ensure the student is centered in frame.")
            return UniformCheckResult(
                overall_status=OverallStatus.UNABLE_TO_COMPLETE_CHECK,
                items={},
                summary_message="No student detected in the view. Please center the student in front of the camera.",
                is_model_custom=model_is_custom,
                model_name=model_name,
                notes=notes,
            )

        # Index raw detections by model class name (highest confidence wins)
        best_detections_by_class: Dict[str, Dict[str, Any]] = {}
        for det in raw_detections:
            raw_name = str(det.get("class_name", "")).strip().lower()
            conf = float(det.get("confidence", 0.0))
            bbox = det.get("bbox", None)

            if raw_name not in best_detections_by_class or conf > best_detections_by_class[raw_name]["confidence"]:
                best_detections_by_class[raw_name] = {
                    "confidence": conf,
                    "bbox": bbox,
                }

        # 3. Evaluate each configured uniform item
        for item_key, cfg in self.item_configs.items():
            label = cfg.get("label", item_key.replace("_", " ").title())

            # Determine requirement level
            req_str = "required" if cfg.get("required_by_default", False) else "optional"
            if requirement_levels and item_key in requirement_levels:
                req_str = str(requirement_levels[item_key]).lower()

            try:
                req_level = RequirementLevel(req_str)
            except ValueError:
                req_level = RequirementLevel.REQUIRED if req_str in {"true", "1", "yes"} else RequirementLevel.OPTIONAL

            # If user explicitly disabled this item, skip from active evaluation
            if req_level == RequirementLevel.DISABLED:
                continue

            min_conf = (
                confidence_thresholds.get(item_key, cfg.get("default_min_conf", 0.40))
                if confidence_thresholds
                else cfg.get("default_min_conf", 0.40)
            )

            # Check if this item is mapped to a genuine class supported by the model
            mapped_class = self.mapper.get_mapped_class(item_key)
            class_supported = mapped_class is not None

            if not class_supported:
                # Model cannot evaluate this item
                status = ItemStatus.UNABLE_TO_VERIFY
                confidence_val = None
                box_val = None

                if not model_is_custom:
                    reason = (
                        f"Active model '{model_name}' (generic COCO) does not include a class for '{label}'. "
                        "Pretrained weights only recognize general objects (person, tie). "
                        "To verify this item, train a custom model with a school uniform dataset and place it in 'models/best.pt'."
                    )
                else:
                    reason = (
                        f"Custom model '{model_name}' does not contain a class for '{label}'. "
                        f"Trained classes in this model: [{', '.join(self.mapper.model_classes[:10])}]."
                    )
            else:
                # Class IS supported by the model - check detections
                detection = best_detections_by_class.get(mapped_class)

                if detection and detection["confidence"] >= min_conf:
                    status = ItemStatus.DETECTED
                    confidence_val = detection["confidence"]
                    box_val = detection["bbox"]
                    reason = (
                        f"Detected via class '{mapped_class}' with {confidence_val * 100:.1f}% confidence "
                        f"(threshold: {min_conf * 100:.0f}%)."
                    )
                elif detection and detection["confidence"] < min_conf:
                    status = ItemStatus.UNABLE_TO_VERIFY
                    confidence_val = detection["confidence"]
                    box_val = detection["bbox"]
                    reason = (
                        f"Weak match for '{mapped_class}' found ({confidence_val * 100:.1f}%), but confidence "
                        f"is below the required {min_conf * 100:.0f}% threshold. Human verification recommended."
                    )
                else:
                    # Model CAN detect this item and person is in frame, but no detection found
                    status = ItemStatus.NOT_DETECTED
                    confidence_val = None
                    box_val = None
                    reason = (
                        f"No '{mapped_class}' was detected above the {min_conf * 100:.0f}% confidence threshold. "
                        "Confirm the item is worn visibly. (Note: detector limitation or lighting may cause missed detections; human confirmation recommended)."
                    )

            evaluations[item_key] = ItemEvaluation(
                item_key=item_key,
                label=label,
                status=status,
                requirement_level=req_level,
                mapped_model_class=mapped_class,
                is_class_supported_by_model=class_supported,
                confidence=confidence_val,
                min_confidence_required=min_conf,
                reason=reason,
                bounding_box=box_val,
            )

        # 4. Compute overall status
        required_items = [item for item in evaluations.values() if item.requirement_level == RequirementLevel.REQUIRED]
        total_req = len(required_items)
        passed_req = sum(1 for item in required_items if item.status == ItemStatus.DETECTED)
        missing_req = sum(1 for item in required_items if item.status == ItemStatus.NOT_DETECTED)
        uncertain_req = sum(1 for item in required_items if item.status == ItemStatus.UNABLE_TO_VERIFY)
        uncertain_total = sum(1 for item in evaluations.values() if item.status == ItemStatus.UNABLE_TO_VERIFY)

        if not model_is_custom:
            notes.append(
                "Running with Generic Pretrained Model (COCO baseline). "
                "School-specific items (Shirt, Trousers, Skirt, Badge, etc.) are honestly reported as UNABLE TO VERIFY "
                "because they are absent from COCO training weights. Add 'models/best.pt' to enable full school verification."
            )

        if total_req == 0:
            overall_status = OverallStatus.PRELIMINARY_CHECK_COMPLETED
            summary = "No items are marked as required. All active items assessed."
        elif missing_req > 0:
            overall_status = OverallStatus.SOME_ITEMS_NEED_VERIFICATION
            summary = (
                f"{missing_req} required uniform item(s) were not detected in view. "
                "Manual inspection is advised."
            )
        elif uncertain_req > 0:
            overall_status = OverallStatus.SOME_ITEMS_NEED_VERIFICATION
            summary = (
                f"{uncertain_req} required uniform item(s) could not be verified automatically by the active model. "
                "Human verification is needed."
            )
        else:
            overall_status = OverallStatus.PRELIMINARY_CHECK_COMPLETED
            summary = f"All {total_req} required uniform items were successfully detected and verified."

        return UniformCheckResult(
            overall_status=overall_status,
            items=evaluations,
            summary_message=summary,
            is_model_custom=model_is_custom,
            model_name=model_name,
            model_status=MODEL_STATUS_CUSTOM if model_is_custom else MODEL_STATUS_PRETRAINED,
            detected_classes_count=len(best_detections_by_class),
            total_required=total_req,
            passed_required=passed_req,
            uncertain_items_count=uncertain_total,
            notes=notes,
        )
