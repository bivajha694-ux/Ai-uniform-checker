"""Automated tests for Uniform Verification Rule Engine and Taxonomy Mapper.

Validates model-class validation, taxonomy mapping rules, 3-state classification,
configurable requirement levels (Required, Optional, Disabled), and handling
of generic vs custom YOLO models.
"""

import unittest
from uniform_rules import (
    UniformRuleEngine,
    TaxonomyMapper,
    ItemStatus,
    OverallStatus,
    RequirementLevel,
)
from config import DEFAULT_UNIFORM_ITEMS


class TestTaxonomyMapper(unittest.TestCase):
    """Test suite for strict model taxonomy and class mapping validation."""

    def test_valid_custom_model_classes_mapped_properly(self):
        """Test that genuine uniform classes in the model are correctly mapped."""
        model_classes = ["school_shirt", "trousers", "tie", "school_badge"]
        mapper = TaxonomyMapper(model_classes=model_classes)

        self.assertTrue(mapper.is_item_supported("school_shirt"))
        self.assertEqual(mapper.get_mapped_class("school_shirt"), "school_shirt")
        self.assertTrue(mapper.is_item_supported("trousers"))
        self.assertEqual(mapper.get_mapped_class("trousers"), "trousers")
        self.assertTrue(mapper.is_item_supported("tie"))
        self.assertEqual(mapper.get_mapped_class("tie"), "tie")
        # Skirt is not in model
        self.assertFalse(mapper.is_item_supported("skirt"))
        self.assertIsNone(mapper.get_mapped_class("skirt"))

    def test_generic_classes_strictly_rejected(self):
        """Test that non-uniform objects (person, car, backpack) cannot be mapped to uniform items."""
        model_classes = ["person", "car", "backpack", "tie"]
        mapper = TaxonomyMapper(model_classes=model_classes)

        # Attempt to map 'person' to 'school_shirt'
        valid, msg = mapper.validate_mapping("school_shirt", "person")
        self.assertFalse(valid)
        self.assertIn("Generic object", msg)

        # Attempt to map 'backpack' to 'trousers'
        valid, msg = mapper.validate_mapping("trousers", "backpack")
        self.assertFalse(valid)
        self.assertIn("Generic object", msg)

    def test_nonexistent_class_rejected(self):
        """Test that a class name not in the loaded model is rejected."""
        model_classes = ["school_shirt", "tie"]
        mapper = TaxonomyMapper(model_classes=model_classes)

        valid, msg = mapper.validate_mapping("shoes", "fancy_shoes")
        self.assertFalse(valid)
        self.assertIn("does not exist in the loaded model", msg)

    def test_valid_semantic_alias_accepted(self):
        """Test that acceptable custom variations (e.g. 'polo' or 'blouse' for shirt) are accepted."""
        model_classes = ["polo", "slacks", "crest"]
        mapper = TaxonomyMapper(model_classes=model_classes)

        valid, _ = mapper.validate_mapping("school_shirt", "polo")
        self.assertTrue(valid)

        valid, _ = mapper.validate_mapping("trousers", "slacks")
        self.assertTrue(valid)

        valid, _ = mapper.validate_mapping("school_badge", "crest")
        self.assertTrue(valid)


class TestUniformRules(unittest.TestCase):
    """Test suite for school uniform verification rules."""

    def setUp(self):
        self.full_custom_classes = [
            "school_shirt", "trousers", "skirt", "tie",
            "belt", "id_card", "shoes", "school_badge"
        ]

    def test_all_required_items_detected(self):
        """Test when all required items meet or exceed confidence threshold."""
        engine = UniformRuleEngine(
            item_configs=DEFAULT_UNIFORM_ITEMS,
            model_classes=self.full_custom_classes,
        )

        raw_detections = [
            {"class_name": "school_shirt", "confidence": 0.88, "bbox": [100, 150, 300, 450]},
            {"class_name": "trousers", "confidence": 0.92, "bbox": [120, 450, 280, 800]},
        ]

        result = engine.evaluate(
            raw_detections=raw_detections,
            model_is_custom=True,
            model_name="best.pt",
            person_detected=True,
            image_quality_ok=True,
            requirement_levels={"school_shirt": "required", "trousers": "required", "tie": "optional"},
        )

        self.assertEqual(result.overall_status, OverallStatus.PRELIMINARY_CHECK_COMPLETED)
        self.assertEqual(result.items["school_shirt"].status, ItemStatus.DETECTED)
        self.assertEqual(result.items["trousers"].status, ItemStatus.DETECTED)
        self.assertTrue(result.is_successful)

    def test_required_item_not_detected_with_custom_model(self):
        """Test missing required item when custom model genuinely supports it."""
        engine = UniformRuleEngine(
            item_configs=DEFAULT_UNIFORM_ITEMS,
            model_classes=self.full_custom_classes,
        )

        raw_detections = [
            {"class_name": "school_shirt", "confidence": 0.85, "bbox": [100, 150, 300, 450]},
        ]

        result = engine.evaluate(
            raw_detections=raw_detections,
            model_is_custom=True,
            model_name="best.pt",
            person_detected=True,
            image_quality_ok=True,
            requirement_levels={"school_shirt": "required", "trousers": "required"},
        )

        self.assertEqual(result.overall_status, OverallStatus.SOME_ITEMS_NEED_VERIFICATION)
        self.assertEqual(result.items["school_shirt"].status, ItemStatus.DETECTED)
        self.assertEqual(result.items["trousers"].status, ItemStatus.NOT_DETECTED)
        self.assertFalse(result.is_successful)

    def test_generic_model_reports_unable_to_verify_for_unsupported_classes(self):
        """Test that generic COCO weights report UNABLE TO VERIFY for shirts, trousers, and skirts."""
        engine = UniformRuleEngine(
            item_configs=DEFAULT_UNIFORM_ITEMS,
            model_classes=["person", "tie"],  # COCO subset
        )

        raw_detections = [
            {"class_name": "person", "confidence": 0.95, "bbox": [50, 50, 400, 900]},
            {"class_name": "tie", "confidence": 0.70, "bbox": [180, 220, 220, 350]},
        ]

        result = engine.evaluate(
            raw_detections=raw_detections,
            model_is_custom=False,
            model_name="yolov8n.pt",
            person_detected=True,
            image_quality_ok=True,
            requirement_levels={"school_shirt": "required", "trousers": "required", "tie": "optional"},
        )

        # Tie is supported in COCO and was detected
        self.assertEqual(result.items["tie"].status, ItemStatus.DETECTED)
        # Shirt and trousers are NOT in COCO -> UNABLE TO VERIFY
        self.assertEqual(result.items["school_shirt"].status, ItemStatus.UNABLE_TO_VERIFY)
        self.assertEqual(result.items["trousers"].status, ItemStatus.UNABLE_TO_VERIFY)
        self.assertIn("generic COCO", result.items["school_shirt"].reason)

    def test_partial_custom_model(self):
        """Test when custom model was trained on shirt and tie, but not trousers or skirt."""
        partial_classes = ["school_shirt", "tie"]
        engine = UniformRuleEngine(
            item_configs=DEFAULT_UNIFORM_ITEMS,
            model_classes=partial_classes,
        )

        raw_detections = [
            {"class_name": "school_shirt", "confidence": 0.80, "bbox": [100, 100, 300, 400]},
        ]

        result = engine.evaluate(
            raw_detections=raw_detections,
            model_is_custom=True,
            model_name="best.pt",
            person_detected=True,
            image_quality_ok=True,
            requirement_levels={"school_shirt": "required", "trousers": "required"},
        )

        self.assertEqual(result.items["school_shirt"].status, ItemStatus.DETECTED)
        # Trousers was not in the partial custom model
        self.assertEqual(result.items["trousers"].status, ItemStatus.UNABLE_TO_VERIFY)
        self.assertIn("does not contain a class for 'Trousers", result.items["trousers"].reason)

    def test_disabled_item_is_excluded(self):
        """Test that disabled items are not evaluated or included in results."""
        engine = UniformRuleEngine(
            item_configs=DEFAULT_UNIFORM_ITEMS,
            model_classes=self.full_custom_classes,
        )

        result = engine.evaluate(
            raw_detections=[],
            model_is_custom=True,
            model_name="best.pt",
            person_detected=True,
            image_quality_ok=True,
            requirement_levels={"skirt": "disabled", "school_shirt": "required"},
        )

        self.assertNotIn("skirt", result.items)
        self.assertIn("school_shirt", result.items)

    def test_optional_item_missing_does_not_fail_overall_check(self):
        """Test that an optional item that is missing does not cause overall check to fail."""
        engine = UniformRuleEngine(
            item_configs=DEFAULT_UNIFORM_ITEMS,
            model_classes=self.full_custom_classes,
        )

        raw_detections = [
            {"class_name": "school_shirt", "confidence": 0.85, "bbox": [100, 150, 300, 450]},
        ]

        result = engine.evaluate(
            raw_detections=raw_detections,
            model_is_custom=True,
            model_name="best.pt",
            person_detected=True,
            image_quality_ok=True,
            requirement_levels={"school_shirt": "required", "tie": "optional", "trousers": "disabled"},
        )

        self.assertEqual(result.overall_status, OverallStatus.PRELIMINARY_CHECK_COMPLETED)
        self.assertEqual(result.items["school_shirt"].status, ItemStatus.DETECTED)
        self.assertEqual(result.items["tie"].status, ItemStatus.NOT_DETECTED)
        self.assertTrue(result.is_successful)

    def test_no_person_detected(self):
        """Test when no person/student is identified in frame."""
        engine = UniformRuleEngine(
            item_configs=DEFAULT_UNIFORM_ITEMS,
            model_classes=self.full_custom_classes,
        )

        result = engine.evaluate(
            raw_detections=[],
            model_is_custom=True,
            model_name="best.pt",
            person_detected=False,
            image_quality_ok=True,
        )

        self.assertEqual(result.overall_status, OverallStatus.UNABLE_TO_COMPLETE_CHECK)
        self.assertIn("No student detected", result.summary_message)


if __name__ == "__main__":
    unittest.main()
