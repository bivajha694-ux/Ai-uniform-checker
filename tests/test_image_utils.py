"""Automated tests for Image Processing and Detection Utilities.

Validates image normalization, format validation, model taxonomy inspection,
and bounding box rendering.
"""

import unittest
from PIL import Image
import numpy as np
from detector import (
    validate_image,
    inspect_model_taxonomy,
    render_annotations,
    Detection,
)


class DummyYOLOModel:
    """Mock YOLO model for testing taxonomy inspection."""
    def __init__(self, names_dict):
        self.names = names_dict


class TestImageUtils(unittest.TestCase):
    """Test suite for image utilities and computer vision helpers."""

    def test_validate_valid_pil_image(self):
        """Test that a valid PIL RGB image is recognized and validated."""
        img = Image.new("RGB", (200, 200), color=(100, 150, 200))
        is_valid, processed_img, error_msg = validate_image(img)
        self.assertTrue(is_valid)
        self.assertIsNotNone(processed_img)
        self.assertIsNone(error_msg)
        self.assertEqual(processed_img.size, (200, 200))

    def test_validate_valid_numpy_image(self):
        """Test that a valid numpy array is recognized and converted to RGB PIL."""
        arr = np.zeros((100, 100, 3), dtype=np.uint8)
        is_valid, processed_img, error_msg = validate_image(arr)
        self.assertTrue(is_valid)
        self.assertIsNotNone(processed_img)
        self.assertEqual(processed_img.size, (100, 100))

    def test_validate_undersized_image(self):
        """Test that an excessively small image is rejected."""
        img = Image.new("RGB", (10, 10), color="white")
        is_valid, processed_img, error_msg = validate_image(img)
        self.assertFalse(is_valid)
        self.assertIn("too small", error_msg)

    def test_validate_none_image(self):
        """Test rejection of None image input."""
        is_valid, processed_img, error_msg = validate_image(None)
        self.assertFalse(is_valid)
        self.assertIn("No image was provided", error_msg)

    def test_inspect_model_taxonomy_coco(self):
        """Test detection of generic COCO model taxonomy and unsupported items."""
        coco_names = {0: "person", 1: "bicycle", 2: "car", 27: "tie"}
        model = DummyYOLOModel(coco_names)
        is_custom, class_list, supported_items, unsupported_items = inspect_model_taxonomy(model)
        self.assertFalse(is_custom)
        self.assertIn("person", class_list)
        self.assertIn("tie", class_list)
        # Tie is supported
        self.assertIn("Necktie", supported_items)
        # Shirt and trousers are unsupported
        self.assertIn("School Shirt / Top", unsupported_items)
        self.assertIn("Trousers / Pants", unsupported_items)

    def test_inspect_model_taxonomy_custom_school(self):
        """Test detection of school-uniform trained model taxonomy."""
        school_names = {
            0: "school_shirt",
            1: "trousers",
            2: "skirt",
            3: "tie",
            4: "school_badge",
        }
        model = DummyYOLOModel(school_names)
        is_custom, class_list, supported_items, unsupported_items = inspect_model_taxonomy(model)
        self.assertTrue(is_custom)
        self.assertIn("school_badge", class_list)
        self.assertIn("School Shirt / Top", supported_items)
        self.assertIn("Trousers / Pants", supported_items)

    def test_render_annotations_empty_detections(self):
        """Test rendering annotations with no detections returns image copy."""
        img = Image.new("RGB", (100, 100), color="white")
        annotated = render_annotations(img, [])
        self.assertEqual(annotated.size, (100, 100))

    def test_render_annotations_with_detections(self):
        """Test rendering annotations draws boxes without raising exceptions."""
        img = Image.new("RGB", (300, 300), color="gray")
        detections = [
            Detection(class_id=0, class_name="school_shirt", confidence=0.85, bbox=(50, 50, 250, 200)),
            Detection(class_id=1, class_name="person", confidence=0.95, bbox=(20, 20, 280, 290)),
        ]
        annotated = render_annotations(img, detections)
        self.assertEqual(annotated.size, (300, 300))
        self.assertIsInstance(annotated, Image.Image)


if __name__ == "__main__":
    unittest.main()
