"""Configuration settings for the AI Uniform Check System.

Defines default uniform items, detection thresholds, model file paths,
supported image formats, and visual style constants.
"""

from pathlib import Path
from typing import Dict, Any

# Base directories
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

# Default Model Configuration
# - Default custom model path: models/best.pt (for school-trained weights)
# - Fallback pretrained model: yolov8n.pt (standard Ultralytics COCO model)
DEFAULT_CUSTOM_MODEL_PATH = MODELS_DIR / "best.pt"
DEFAULT_PRETRAINED_MODEL_NAME = "yolov8n.pt"

# Supported Uniform Classes in the custom school uniform taxonomy
# Maps canonical item keys to human-readable names and descriptions
DEFAULT_UNIFORM_ITEMS: Dict[str, Dict[str, Any]] = {
    "school_shirt": {
        "label": "School Shirt / Top",
        "description": "Standard school uniform button-down shirt, polo, or blouse",
        "required_by_default": True,
        "default_min_conf": 0.40,
        "body_zone": "upper_body",
    },
    "trousers": {
        "label": "Trousers / Pants",
        "description": "Standard tailored trousers or formal pants",
        "required_by_default": True,
        "default_min_conf": 0.40,
        "body_zone": "lower_body",
    },
    "skirt": {
        "label": "Skirt",
        "description": "School uniform pleated or standard skirt",
        "required_by_default": False,
        "default_min_conf": 0.40,
        "body_zone": "lower_body",
    },
    "tie": {
        "label": "Necktie",
        "description": "School necktie or bow",
        "required_by_default": False,
        "default_min_conf": 0.35,
        "body_zone": "chest",
    },
    "belt": {
        "label": "Uniform Belt",
        "description": "Formal leather or dark uniform belt",
        "required_by_default": False,
        "default_min_conf": 0.35,
        "body_zone": "waist",
    },
    "id_card": {
        "label": "Student ID Card / Lanyard",
        "description": "Visible identification badge or lanyard card",
        "required_by_default": False,
        "default_min_conf": 0.30,
        "body_zone": "chest",
    },
    "shoes": {
        "label": "Formal Shoes",
        "description": "Standard polished black or dark uniform shoes",
        "required_by_default": False,
        "default_min_conf": 0.40,
        "body_zone": "feet",
    },
    "school_badge": {
        "label": "School Crest / Badge",
        "description": "Embroidered or pinned official school crest",
        "required_by_default": False,
        "default_min_conf": 0.30,
        "body_zone": "chest",
    },
}

# Legitimate candidate class names for each uniform item when trained in custom models.
# Only genuine clothing/uniform labels are allowed. Generic objects (car, dog, person)
# can NEVER be mapped to uniform items.
VALID_CLASS_CANDIDATES: Dict[str, list[str]] = {
    "school_shirt": ["school_shirt", "uniform_shirt", "shirt", "blouse", "polo", "top", "uniform_top"],
    "trousers": ["trousers", "pants", "uniform_pants", "slacks", "formal_pants"],
    "skirt": ["skirt", "uniform_skirt", "pleated_skirt"],
    "tie": ["tie", "necktie", "school_tie", "bow_tie"],
    "belt": ["belt", "uniform_belt", "leather_belt"],
    "id_card": ["id_card", "id", "badge_card", "lanyard", "student_id", "identity_card"],
    "shoes": ["shoes", "formal_shoes", "school_shoes", "leather_shoes", "footwear"],
    "school_badge": ["school_badge", "badge", "crest", "school_crest", "school_logo", "logo"],
}

# Model status identifiers
MODEL_STATUS_CUSTOM = "custom"
MODEL_STATUS_PRETRAINED = "pretrained"
MODEL_STATUS_MISSING = "missing"
MODEL_STATUS_ERROR = "error"

# Mapping common alias names from various YOLO datasets to canonical keys
CLASS_NAME_ALIASES: Dict[str, str] = {
    "shirt": "school_shirt",
    "school_shirt": "school_shirt",
    "uniform_shirt": "school_shirt",
    "blouse": "school_shirt",
    "polo": "school_shirt",
    "trousers": "trousers",
    "pants": "trousers",
    "jeans": "trousers",
    "skirt": "skirt",
    "tie": "tie",
    "necktie": "tie",
    "belt": "belt",
    "id_card": "id_card",
    "id": "id_card",
    "badge": "school_badge",
    "school_badge": "school_badge",
    "crest": "school_badge",
    "shoes": "shoes",
    "footwear": "shoes",
    "sneakers": "shoes",
}

# Image Input Settings
SUPPORTED_IMAGE_TYPES = ["jpg", "jpeg", "png", "webp"]
MAX_IMAGE_SIZE_MB = 10

# UI Theme Color Palette (Navy, Royal Blue, Soft Gray, White)
THEME_COLORS = {
    "primary": "#1E3A8A",       # Deep Navy Blue
    "primary_light": "#3B82F6", # Bright Accent Blue
    "secondary": "#0F172A",     # Dark Slate
    "background": "#F8FAFC",    # Off-white / Soft light gray
    "card_bg": "#FFFFFF",       # Pure white
    "border": "#E2E8F0",        # Subtle light gray border
    "success": "#16A34A",       # Green for detected
    "warning": "#D97706",       # Amber for needs verification
    "danger": "#DC2626",        # Red for not detected
    "neutral": "#64748B",       # Gray for unable to verify
}

