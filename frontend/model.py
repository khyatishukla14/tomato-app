"""
Model module for Tomato Leaf Disease Detector.

Provides load() and predict() functions. Runs in demo mode if model files
are not found, otherwise loads a real TensorFlow model.
"""

import os
import time
import hashlib
from pathlib import Path

# Module-level state
DEMO_MODE = True
_model = None
_class_names = None
_BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
_MODEL_PATH = _BACKEND_DIR / "tomato_model_v1.keras"
_CLASSES_PATH = _BACKEND_DIR / "class_names.json"

# Default class names (10 classes, each prefixed with "Tomato___")
_DEFAULT_CLASSES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]


def load() -> None:
    """
    Called once at startup. Attempts to load the TensorFlow model and class names.
    Sets DEMO_MODE = False on success, otherwise stays in demo mode.
    """
    global DEMO_MODE, _model, _class_names

    if _MODEL_PATH.exists() and _CLASSES_PATH.exists():
        try:
            # Import TensorFlow only when needed
            import tensorflow as tf
            import json

            _model = tf.keras.models.load_model(_MODEL_PATH)
            with open(_CLASSES_PATH, "r", encoding="utf-8") as f:
                _class_names = json.load(f)

            DEMO_MODE = False
        except Exception as e:
            # If loading fails for any reason, fall back to demo mode
            print(f"Model loading failed: {e}")
            DEMO_MODE = True
            _model = None
            _class_names = None
    else:
        DEMO_MODE = True
        _model = None
        _class_names = None


def pretty(name: str) -> str:
    """
    Convert a class name like "Tomato___Early_blight" to "Early blight".
    """
    # Remove the "Tomato___" prefix if present
    if name.startswith("Tomato___"):
        name = name[len("Tomato___"):]
    # Replace underscores with spaces
    return name.replace("_", " ")


def predict(image_path: str) -> tuple[str, float]:
    """
    Predict the disease class for the given image.

    Args:
        image_path: Path to the image file.

    Returns:
        Tuple of (display_label, confidence) where confidence is between 0 and 1.

    Raises:
        Exception: If the image cannot be read.
    """
    if DEMO_MODE:
        return _demo_predict(image_path)
    else:
        return _real_predict(image_path)


def _demo_predict(image_path: str) -> tuple[str, float]:
    """
    Demo mode prediction: returns a repeatable fake result based on file hash.
    """
    # Verify file exists and is readable
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        raise Exception(f"Image file not found: {image_path}")

    try:
        # Read file to verify it's readable
        with open(path, "rb") as f:
            data = f.read()
    except Exception as e:
        raise Exception(f"Cannot read image: {e}")

    # Use hash of file content for repeatable results
    file_hash = hashlib.md5(data).hexdigest()
    # Use first 8 chars of hash as seed for deterministic selection
    seed = int(file_hash[:8], 16)

    # Pick a class and confidence deterministically
    class_idx = seed % len(_DEFAULT_CLASSES)
    # Confidence between 0.65 and 0.99
    confidence = 0.65 + (seed % 35) / 100.0

    # Simulate model inference delay
    time.sleep(0.5)

    display_label = pretty(_DEFAULT_CLASSES[class_idx])
    return display_label, confidence


def _real_predict(image_path: str) -> tuple[str, float]:
    """
    Real model prediction using TensorFlow.
    """
    import numpy as np
    from PIL import Image

    if _model is None or _class_names is None:
        raise Exception("Model not loaded. Call load() first.")

    # Verify file exists and is readable
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        raise Exception(f"Image file not found: {image_path}")

    try:
        # Load and preprocess image
        img = Image.open(path)
        # Convert to RGB if needed (handles RGBA, grayscale, etc.)
        if img.mode != "RGB":
            img = img.convert("RGB")
        # Resize to 224x224
        img = img.resize((224, 224), Image.Resampling.LANCZOS)
        # Convert to float32 array
        img_array = np.array(img, dtype=np.float32)
        # Add batch dimension: (1, 224, 224, 3)
        img_array = np.expand_dims(img_array, axis=0)
        # Note: preprocessing (normalization) is assumed to be inside the model
    except Exception as e:
        raise Exception(f"Cannot process image: {e}")

    try:
        # Run prediction
        predictions = _model.predict(img_array, verbose=0)
        # Get top class
        top_idx = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][top_idx])
        class_name = _class_names[top_idx]
        display_label = pretty(class_name)
        return display_label, confidence
    except Exception as e:
        raise Exception(f"Prediction failed: {e}")