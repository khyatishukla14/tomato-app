import json
from pathlib import Path
import keras
import numpy as np

HERE = Path(__file__).parent
model = None
class_names = None

def load():
    """Load the trained model and class names. Call once when the app starts."""
    global model, class_names
    model = keras.models.load_model(HERE / "tomato_model_v1.keras")
    with open(HERE / "class_names.json") as f:
        class_names = json.load(f)

def predict(path, cutoff=0.8):
    """Return (label, confidence). Raises an error if the image can't be read."""
    img_resize = keras.utils.load_img(path, target_size=(224, 224), interpolation="bilinear")
    img_arr = keras.utils.img_to_array(img_resize)
    img = np.expand_dims(img_arr, axis=0)
    leaf = model.predict(img, verbose=0)
    pred = np.argmax(leaf)
    confidence = float(np.max(leaf))
    if confidence < cutoff:
        return "Uncertain", confidence
    # "Tomato___Early_blight" -> "Early blight"
    label = class_names[pred].removeprefix("Tomato___").replace("_", " ")
    return label, confidence
