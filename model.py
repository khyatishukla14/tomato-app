import json
from pathlib import Path
import keras
import numpy as np

HERE = Path(__file__).parent
model = keras.models.load_model(HERE / "tomato_model_v1.keras")
with open(HERE / "class_names.json") as f:
    class_names = json.load(f)

def predict_leaf(path, cutoff=0.8):
    try:
        img_resize = keras.utils.load_img(path, target_size=(224, 224))
        img_arr = keras.utils.img_to_array(img_resize)
        img = np.expand_dims(img_arr, axis=0)
        leaf = model.predict(img, verbose=0)
        pred = np.argmax(leaf)
        confidence = float(np.max(leaf))
        if confidence < cutoff:
            return "uncertain", confidence
        return class_names[pred], confidence
    except Exception as e:
        print("predict_leaf error:", e)
        return "could not read image", 0.0