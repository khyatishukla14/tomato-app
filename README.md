# Tomato Leaf Disease Detector

A desktop app that identifies diseases from a photo of a tomato leaf. Choose an image, click **Predict**, and the app shows the most likely disease and how confident the model is. Every prediction is saved, so you can look back at it in the **History** tab.

## The model

The model is an image classifier built on MobileNetV2. It reached about 92% validation accuracy after 15 epochs.

![Training and validation accuracy](backend/accuracy_curve.png)

It recognises nine diseases and pests, plus healthy leaves:

- Bacterial spot
- Early blight
- Late blight
- Leaf mold
- Septoria leaf spot
- Two-spotted spider mite
- Target spot
- Tomato yellow leaf curl virus
- Tomato mosaic virus
- Healthy

## Limitations

The model only knows these ten classes, so it can give a wrong answer for other plants, other diseases or unclear photos. Use a clear, well-lit photo of a single leaf, and don't rely on the result alone for treatment decisions.
