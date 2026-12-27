import gradio as gr
import os
import gradio as gr
import tensorflow as tf
import numpy as np
import json
from PIL import Image

model = tf.keras.models.load_model("model/model/waste_model_final.keras")

with open("model/model/class_names.json", "r") as f:
    classes = json.load(f)

def predict_waste(image):
    if image is None:
        return "Please upload an image."

    image = image.convert("RGB").resize((128, 128))
    image = np.array(image, dtype="float32") / 255.0
    image = np.expand_dims(image, axis=0)

    prediction = model.predict(image, verbose=0)[0]
    index = np.argmax(prediction)
    confidence = float(prediction[index]) * 100

    if confidence < 60:
        return f"Prediction Uncertain\nConfidence: {confidence:.2f}%"

    waste_type = classes[index]

    dustbins = {
        "battery": "Authorized Battery Collection Point",
        "glass": "Glass Recycling Bin",
        "metal": "Metal Recycling Bin",
        "organic": "Green Bin - Wet Waste",
        "paper": "Paper Recycling Bin",
        "plastic": "Plastic Recycling Bin"
    }

    return f"Waste: {waste_type.title()}\nConfidence: {confidence:.2f}%\nDisposal: {dustbins.get(waste_type, 'Check locally')}"

app = gr.Interface(
    fn=predict_waste,
    inputs=gr.Image(type="pil"),
    outputs=gr.Textbox(label="Waste Analysis"),
    title="Smart Waste AI Assistant",
    description="Upload a clear waste image for classification."
)

app.launch()
 sever_name='0.0.0.0',
 server_port=int(os.environ.get('PORT',
 10000))                               
