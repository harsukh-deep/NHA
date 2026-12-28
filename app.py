from flask import Flask, render_template, request, url_for
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
import cv2
import os
import time
import requests
import joblib

app = Flask(__name__)

GROQ_API_KEY = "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"  

model = tf.keras.models.load_model("model.h5")

dummy = np.zeros((1, 224, 224, 3))
model.predict(dummy)

classes = ['glioma', 'meningioma', 'notumor', 'pituitary']

label_map = {
    "glioma": "Glioma Tumor",
    "meningioma": "Meningioma Tumor",
    "pituitary": "Pituitary Tumor",
    "notumor": "No Tumor Detected",
    "uncertain": "Uncertain (Needs Review)"
}


def preprocess_image(image):
    image = image.resize((224, 224))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image


def make_gradcam_pp(img_array, model):
    base_model = model.layers[0]

    last_conv_layer = None
    for layer in reversed(base_model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer
            break

    grad_model = tf.keras.models.Model(
        inputs=base_model.input,
        outputs=last_conv_layer.output
    )

    with tf.GradientTape() as tape:
        conv_outputs = grad_model(img_array)
        tape.watch(conv_outputs)

        x = conv_outputs
        for layer in model.layers[1:]:
            x = layer(x)

        predictions = x
        class_idx = tf.argmax(predictions[0])
        score = predictions[:, class_idx]

    grads = tape.gradient(score, conv_outputs)

    conv_outputs = conv_outputs[0]
    grads = grads[0]

    weights = tf.reduce_mean(grads, axis=(0, 1))
    heatmap = tf.reduce_sum(weights * conv_outputs, axis=-1)

    heatmap = tf.maximum(heatmap, 0).numpy()

    if np.max(heatmap) != 0:
        heatmap /= np.max(heatmap)

    return heatmap

risk_model = joblib.load("risk_model.pkl")


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/module1")
def module1():
    return render_template("module1.html")

@app.route("/predict_risk", methods=["POST"])
def predict_risk():
    try:
        data = request.form

        values = [[
            float(data["age"]),
            float(data["sex"]),
            float(data["cp"]),
            float(data["trestbps"]),
            float(data["chol"]),
            float(data["fbs"]),
            float(data["restecg"]),
            float(data["thalach"]),
            float(data["exang"]),
            float(data["oldpeak"]),
            float(data["slope"]),
            float(data["ca"]),
            float(data["thal"])
        ]]

        
        columns = [
            "age","sex","cp","trestbps","chol","fbs",
            "restecg","thalach","exang","oldpeak",
            "slope","ca","thal"
        ]

        features_df = pd.DataFrame(values, columns=columns)

        prediction_raw = risk_model.predict(features_df)[0]
        probability = risk_model.predict_proba(features_df)[0][0]
        prediction = 1 - prediction_raw
        if probability < 0.40:
            level = "Low"
        elif probability < 0.70:
            level = "Medium"
        else:
            level = "High"

        return {
            "prediction": int(prediction),
            "probability": round(probability * 100, 2),
            "level": level
        }

    except Exception as e:
        print("MODULE1 ERROR:", e)
        return {"error": "Prediction failed"}

@app.route("/module2", methods=["GET", "POST"])
def module2():
    result = None
    confidence = None
    heatmap_url = None

    if request.method == "POST":
        file = request.files.get("file")

        if file:
            try:
                img = Image.open(file).convert("RGB")
                processed = preprocess_image(img)

                prediction = model.predict(processed)

                pred_index = np.argmax(prediction)
                confidence = float(np.max(prediction))
                raw_result = classes[pred_index]

                if confidence < 0.80:
                    raw_result = "notumor"
                elif raw_result != "notumor" and confidence < 0.90:
                    raw_result = "uncertain"

                result = label_map.get(raw_result, raw_result)

                if raw_result not in ["notumor", "uncertain"]:
                    heatmap = make_gradcam_pp(processed, model)
                    heatmap = cv2.resize(heatmap, (224, 224))
                    heatmap = np.uint8(255 * heatmap)

                    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

                    original = np.array(img.resize((224, 224)))
                    overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

                    filename = f"heatmap_{int(time.time())}.jpg"
                    filepath = os.path.join("static", filename)

                    cv2.imwrite(filepath, overlay)
                    heatmap_url = url_for("static", filename=filename)

            except Exception as e:
                print("MODULE2 ERROR:", e)

    return render_template(
        "index.html",
        result=result,
        confidence=round(confidence * 100, 2) if confidence else None,
        heatmap=heatmap_url
    )


@app.route("/module3")
def module3():
    return render_template("module3.html")


@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message")

    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    emergency_keywords = ["chest pain", "stroke", "unconscious", "severe bleeding"]

    if any(word in user_message.lower() for word in emergency_keywords):
        return {
            "reply": "This may be a medical emergency. Please seek immediate medical attention."
        }

    payload = {
        "model": "openai/gpt-oss-120b",
        "messages": [
            {
                "role": "system",
                "content": """
You are an AI-powered clinical assistant integrated with a health prediction system.

Capabilities:
- Interpret symptoms from user messages
- Explain risk prediction results (if provided)
- Provide general health guidance
- Suggest next steps and urgency level

If the user provides a risk score (e.g., "My heart disease risk is High (78%)"):

1. Explain what the risk level means
2. Suggest lifestyle improvements
3. Recommend consulting a doctor if needed
4. Mention urgency (Low / Medium / High)
5. Ask one follow-up question

For general queries:
1. Suggest possible causes (NOT diagnosis)
2. Provide next steps
3. Mention urgency
4. Ask one follow-up question

Rules:
- DO NOT give diagnosis
- DO NOT prescribe medicines
- Keep responses simple
- Use headings and bullet points
- Always include: "This is not a medical diagnosis."
"""
            },
            {
                "role": "user",
                "content": user_message
            }
        ]
    }

    try:
        res = requests.post(url, headers=headers, json=payload)
        data = res.json()

        if "choices" not in data:
            return {"reply": "API Error: " + str(data)}

        reply = data["choices"][0]["message"]["content"]

        return {"reply": reply}

    except Exception as e:
        print("CHAT ERROR:", e)
        return {"reply": "Server error occurred."}

if __name__ == "__main__":
    app.run(debug=True)