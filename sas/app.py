from flask import Flask, render_template, request
import numpy as np
import os
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
from tensorflow.keras.models import load_model, model_from_json
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
from PIL import Image

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# -----------------------------
# LOAD IMAGE MODEL
# -----------------------------

with open("model.json", "r") as f:
    image_model = model_from_json(f.read())

image_model.load_weights("model_weights.h5")

class_labels = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# -----------------------------
# LOAD TEXT MODEL
# -----------------------------

text_model = load_model("text_model.h5")
tokenizer = pickle.load(open("tokenizer.pkl", "rb"))
le = pickle.load(open("label_encoder.pkl", "rb"))

MAX_LEN = 300

# -----------------------------
# TEXT CLEANING
# -----------------------------

def clean_text(text):
    text = text.lower()
    text = " ".join(text.split())
    return text

# -----------------------------
# IMAGE PREDICTION
# -----------------------------

def predict_image(img_path):
    img = Image.open(img_path).convert("L")
    img = img.resize((48, 48))
    img = img_to_array(img)
    img = np.expand_dims(img, axis=0)

    preds = image_model.predict(img)[0]
    idx = np.argmax(preds)

    return class_labels[idx]

# -----------------------------
# TEXT PREDICTION
# -----------------------------

def predict_text(text):
    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding='post')

    preds = text_model.predict(padded)[0]
    idx = np.argmax(preds)

    label = le.inverse_transform([idx])[0]
    return label

# -----------------------------
# COMBINE LOGIC (FUSION)
# -----------------------------

def get_final_mental_state(image_pred, text_pred):
    
    # 🚨 1. Highest priority (critical conditions)
    if text_pred == "suicidal":
        return "suicidal"

    if text_pred == "depression":
        if image_pred in ["sad", "fear"]:
            return "depression"
        return "depression"

    # 😰 2. Anxiety-related
    if text_pred == "anxiety":
        if image_pred in ["fear", "surprise"]:
            return "anxiety"
        return "anxiety"

    # 🔥 3. Stress-related
    if text_pred == "stress":
        if image_pred in ["angry", "disgust", "sad"]:
            return "stress"
        return "stress"

    # 🎭 4. Bipolar (context-driven, mostly text)
    if text_pred == "bipolar":
        return "bipolar"

    # 🧩 5. Personality disorder
    if text_pred == "personality disorder":
        if image_pred in ["angry", "disgust"]:
            return "personality disorder"
        return "personality disorder"

    # 🙂 6. Normal case (use image more here)
    if text_pred == "normal":
        if image_pred == "happy":
            return "normal"
        if image_pred == "neutral":
            return "normal"
        if image_pred in ["sad", "fear"]:
            return "stress"
        if image_pred in ["angry", "disgust"]:
            return "stress"
        return "normal"

    # 🔄 7. Fallback (if something unexpected)
    if image_pred in ["sad"]:
        return "depression"
    if image_pred in ["fear", "surprise"]:
        return "anxiety"
    if image_pred in ["angry", "disgust"]:
        return "stress"

    return "normal"

# -----------------------------
# ROUTES
# -----------------------------

@app.route("/", methods=["GET", "POST"])
def index():
    img_result = None
    text_result = None
    final_result = None
    img_path = None

    if request.method == "POST":

        # IMAGE INPUT
        if "image" in request.files:
            file = request.files["image"]
            if file and file.filename != "":
                os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
                img_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
                file.save(img_path)
                img_result = predict_image(img_path)

        # TEXT INPUT
        text_input = request.form.get("text")
        if text_input and text_input.strip() != "":
            text_result = predict_text(text_input)

        # COMBINE BOTH
        final_result = get_final_mental_state(img_result, text_result)

    return render_template(
        "index.html",
        img_result=img_result,
        text_result=text_result,
        final_result=final_result,
        img_path=img_path
    )

# -----------------------------
# RUN APP
# -----------------------------

if __name__ == "__main__":
    app.run(debug=True)