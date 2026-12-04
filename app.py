from flask import Flask, jsonify, request
from flask_cors import CORS
from ultralytics import YOLO
from PIL import Image
import io
import os

app = Flask(__name__)
CORS(app)

MODEL_TYPE = os.environ.get("MODEL_TYPE", "big")
model = None

CLASSES = [
    "knife", "kitchen knife", "scissors", "gun", "pistol", "rifle", "bullet", "grenade", "bomb", "explosive",
    "fire", "flame", "lighter", "match", "candle", "gas cylinder", "gas tank", "gas stove", "electric wire", "power outlet", "battery", "lithium battery", "charger", "power bank",
    "chemical bottle", "spray can", "pesticide bottle", "bleach bottle", "alcohol bottle", "medicine bottle", "syringe", "needle",
    "glass bottle", "broken glass", "nail", "hammer", "screwdriver", "wrench", "saw", "axe",
    "electric fan", "air conditioner", "refrigerator", "microwave", "washing machine", "television", "computer", "laptop", "cell phone", "tablet", "electric kettle", "rice cooker", "vacuum cleaner",
    "chair", "table", "bed", "sofa", "cabinet", "desk", "lamp", "mirror", "door", "window", "curtain",
    "cup", "wine glass", "bowl", "plate", "chopsticks", "spoon", "fork", "pot", "pan", "water bottle", "backpack", "umbrella", "shoes", "clothes", "towel", "toothbrush",
    "person", "baby", "dog", "cat", "bird",
    "car", "motorcycle", "bicycle", "helmet", "traffic cone",
    "wheelchair", "stretcher", "hospital bed", "IV stand", "oxygen tank", "fire extinguisher", "first aid kit", "bandage", "crutch", "mask", "gloves"
]

def get_model():
    global model
    if model is None:
        if MODEL_TYPE == "small":
            model = YOLO("yolov8n.pt")
        else:
            model = YOLO("yolov8s-worldv2.pt")
            model.set_classes(CLASSES, clip_model="MobileCLIP-S0")
    return model

@app.route("/")
def home():
    return jsonify({"status": "ok", "service": "yolo-" + MODEL_TYPE, "classes": 100 if MODEL_TYPE == "big" else 80})

@app.route("/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({"error": "no image"}), 400
    img = Image.open(io.BytesIO(request.files["image"].read())).convert("RGB")
    m = get_model()
    results = m(img, conf=0.5)
    out = []
    for r in results:
        for box in r.boxes:
            out.append({
                "label": m.names[int(box.cls[0])],
                "conf": round(float(box.conf[0]), 3),
                "box": [round(float(x), 1) for x in box.xyxy[0].tolist()],
                "source": MODEL_TYPE
            })
    return jsonify({"count": len(out), "detections": out, "source": MODEL_TYPE})