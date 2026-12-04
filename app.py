from flask import Flask, jsonify, request
from flask_cors import CORS
from ultralytics import YOLO
from PIL import Image
import io

app = Flask(__name__)
CORS(app)

small_model = None
big_model = None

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

def get_small():
    global small_model
    if small_model is None:
        small_model = YOLO("yolov8n.pt")
    return small_model

def get_big():
    global big_model
    if big_model is None:
        big_model = YOLO("yolov8s-worldv2.pt")
        big_model.set_classes(CLASSES, clip_model="MobileCLIP-S0")
    return big_model

@app.route("/")
def home():
    return jsonify({"status": "ok", "service": "yolo-small-big", "classes": 100})

@app.route("/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({"error": "no image"}), 400
    img = Image.open(io.BytesIO(request.files["image"].read())).convert("RGB")
    # 先試大腦
    try:
        m = get_big()
        results = m(img, conf=0.5)
        out = []
        for r in results:
            for box in r.boxes:
                out.append({
                    "label": m.names[int(box.cls[0])],
                    "conf": round(float(box.conf[0]), 3),
                    "box": [round(float(x), 1) for x in box.xyxy[0].tolist()],
                    "source": "big"
                })
        # 大腦有認到，就直接回
        if len(out) > 0:
            return jsonify({"count": len(out), "detections": out, "fallback": False})
    except Exception as e:
        print("big failed, fallback to small:", e)
    # 大腦炸了 / 沒認到，用小腦頂著
    m = get_small()
    results = m(img, conf=0.5)
    out = []
    for r in results:
        for box in r.boxes:
            out.append({
                "label": m.names[int(box.cls[0])],
                "conf": round(float(box.conf[0]), 3),
                "box": [round(float(x), 1) for x in box.xyxy[0].tolist()],
                "source": "small"
            })
    return jsonify({"count": len(out), "detections": out, "fallback": True})