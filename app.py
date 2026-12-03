from flask import Flask, jsonify, request
from flask_cors import CORS
from ultralytics import YOLO
from PIL import Image
import io

app = Flask(__name__)
CORS(app)
model = YOLO("yolov8s-worldv2.pt")
# 危險物品 + 生活用品，全部在這裡
model.set_classes([
    # --- 危險物品：武器 ---
    "knife", "kitchen knife", "scissors", "gun", "pistol", "rifle", "bullet", "grenade", "bomb", "explosive",
    # --- 危險物品：火跟電 ---
    "fire", "flame", "lighter", "match", "candle", "gas cylinder", "gas tank", "gas stove", "electric wire", "power outlet", "battery", "lithium battery", "charger", "power bank",
    # --- 危險物品：化學 ---
    "chemical bottle", "spray can", "pesticide bottle", "bleach bottle", "alcohol bottle", "medicine bottle", "syringe", "needle",
    # --- 危險物品：尖銳跟重物 ---
    "glass bottle", "broken glass", "nail", "hammer", "screwdriver", "wrench", "saw", "axe",
    # --- 生活：家電 ---
    "electric fan", "air conditioner", "refrigerator", "microwave", "washing machine", "television", "computer", "laptop", "cell phone", "tablet", "electric kettle", "rice cooker", "vacuum cleaner",
    # --- 生活：家具 ---
    "chair", "table", "bed", "sofa", "cabinet", "desk", "lamp", "mirror", "door", "window", "curtain",
    # --- 生活：廚房跟日常 ---
    "cup", "wine glass", "bowl", "plate", "chopsticks", "spoon", "fork", "pot", "pan", "water bottle", "backpack", "umbrella", "shoes", "clothes", "towel", "toothbrush",
    # --- 生活：人跟動物 ---
    "person", "baby", "dog", "cat", "bird",
    # --- 生活：交通跟戶外 ---
    "car", "motorcycle", "bicycle", "helmet", "traffic cone",
    # --- 醫護現場 ---
    "wheelchair", "stretcher", "hospital bed", "IV stand", "oxygen tank", "fire extinguisher", "first aid kit", "bandage", "crutch", "mask", "gloves"
])

@app.route("/")
def home():
    return jsonify({"status": "ok", "service": "yolo-world", "classes": 100})

@app.route("/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({"error": "no image"}), 400
    img = Image.open(io.BytesIO(request.files["image"].read())).convert("RGB")
    results = model(img, conf=0.3)
    out = []
    for r in results:
        for box in r.boxes:
            out.append({
                "label": model.names[int(box.cls[0])],
                "conf": round(float(box.conf[0]), 3),
                "box": [round(float(x), 1) for x in box.xyxy[0].tolist()]
            })
    return jsonify({"count": len(out), "detections": out})