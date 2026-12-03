from flask import Flask, jsonify, request
from ultralytics import YOLO
from PIL import Image
import io

app = Flask(__name__)
model = YOLO("yolov8s-worldv2.pt")
# 你想要它認的東西，直接加在這裡，想加多少加多少
model.set_classes(["person", "electric fan", "chair", "cup", "wine glass", "cell phone", "dog", "cat", "car", "knife", "fire extinguisher", "hospital bed", "wheelchair", "stretcher"])

@app.route("/")
def home():
    return jsonify({"status": "ok", "service": "yolo-world", "mode": "open-vocab"})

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