from flask import Flask, jsonify
app = Flask(__name__)

@app.route("/")
def home():
    return jsonify({"status": "ok", "service": "yolo-api"})

@app.route("/detect", methods=["POST"])
def detect():
    return jsonify({"result": "yolo test ok"})
