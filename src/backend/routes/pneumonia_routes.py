from flask import Blueprint, request, jsonify
from predictors.pneumonia_predict import predict_pneumonia

pneumonia_bp = Blueprint(
    "pneumonia_bp", __name__, url_prefix="/predict_pneumonia"
)

@pneumonia_bp.route("/", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    return jsonify(predict_pneumonia(file))
