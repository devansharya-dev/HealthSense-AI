from flask import Blueprint, request, jsonify
from predictors.ecg_predict import predict_ecg

ecg_bp = Blueprint("ecg_bp", __name__, url_prefix="/predict_ecg")

@ecg_bp.route("/", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    return jsonify(predict_ecg(file))
