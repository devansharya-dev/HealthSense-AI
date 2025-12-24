from flask import Blueprint, request, jsonify
from predictors.heart_predict import predict_heart_disease

heart_bp = Blueprint("heart_bp", __name__)

@heart_bp.route("/", methods=["POST"])
def predict():
    data = request.json
    result = predict_heart_disease(data)
    return jsonify(result)
