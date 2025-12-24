from flask import Flask
from routes.heart_routes import heart_bp
from routes.ecg_routes import ecg_bp
from routes.pneumonia_routes import pneumonia_bp
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Register Blueprints
app.register_blueprint(heart_bp)
app.register_blueprint(ecg_bp)
app.register_blueprint(pneumonia_bp)

@app.route("/")
def home():
    return {
        "status": "Backend running",
        "endpoints": [
            "/predict_heart",
            "/predict_ecg",
            "/predict_pneumonia",
        ]
    }

if __name__ == "__main__":
    app.run(debug=True)
