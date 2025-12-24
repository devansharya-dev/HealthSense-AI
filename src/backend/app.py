from flask import Flask
from flask_cors import CORS
from routes.heart_routes import heart_bp
from routes.ecg_routes import ecg_bp
from routes.pneumonia_routes import pneumonia_bp

app = Flask(__name__)
CORS(app)

app.register_blueprint(heart_bp)
app.register_blueprint(ecg_bp)
app.register_blueprint(pneumonia_bp)

@app.route("/")
def home():
    return {"status": "Backend running"}

if __name__ == "__main__":
    app.run(debug=True)
