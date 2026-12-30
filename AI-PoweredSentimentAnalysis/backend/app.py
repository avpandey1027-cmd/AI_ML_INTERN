
"""Flask API for the saved sentiment-analysis pipeline."""

from pathlib import Path
import os

import joblib

from flask import Flask, jsonify, request
from flask_cors import CORS

if __package__:
    from .preprocessing import clean_text
else:
    from preprocessing import clean_text


# ==================== CONFIGURATION ====================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        ROOT / "models" / "sentiment_pipeline.joblib"
    )
)

app = Flask(__name__)

CORS(
    app,
    resources={
        r"/api/*": {
            "origins": os.getenv(
                "CORS_ORIGINS", "*"
            ).split(",")
        }
    }
)

_model = None


# ==================== MODEL LOADING ====================

def get_model():

    global _model

    if _model is None:

        if not MODEL_PATH.exists():

            raise FileNotFoundError(
                f"Trained model not found at {MODEL_PATH}. "
                "Run python backend/train.py first."
            )

        _model = joblib.load(MODEL_PATH)

    return _model


# ==================== HOME ENDPOINT ====================

@app.get("/")
def home():

    return jsonify({
        "name": "AI-PoweredSentimentAnalysis API",
        "status": "running",
        "docs": "/api/health"
    })


# ==================== HEALTH ENDPOINT ====================

@app.get("/api/health")
def health():

    try:

        get_model()

        return jsonify({
            "status": "ok",
            "model_loaded": True
        })

    except Exception as exc:

        return jsonify({
            "status": "error",
            "model_loaded": False,
            "message": str(exc)
        }), 503


# ==================== PREDICTION ENDPOINT ====================

@app.post("/api/predict")
def predict():

    # Validate JSON request
    payload = request.get_json(silent=True)

    if not isinstance(payload, dict):

        return jsonify({
            "error": "Request body must be a valid JSON object."
        }), 400

    review = payload.get("review", "")

    # Validate review type and content
    if not isinstance(review, str) or not review.strip():

        return jsonify({
            "error": "Please enter a review to analyze."
        }), 400

    # Validate review length
    if len(review) > 5000:

        return jsonify({
            "error": "Review must be 5,000 characters or fewer."
        }), 400

    # Apply shared text preprocessing
    cleaned_review = clean_text(review)

    # Validate cleaned review
    if not cleaned_review or not any(
        char.isalnum() for char in cleaned_review
    ):

        return jsonify({
            "error": "Please enter a review containing valid text."
        }), 400

    try:

        # Load trained model
        model = get_model()

        # Predict sentiment using cleaned review
        sentiment = str(
            model.predict([cleaned_review])[0]
        )

        # Calculate prediction probabilities
        probabilities = model.predict_proba(
            [cleaned_review]
        )[0]

        confidence = float(max(probabilities))

        scores = {
            str(label): round(float(prob), 4)
            for label, prob in zip(
                model.classes_,
                probabilities
            )
        }

        # Return prediction response
        return jsonify({
            "sentiment": sentiment,
            "confidence": round(confidence, 4),
            "probabilities": scores,
            "review": review.strip()
        })

    except FileNotFoundError as exc:

        return jsonify({
            "error": str(exc)
        }), 503

    except Exception:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "Prediction failed. Please try again."
        }), 500


# ==================== START SERVER ====================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", 5000)),
        debug=False
    )
