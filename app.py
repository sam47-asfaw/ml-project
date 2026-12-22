"""The web form and its JSON API: python app.py"""
from pathlib import Path

from flask import Flask, jsonify, request

from src.exception import InvalidStudentError
from src.pipeline.predict_pipeline import Predictor
from src.utils import ARTIFACTS_DIR
from src.webpage import render_page


def create_app(artifacts: Path = ARTIFACTS_DIR) -> Flask:
    app = Flask(__name__)
    predictor = Predictor(artifacts)
    page = render_page(predictor.metrics)

    @app.get("/")
    def index():
        return page

    @app.post("/api/predict")
    def predict():
        try:
            score = predictor.predict(request.get_json(silent=True))
        except InvalidStudentError as error:
            return jsonify(error=str(error)), 400
        return jsonify(reading_score=score)

    return app


if __name__ == "__main__":
    create_app().run(port=5000)
