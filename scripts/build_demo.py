"""Write demo/index.html, a copy of the web form that needs no server.

Run it after training: python -m scripts.build_demo
"""
from src.pipeline.predict_pipeline import Predictor
from src.utils import ROOT
from src.webpage import export_linear_model, render_page

OUTPUT = ROOT / "demo" / "index.html"

if __name__ == "__main__":
    predictor = Predictor()
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(
        render_page(predictor.metrics, export_linear_model(predictor.model)), encoding="utf-8"
    )
    print(f"Wrote {OUTPUT}")
