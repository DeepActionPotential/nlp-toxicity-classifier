import joblib
from utils import load_model, predict_toxicity
from ui import build_interface
import gradio as gr
from pipeline_defs import TfidfLinearPipeline

MODEL_PATH = "models/tfidf_logreg_pipeline.pkl"
THRESHOLDS_PATH = None 

def main():

    pipeline = load_model(MODEL_PATH)

    if THRESHOLDS_PATH is not None:
        thresholds = joblib.load(THRESHOLDS_PATH)
    else:
        thresholds = None

    # 3. wrap prediction for Gradio
    def _predict_fn(text: str):
        return predict_toxicity(
            pipeline=pipeline,
            user_text=text,
            thresholds=thresholds
        )

    # 4. build UI
    demo = build_interface(_predict_fn)

    # 5. launch app
    demo.launch(server_name="0.0.0.0", server_port=7860)

if __name__ == "__main__":
    main()
