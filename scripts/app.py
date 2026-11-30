"""Local web page: upload a leaf photo, get the top 3 classes and the Grad-CAM overlay.

    python scripts/app.py        # then open http://127.0.0.1:7860

Same model and preprocessing as scripts/predict.py. The photo is passed on as
the original file, so it is preprocessed exactly like the test images.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
import gradio as gr  # noqa: E402

from predict import CLOSED_SET_NOTE, load_model, predict  # noqa: E402

model, classes = load_model()


def classify(path: str):
    ranked, cam = predict(model, classes, Path(path))
    return dict(ranked), cam


demo = gr.Interface(
    fn=classify,
    inputs=gr.File(label="Leaf photo", file_types=["image"], type="filepath"),
    outputs=[gr.Label(label="Top 3 classes"), gr.Image(label="Grad-CAM for the top class")],
    title="Tomato and potato leaf disease classifier",
    description=CLOSED_SET_NOTE,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")
