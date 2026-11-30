"""Local web page: upload a leaf photo, get the top 3 classes and the Grad-CAM overlay.

    python scripts/app.py        # then open http://127.0.0.1:7860

Same model and preprocessing as scripts/predict.py. The photo is passed on as
the original file, so it is preprocessed exactly like the test images. The
photo is shown back as the model sees it, so it lines up with the overlay.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
import gradio as gr  # noqa: E402

from build_cache import SIZE, preprocess  # noqa: E402
from predict import CLOSED_SET_NOTE, load_model, predict  # noqa: E402

model, classes = load_model()


def show(path: str | None):
    return preprocess(Path(path)) if path else None


def classify(path: str | None):
    if not path:
        raise gr.Error("Upload a photo first.")
    ranked, cam = predict(model, classes, Path(path))
    return dict(ranked), cam


with gr.Blocks(title="Leaf disease classifier") as demo:
    gr.Markdown(f"# Tomato and potato leaf disease classifier\n{CLOSED_SET_NOTE}")
    with gr.Row():
        with gr.Column():
            photo = gr.File(label="Leaf photo", file_types=["image"], type="filepath")
            with gr.Row():
                clear = gr.Button("Clear")
                submit = gr.Button("Submit", variant="primary")
            seen = gr.Image(label=f"Your photo, as the model sees it ({SIZE} px)", interactive=False)
        with gr.Column():
            label = gr.Label(label="Top 3 classes")
            cam = gr.Image(label="Grad-CAM for the top class", interactive=False)

    photo.change(show, photo, seen)
    submit.click(classify, photo, [label, cam])
    clear.click(lambda: (None, None, None, None), None, [photo, seen, label, cam])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")
