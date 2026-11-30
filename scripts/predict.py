"""Classify one leaf photo and save its Grad-CAM overlay.

    python scripts/predict.py photo.jpg                  # writes photo_gradcam.png
    python scripts/predict.py photo.jpg --out cam.png

Uses seed 0 of the field fine-tuned EfficientNet-B0 (its committed run and
local best.pt). The photo goes through the same preprocessing as the cache.
The model only knows the 10 classes it was trained on, so any photo, leaf or
not, is assigned to one of them.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from build_cache import preprocess  # noqa: E402
from gradcam_overlays import overlay, short  # noqa: E402
from leafshift.cnn import build_model  # noqa: E402
from leafshift.data import normalize  # noqa: E402
from leafshift.gradcam import gradcam  # noqa: E402
from leafshift.run import find_source_run  # noqa: E402

MODEL = "effnet_b0_field_finetune"
CLOSED_SET_NOTE = "This model recognises only these 10 tomato and potato classes; any other photo is forced into one."


def load_model() -> tuple[torch.nn.Module, list[str]]:
    checkpoint = torch.load(find_source_run(MODEL, 0)["checkpoint"], map_location="cpu")
    model, _, _ = build_model(checkpoint["model"], len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint["classes"]


def predict(model: torch.nn.Module, classes: list[str], path: Path, top: int = 3):
    pixels = preprocess(path)
    image = normalize(torch.from_numpy(pixels.copy()).permute(2, 0, 1))[None]
    cams, _ = gradcam(model, image)
    with torch.no_grad():
        probs = model(image).softmax(1)[0]
    ranked = [(short(classes[i]), float(probs[i])) for i in probs.argsort(descending=True)[:top]]
    return ranked, overlay(pixels / 255.0, cams[0].numpy())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("photo", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    model, classes = load_model()
    ranked, cam = predict(model, classes, args.photo)
    for name, p in ranked:
        print(f"{p:6.1%}  {name}")
    print(CLOSED_SET_NOTE)
    out = args.out or args.photo.with_name(f"{args.photo.stem}_gradcam.png")
    plt.imsave(out, cam)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
