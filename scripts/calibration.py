"""Measure how far the models' confidence matches their accuracy, on both test sets.

    python scripts/calibration.py

For the best lab-only model and the final model, seeds 0-2, loads each committed
run's local best.pt, scores the lab and field test sets and writes
results/calibration.md, results/calibration.json and
results/figures/reliability.png (seed 0). Confidence is the top softmax
probability. ECE uses 15 equal-width confidence bins (Guo et al., 2017).
Predictions are checked against each run's committed confusion matrices first.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

from leafshift.cnn import build_model, pick_device  # noqa: E402
from leafshift.data import REPO_ROOT, make_loader  # noqa: E402
from leafshift.evaluate import EVAL_SPLITS  # noqa: E402
from leafshift.run import find_source_run  # noqa: E402
from plot_results import FIELD, GRID, INK, INK_2, LAB, MUTED  # noqa: E402

MODELS = {"effnet_b0_finetune_aug": "Lab-only: fine-tuned + augmentation",
          "effnet_b0_field_finetune": "Final: + field fine-tune (100 photos)"}
SEEDS = (0, 1, 2)
BINS = 15
SPLIT_NAMES = {"test": "PlantVillage test (lab)", "field_test": "PlantDoc field test"}
OUT_MD = REPO_ROOT / "results" / "calibration.md"
OUT_JSON = REPO_ROOT / "results" / "calibration.json"
OUT_FIG = REPO_ROOT / "results" / "figures" / "reliability.png"


@torch.inference_mode()
def probabilities(model: torch.nn.Module, split: str, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    loader = make_loader(split, batch_size=128)
    probs = np.concatenate([model(x.to(device)).softmax(1).cpu().numpy() for x, _ in loader])
    return probs, loader.dataset.labels


def calibration(probs: np.ndarray, labels: np.ndarray) -> dict:
    conf, pred = probs.max(1), probs.argmax(1)
    correct = pred == labels
    edges = np.linspace(0, 1, BINS + 1)
    which = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, BINS - 1)  # bin m holds (m/M, (m+1)/M]
    bins, ece = [], 0.0
    for m in range(BINS):
        in_bin = which == m
        n = int(in_bin.sum())
        acc_m = float(correct[in_bin].mean()) if n else None
        conf_m = float(conf[in_bin].mean()) if n else None
        if n:
            ece += n / len(labels) * abs(acc_m - conf_m)
        bins.append({"low": float(edges[m]), "high": float(edges[m + 1]), "n": n,
                     "accuracy": acc_m, "confidence": conf_m})
    return {"n": int(len(labels)), "accuracy": float(correct.mean()), "mean_confidence": float(conf.mean()),
            "ece": float(ece), "confidence_when_right": float(conf[correct].mean()),
            "confidence_when_wrong": float(conf[~correct].mean()),
            "share_above_0.9": float((conf > 0.9).mean()),
            "accuracy_above_0.9": float(correct[conf > 0.9].mean()) if (conf > 0.9).any() else None,
            "bins": bins}


def measure() -> dict:
    device = pick_device()
    out = {}
    for name in MODELS:
        for seed in SEEDS:
            source = find_source_run(name, seed)
            if not source["committed"]:
                raise SystemExit(f"{name} seed {seed}: needs the committed run's own best.pt; "
                                 f"a rerun's weights are not checked against the committed metrics")
            checkpoint = torch.load(source["checkpoint"], map_location="cpu")
            model, _, _ = build_model(checkpoint["model"], len(checkpoint["classes"]))
            model.load_state_dict(checkpoint["state_dict"])
            model = model.to(device).eval()
            committed = json.loads((REPO_ROOT / source["run"] / "metrics.json").read_text())["results"]
            run = {"run": source["run"], "checkpoint_sha256": source["checkpoint_sha256"]}
            for split in EVAL_SPLITS:
                probs, labels = probabilities(model, split, device)
                cm = confusion_matrix(labels, probs.argmax(1), labels=range(probs.shape[1])).tolist()
                if cm != committed[split]["confusion_matrix"]:
                    raise SystemExit(f"{source['run']}: {split} predictions differ from the committed metrics.json")
                run[split] = calibration(probs, labels)
            out[f"{name}_seed{seed}"] = run
            print(f"{name} seed {seed}: " + ", ".join(
                f"{s} ECE {run[s]['ece']:.3f}" for s in EVAL_SPLITS))
    return out


def ms(values: list[float], scale: float = 100, digits: int = 1) -> str:
    return f"{statistics.mean(values) * scale:.{digits}f} ± {statistics.stdev(values) * scale:.{digits}f}"


def table(results: dict) -> list[str]:
    lines = ["| Model | Test set | Accuracy (%) | Mean confidence (%) | ECE (%) | Confidence when right (%) "
             "| Confidence when wrong (%) | Photos above 90% confidence (%) | Accuracy above 90% (%) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, label in MODELS.items():
        for split in EVAL_SPLITS:
            runs = [results[f"{name}_seed{s}"][split] for s in SEEDS]
            above = [r["accuracy_above_0.9"] for r in runs if r["accuracy_above_0.9"] is not None]
            lines.append(f"| {label} | {SPLIT_NAMES[split]} | {ms([r['accuracy'] for r in runs])} "
                         f"| {ms([r['mean_confidence'] for r in runs])} | {ms([r['ece'] for r in runs])} "
                         f"| {ms([r['confidence_when_right'] for r in runs])} "
                         f"| {ms([r['confidence_when_wrong'] for r in runs])} "
                         f"| {ms([r['share_above_0.9'] for r in runs])} "
                         f"| {ms(above) if len(above) == len(runs) else '–'} |")
    return lines


def figure(results: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 8.4), constrained_layout=True, sharex=True, sharey=True)
    width = 1 / BINS
    for row, (name, label) in zip(axes, MODELS.items()):
        for ax, split in zip(row, EVAL_SPLITS):
            r = results[f"{name}_seed0"][split]
            colour = LAB if split == "test" else FIELD
            for b in r["bins"]:
                if b["n"]:
                    ax.bar(b["low"], b["accuracy"], width=width * 0.92, align="edge", color=colour)
                    ax.bar(b["low"], b["confidence"] - b["accuracy"], bottom=b["accuracy"], width=width * 0.92,
                           align="edge", color="none", edgecolor=MUTED, hatch="////", linewidth=0.6)
                    ax.text(b["low"] + width / 2, max(b["accuracy"], b["confidence"]) + 0.01, b["n"],
                            ha="center", va="bottom", fontsize=6, color=INK_2)
            ax.plot([0, 1], [0, 1], color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
            ax.set_title(f"{label}\n{SPLIT_NAMES[split]}  ·  accuracy {r['accuracy']:.1%}  ·  ECE {r['ece']:.1%}",
                         loc="left", fontsize=9, color=INK)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.07)
            ax.set_yticks(np.linspace(0, 1, 6))
            ax.grid(color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("confidence (top softmax probability), 15 bins")
    for ax in axes[:, 0]:
        ax.set_ylabel("accuracy within the bin")
    fig.suptitle("Reliability diagrams, seed 0\nbars = accuracy, hatched = gap to mean confidence, "
                 "dashed = perfect calibration, number = photos in the bin", x=0.01, ha="left", fontsize=10,
                 color=INK)
    fig.savefig(OUT_FIG)
    plt.close(fig)


def main() -> None:
    results = measure()
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    md = [
        "# Calibration",
        "",
        "Generated by `scripts/calibration.py` from the committed runs' local checkpoints; do not edit by hand.",
        "Confidence = the top softmax probability. ECE = expected calibration error with 15 equal-width "
        "confidence bins (Guo et al., 2017): the bin-size-weighted mean of |accuracy − mean confidence|. "
        "Values are mean ± sample SD over seeds 0–2. Each run's predictions were checked against its "
        "committed confusion matrices before scoring, so the script needs the original checkpoints, not reruns.",
        "",
        *table(results),
        "",
        "Figure: `results/figures/reliability.png` (seed 0). Per-bin counts are in `results/calibration.json`.",
        "",
    ]
    OUT_MD.write_text("\n".join(md))
    figure(results)
    for path in (OUT_MD, OUT_JSON, OUT_FIG):
        print(f"wrote {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
