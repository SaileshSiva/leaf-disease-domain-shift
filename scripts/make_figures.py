"""Regenerate every figure in the final report.

    python scripts/make_figures.py

Runs the script or notebook behind each figure, all at the same time. Needs data/ built, the committed
runs' best.pt files, and Node.js for the architecture diagram.
Also rewrites results/calibration.* and the per-class figures of the two runs.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS = REPO_ROOT / "results" / "runs"
CONFUSION = {
    "effnet_b0_finetune_aug_seed0_20261128-021850": "EfficientNet-B0 fine-tuned + augmentation, seed 0",
    "effnet_b0_field_finetune_seed0_20261128-115810": "+ field fine-tune (100 photos), seed 0",
}
MERMAID = "@mermaid-js/mermaid-cli@11.4.2"


def run(label: str, command: list) -> bool:
    result = subprocess.run([str(c) for c in command], cwd=REPO_ROOT, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    ok = result.returncode == 0
    print(f"== {label}: {'done' if ok else 'FAILED'}\n{result.stdout}", flush=True)
    return ok


def main() -> None:
    if shutil.which("npx") is None:
        sys.exit("npx not found: install Node.js, needed for the architecture diagram")

    python, scripts = sys.executable, REPO_ROOT / "scripts"
    with tempfile.TemporaryDirectory() as tmp:
        steps = {
            # the executed copy is thrown away, so the committed notebook does not change
            "Figures 3.1-3.4, exploratory analysis": [
                python, "-m", "nbconvert", "--to", "notebook", "--execute", "--output-dir", tmp, "notebooks/01_eda.ipynb"],
            "Figure 4.1, architecture": [
                "npx", "-y", MERMAID, "-i", "docs/architecture.md", "-o", f"{tmp}/architecture.png", "-s", "3", "-b", "white"],
            "Figure 5.1, reliability diagrams": [python, scripts / "calibration.py"],
            "Figure 5.2, Grad-CAM": [python, scripts / "gradcam_overlays.py"],
        }
        for figure, (name, title) in zip(("B.1", "B.2"), CONFUSION.items()):
            steps[f"Figure {figure}, confusion matrices"] = [
                python, scripts / "plot_results.py", RUNS / name, "--title", title]

        with ThreadPoolExecutor(len(steps)) as pool:
            ok = list(pool.map(run, steps.keys(), steps.values()))
        if not all(ok):
            sys.exit("some figures were not regenerated, see above")
        # mermaid-cli numbers its output
        shutil.copyfile(Path(tmp) / "architecture-1.png", REPO_ROOT / "docs" / "architecture.png")


if __name__ == "__main__":
    main()
