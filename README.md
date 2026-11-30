# leaf-disease-domain-shift

Master's in DS and AI Capstone Project (CS5998), University of Moratuwa — Plant leaf disease classification.

## What this project asks

Leaf disease classifiers trained on PlantVillage report accuracies above 99%, but Mohanty, Hughes and Salathé (2016) found the same model scored 31.4% on images photographed under conditions unlike the training data. PlantVillage shows one detached leaf on a plain background; a field photograph has soil, overlapping leaves, shadows and blur.

This project measures that lab-to-field gap on a fixed set of tomato and potato disease classes, and tests which training decisions close the most of it.

## Status

| | |
|---|---|
| Submission 01 — Project Definition | Submitted ([document](reports/Submission_01_Project_Definition.pdf)) |
| Submission 02 — Technical Checkpoint | In progress |
| Submission 03 — Final Submission | Not started |

## Data

| Dataset | Role | Source |
|---|---|---|
| PlantVillage | Training, validation, in-domain test | [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset) |
| PlantDoc | Out-of-domain (field) test, plus a 100-photo fine-tuning slice (10 per class) | [pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset) |

Neither dataset is committed to this repository.

## Pretrained weights

| Model | Weights | Source |
|---|---|---|
| EfficientNet-B0 (Tan and Le, 2019) | ImageNet-1K, `EfficientNet_B0_Weights.IMAGENET1K_V1` | [torchvision](https://pytorch.org/vision/stable/models/efficientnet.html); downloaded on first use (20.5 MB) |
| ResNet-50 (He, Zhang, Ren and Sun, 2016) | ImageNet-1K, `ResNet50_Weights.IMAGENET1K_V1` | [torchvision](https://pytorch.org/vision/stable/models/resnet.html); downloaded on first use (97.8 MB) |

## Methods from other work

- **Grad-CAM** (`leafshift/gradcam.py`, `scripts/gradcam_overlays.py`): Selvaraju, Cogswell, Das, Vedantam, Parikh and Batra (2020), *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*, International Journal of Computer Vision 128(2), 336–359, doi:10.1007/s11263-019-01228-7.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .   # makes the leafshift package importable from scripts and notebooks
```

## Inference app

```bash
python scripts/app.py                 # local web page at http://127.0.0.1:7860
python scripts/predict.py photo.jpg   # the same from the command line; writes photo_gradcam.png
```

Upload a leaf photo and get the three most likely classes and a Grad-CAM overlay for the top one. It uses seed 0 of the field fine-tuned EfficientNet-B0 and the same preprocessing as the test images, and needs that run's local `best.pt` (checkpoints are not committed). It only knows the 10 tomato and potato classes, so any other photo is forced into one of them. The page is built with [Gradio](https://www.gradio.app/) and runs locally only.

## Architecture

![Pipeline: data preparation, training and evaluation, reporting](docs/architecture.png)

Source and notes: [docs/architecture.md](docs/architecture.md).

## Results

10 classes (tomato and potato). Lab test: PlantVillage, n = 2,561. Field test: PlantDoc, n = 601. Mean ± sample SD over seeds 0–2; Baseline A is one run. Gap = lab accuracy − field accuracy, in percentage points. Closed vs A = Baseline A's gap minus this gap, and its share of A's gap.

| Rung | Seeds | Lab acc (%) | Lab F1 | Field acc (%) | Field F1 | Gap (points) | Closed vs A |
|---|---|---|---|---|---|---|---|
| A: colour histogram + SVM | 1 | 96.1 | 0.953 | 16.0 | 0.102 | 80.1 | 0.0 (0%) |
| B: small CNN | 3 | 97.7 ± 0.3 | 0.974 ± 0.003 | 18.5 ± 0.8 | 0.114 ± 0.009 | 79.2 ± 0.8 | 0.9 (1%) |
| EfficientNet-B0 frozen, lr 1e-3 | 3 | 97.8 ± 0.1 | 0.968 ± 0.002 | 29.3 ± 0.2 | 0.209 ± 0.005 | 68.5 ± 0.1 | 11.6 (14%) |
| EfficientNet-B0 fine-tuned | 3 | 99.8 ± 0.1 | 0.998 ± 0.001 | 23.6 ± 0.5 | 0.145 ± 0.008 | 76.2 ± 0.5 | 3.9 (5%) |
| + augmentation | 3 | 99.9 ± 0.1 | 0.999 ± 0.001 | 30.3 ± 1.2 | 0.228 ± 0.016 | 69.5 ± 1.2 | 10.6 (13%) |
| + field fine-tune (100 photos) | 3 | 91.4 ± 1.7 | 0.881 ± 0.032 | 39.4 ± 0.1 | 0.384 ± 0.003 | 52.0 ± 1.8 | 28.0 (35%) |

The smallest mean gap is still 52.0 points. The field fine-tune narrows the gap most, but about half of that comes from lab accuracy dropping (-8.4) rather than field accuracy rising (+9.0).

Ablations, change in field accuracy (first arm minus second, mean over 3 seeds):

- ImageNet pre-training vs from scratch: +10.8 points
- Augmentation on vs off: +6.7 points
- Frozen backbone vs fine-tuned, both lr 1e-4: +4.0 points
- ResNet-50 vs EfficientNet-B0 (second architecture, not an ablation): +0.4 points, within ResNet-50's seed SD of 2.6

Full tables, caveats and per-class results: [results/results.md](results/results.md). Figures: [results/figures/](results/figures/). Regenerate the tables with `python scripts/summarise_results.py`.

Each run is a folder in `results/runs/` holding the config, log, `run.json` (commit, seed, versions) and `metrics.json`. The `config.toml` there is a byte copy of the config file, so seeds 1 and 2 show `seed = 0`; the seed actually used was passed with `--seed` and is in `run.json` and `metrics.json`. Model checkpoints are not committed.
