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
| PlantDoc | Out-of-domain (field) test | [pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset) |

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

## Results

Not yet available. Populated as experiments are run.
