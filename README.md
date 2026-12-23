# leaf-disease-domain-shift

Master's in DS and AI Capstone Project (CS5998), University of Moratuwa — Plant leaf disease classification.

## What this project asks

Leaf disease classifiers trained on PlantVillage report accuracies above 99%, but Mohanty, Hughes and Salathé (2016) found the same model scored 31.4% on images photographed under conditions unlike the training data. PlantVillage shows one detached leaf on a plain background; a field photograph has soil, overlapping leaves, shadows and blur.

This project measures that lab-to-field gap on a fixed set of tomato and potato disease classes, and tests which training decisions close the most of it.

The baseline scores 16.0% on field photos. The final model, an EfficientNet-B0 trained with augmentation and then fine-tuned on 100 field photos, scores 39.4%, still 52.0 points below its lab accuracy. See [Results](#results).

## Status

| | |
|---|---|
| Submission 01 — Project Definition | Submitted ([document](reports/Submission_01_Project_Definition.pdf)) |
| Submission 02 — Technical Checkpoint | Submitted |
| Submission 03 — Final Submission | In progress |

## Data

| Dataset | Role | Source | Licence |
|---|---|---|---|
| PlantVillage (Hughes and Salathé, 2015; Mohanty et al., 2016) | Training, validation, in-domain test | [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset) | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), stated in its `README_HF.md` |
| PlantDoc (Singh et al., 2020) | Out-of-domain (field) test, plus a 100-photo fine-tuning slice (10 per class) | [pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

Neither dataset is committed to this repository. A small sample of photos from both appears, resized (field photos also padded), in `results/figures/eda/lab_vs_field_samples.png` and `notebooks/01_eda.ipynb`, and PlantDoc photos with Grad-CAM overlays in `results/figures/gradcam_field.png`. They stay under the licences above. PlantDoc's photos were collected from the web and some carry stock-agency or copyright marks, so its licence may not cover every photo.

## Pretrained weights

| Model | Weights | Source |
|---|---|---|
| EfficientNet-B0 (Tan and Le, 2019) | ImageNet-1K, `EfficientNet_B0_Weights.IMAGENET1K_V1` | [torchvision](https://pytorch.org/vision/stable/models/efficientnet.html); downloaded on first use (20.5 MB) |
| ResNet-50 (He, Zhang, Ren and Sun, 2016) | ImageNet-1K, `ResNet50_Weights.IMAGENET1K_V1` | [torchvision](https://pytorch.org/vision/stable/models/resnet.html); downloaded on first use (97.8 MB) |

torchvision's code is BSD 3-Clause. Its README gives no separate licence for these weights and says pretrained models may carry terms from the data they were trained on, here ImageNet.

## Methods from other work

- **Grad-CAM** (`leafshift/gradcam.py`, `scripts/gradcam_overlays.py`): Selvaraju et al. (2020).
- **Expected calibration error and reliability diagrams** (`scripts/calibration.py`, 15 equal-width bins): Guo et al. (2017).

## Setup

Needs Python 3.11 or later (developed on 3.12.15). On macOS, `/usr/bin/python3` is 3.9 and too old; use e.g. Homebrew's `python3.12`.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .   # makes the leafshift package importable from scripts and notebooks
```

## Reproduce

From a fresh clone, in this order. Data needs about 4.3 GB of disk (1.8 GB raw, 2.5 GB cache). Times are from an Apple M5 laptop (PyTorch on MPS).

```bash
python scripts/download_data.py                 # PlantVillage (colour) and PlantDoc into data/raw/, ~9 min
python scripts/audit_data.py                    # prints the audit tables; writes data/audit/images.csv for the next step
python scripts/make_splits.py                   # data/splits/; add --check to confirm it regenerates identically
python scripts/build_cache.py                   # preprocessed 224 px images in data/cache/, ~20 s
python scripts/train.py configs/baseline_a.toml                          # Baseline A, ~35 s
python scripts/train.py configs/effnet_b0_finetune_aug.toml --seed 0     # source for the field fine-tune, ~50 min
python scripts/train.py configs/effnet_b0_field_finetune.toml --seed 0   # headline row, ~4 min
```

- `notebooks/02_colab_check.ipynb` runs the last two training steps on a Colab T4 GPU and compares them with the committed runs. Records of the 22 December check are in `results/colab_check/`: for seed 0, field accuracy 40.6% against 39.4% on the laptop, and lab accuracy 87.9% against 90.0%. That run used `c30a7bb` plus the letter-case fix in `download_data.py`, committed afterwards, so its `run.json` files show uncommitted changes.
- `data/splits/splits.csv` should have SHA-256 `68f6de92…`, the `splits_csv_sha256` recorded in every `run.json` in `results/runs/`.
- Each training command writes a new folder in `results/runs/`; compare its `metrics.json` with the committed folder of the same name and seed.
- The field fine-tune starts from the source run's `best.pt`. Checkpoints are not committed, so in a fresh clone it uses the local rerun instead, and records that in `metrics.json` (`field_finetune.committed: false`).
- Three models were also retrained on a split by leaf; see [Split by leaf](#split-by-leaf).
- Every other config in `configs/` runs the same way, with `--seed 0`, `1` or `2`. `effnet_b0_finetune_aug_160.toml` (Ablation 4) first needs `python scripts/build_cache.py --size 160`, which writes `data/cache_160/` (1.3 GB, ~25 s).

## Inference app

```bash
python scripts/app.py                 # local web page at http://127.0.0.1:7860
python scripts/predict.py photo.jpg   # the same from the command line; writes photo_gradcam.png
```

Upload a leaf photo and get the three most likely classes and a Grad-CAM overlay for the top one. It uses seed 0 of the field fine-tuned EfficientNet-B0 and the same preprocessing as the test images, and needs that run's `best.pt`. Checkpoints are not committed, so in a fresh clone run the last two training commands under [Reproduce](#reproduce) first. It only knows the 10 tomato and potato classes, so any other photo is forced into one of them. The page is built with [Gradio](https://www.gradio.app/) and runs locally only.

## Architecture

![Pipeline: data preparation, training and evaluation, reporting](docs/architecture.png)

Source and notes: [docs/architecture.md](docs/architecture.md).

## Results

10 classes (tomato and potato). Lab test: PlantVillage, n = 2,561. Field test: PlantDoc, n = 601. Mean ± sample SD over seeds 0–2; Baseline A is one run. Gap = lab accuracy − field accuracy, in percentage points. Most lab test photos share a leaf with training, so lab accuracy is probably too high: by 1 to 3 points in the three models retrained on a [split by leaf](#split-by-leaf) (seed 0). Closed vs A = Baseline A's gap minus this gap, and its share of A's gap.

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
- 224 px vs 160 px input, both augmented: +3.1 points
- ResNet-50 vs EfficientNet-B0 (second architecture, not an ablation): +0.4 points, within ResNet-50's seed SD of 2.6

Full tables, caveats and per-class results: [results/results.md](results/results.md). Figures: [results/figures/](results/figures/). Regenerate the tables with `python scripts/summarise_results.py`.

Regenerate every report figure with `python scripts/make_figures.py` (~1 min). It needs `data/`, Node.js for the diagram and the original checkpoints: the calibration script does not accept retrained models.

Each run is a folder in `results/runs/` holding the config, log, `run.json` (commit, seed, versions) and `metrics.json`. The `config.toml` there is a byte copy of the config file, so seeds 1 and 2 show `seed = 0`; the seed actually used was passed with `--seed` and is in `run.json` and `metrics.json`. Model checkpoints are not committed.

### Split by leaf

The PlantVillage split is by photo, not by leaf. At least 1,707 of the 2,561 lab test photos (67%) show a leaf that is also in training. Three models were retrained with seed 0 on a split that keeps each identified leaf on one side:

| Model | Lab acc, by photo (%) | Lab acc, by leaf (%) | Field acc, by photo (%) | Field acc, by leaf (%) |
|---|---|---|---|---|
| A: colour histogram + SVM | 96.0 | 92.7 | 16.0 | 16.0 |
| + augmentation | 99.9 | 99.0 | 29.1 | 29.1 |
| + field fine-tune | 90.3 | 87.7 | 39.4 | 40.4 |

Lab accuracy here covers nine classes. Mosaic virus has no leaf identifiers, so it is absent from this split's validation and lab test, and the lab macro F1 in these records is not comparable with the main results. The mix of lab test photos also changed, so shared leaves may not explain the whole drop. Records are in `results/leaf_split_check/`.

`python scripts/leaf_split_check.py` prints the counts, and `--write` saves the split as `data/splits_by_leaf/splits.csv` (SHA-256 `d1fcd2bf…`). To repeat the training, use a separate clone with its own virtual environment (see [Setup](#setup)):

1. Run `download_data.py`, `audit_data.py`, `make_splits.py` and `leaf_split_check.py --write`.
2. Copy `data/splits_by_leaf/splits.csv` over `data/splits/splits.csv`.
3. Run `build_cache.py` and the three training commands under [Reproduce](#reproduce).

## References

- Guo, C., Pleiss, G., Sun, Y. and Weinberger, K.Q. (2017). On calibration of modern neural networks. *ICML 2017*, PMLR 70, 1321–1330.
- He, K., Zhang, X., Ren, S. and Sun, J. (2016). Deep residual learning for image recognition. *CVPR 2016*, 770–778. doi:10.1109/CVPR.2016.90
- Hughes, D.P. and Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. arXiv:1511.08060
- Mohanty, S.P., Hughes, D.P. and Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science*, 7, 1419. doi:10.3389/fpls.2016.01419
- Selvaraju, R.R., Cogswell, M., Das, A., Vedantam, R., Parikh, D. and Batra, D. (2020). Grad-CAM: visual explanations from deep networks via gradient-based localization. *International Journal of Computer Vision*, 128(2), 336–359. doi:10.1007/s11263-019-01228-7
- Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S. and Batra, N. (2020). PlantDoc: a dataset for visual plant disease detection. *CoDS-COMAD 2020*, 249–253. doi:10.1145/3371158.3371196
- Tan, M. and Le, Q. (2019). EfficientNet: rethinking model scaling for convolutional neural networks. *ICML 2019*, PMLR 97, 6105–6114.

Built with [PyTorch](https://pytorch.org/), [torchvision](https://github.com/pytorch/vision), [scikit-learn](https://scikit-learn.org/), [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/), [Pillow](https://python-pillow.github.io/), [matplotlib](https://matplotlib.org/), [tqdm](https://tqdm.github.io/), [JupyterLab](https://jupyter.org/), [nbconvert](https://nbconvert.readthedocs.io/) and [Gradio](https://www.gradio.app/). Versions are in `requirements.txt`.

This is coursework, and no licence is given for the code.
