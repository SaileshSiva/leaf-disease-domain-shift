# System architecture

The pipeline as the code stands. Boxes are scripts or `leafshift` modules, cylinders are files on disk, dashed shapes are inputs made by hand, and dotted arrows and small boxes are helpers and indirect links. Each stage starts from the files the previous stage wrote. Everything under `data/` is git-ignored and rebuilt by the scripts; run folders and figures under `results/` are committed, except model checkpoints (`best.pt`).

```mermaid
flowchart LR
    classDef manual stroke-dasharray: 5 5
    classDef aid font-size:11px

    subgraph S1["1 · Data preparation"]
        direction TB
        gh[("GitHub: PlantVillage, PlantDoc")] --> dl["download_data.py"]
        dl --> raw[("data/raw/")]
        raw --> audit["audit_data.py<br/>decode every file, MD5 duplicates"]
        audit --> imgs[("data/audit/images.csv")]
        imgs --> overlap["class_overlap.py<br/>PAIRS: 28 matched<br/>PlantVillage ↔ PlantDoc classes"]
        imgs --> sheets["contact_sheets.py"]:::aid
        sheets -. "label check by eye" .-> excl[/"docs/label-exclusions.csv<br/>docs/near-duplicates.csv"/]:::manual
        overlap -. "imports PAIRS" .-> splits["make_splits.py<br/>10 tomato and potato classes<br/>near-duplicates by difference hash<br/>stratified, seed 42"]
        imgs --> splits
        raw --> splits
        excl --> splits
        splits --> scsv[("data/splits/splits.csv<br/>train · val · test<br/>field_finetune · field_test")]
        raw --> cache
        scsv --> cache["build_cache.py<br/>EXIF rotate, RGB,<br/>pad to square, 224 px<br/>(--size 160 for Ablation 4)"]
        cache --> npy[("data/cache/<br/>split.npy + split.csv, cache.json<br/>data/cache_160/ for Ablation 4")]
        npy --> eda["notebooks/01_eda.ipynb"]
        imgs --> eda
        scsv --> eda
        npy -.-> check["check_loader.py"]:::aid
        eda --> edafig[("results/figures/eda/")]
    end

    subgraph S2["2 · Training and evaluation: scripts/train.py configs/name.toml --seed N"]
        direction TB
        cfg[/"configs/name.toml"/]:::manual --> train["train.py<br/>config.py: strict check<br/>run.py: seed, open run folder"]
        npy2[("data/cache/")] --> data["data.py<br/>batches from the cache"]
        train -- "type = svm" --> svm["svm.py · Baseline A<br/>features.py: 512-bin HSV histogram<br/>linear SVM, C chosen on val"]
        train -- "type = cnn, effnet_b0, resnet50" --> cnn["cnn.py<br/>small CNN, or torchvision model<br/>+ ImageNet weights if pretrained = true<br/>AdamW, best epoch by val macro F1<br/>field fine-tune: fixed epochs, last kept"]
        data --> svm
        data --> cnn
        aug["augment.py<br/>if [augment]"] --> cnn
        prev[("earlier run's best.pt, same seed<br/>if [field_finetune], via run.find_source_run")] --> cnn
        svm --> ev["evaluate.py<br/>lab test and field test:<br/>accuracy, macro F1, per class,<br/>confusion matrix, gap, floors"]
        cnn --> ev
        ev --> rundir[("results/runs/name_seedN_time/<br/>config.toml · log.txt<br/>run.json · metrics.json<br/>best.pt, not committed")]
    end

    subgraph S3["3 · Reporting and inference"]
        direction TB
        runs[("results/runs/")] --> summ["summarise_results.py"]
        runs --> plot["plot_results.py"]
        fcache[("data/cache/field_test")] --> gc
        runs --> gc["gradcam_overlays.py<br/>gradcam.py, seed-0 best.pt<br/>on field-test photos"]
        summ --> resmd[("results/results.md<br/>results/runs.csv")]
        plot --> figs[("results/figures/<br/>name_confusion, name_per_class")]
        gc --> gcfig[("results/figures/<br/>gradcam_field.png")]
        photo[/"a new leaf photo"/]:::manual --> app["predict.py · app.py (Gradio, local)<br/>same preprocessing as build_cache.py<br/>seed-0 field fine-tune best.pt"]
        runs --> app
        app --> out["top 3 classes<br/>+ Grad-CAM overlay"]
        tcache[("data/cache/test, field_test")] --> cal
        runs --> cal["calibration.py<br/>ECE, 15 bins<br/>lab-only and final model best.pt"]
        cal --> calout[("results/calibration.md, .json<br/>results/figures/reliability.png")]
    end

    S1 == "data/cache/" ==> S2
    S2 == "results/runs/" ==> S3
    S1 == "data/cache/test, field_test" ==> S3
```

`docs/architecture.png` is rendered from this file with mermaid-cli 11.4.2:

```bash
npx -y @mermaid-js/mermaid-cli@11.4.2 -i docs/architecture.md -o docs/architecture.png -s 3 -b white
```

mermaid-cli names the output `architecture-1.png` (one per diagram); rename it to `architecture.png`. `scripts/make_figures.py` does both steps.
