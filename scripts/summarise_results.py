"""Collect every run into the results tables.

    python scripts/summarise_results.py

Reads results/runs/*/metrics.json and run.json and writes results/results.md
(the tables quoted in the report) and results/runs.csv (one row per run).
Means are over seeds; spreads are the sample standard deviation.
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS = REPO_ROOT / "results" / "runs"
OUT_MD = REPO_ROOT / "results" / "results.md"
OUT_CSV = REPO_ROOT / "results" / "runs.csv"

LABELS = {
    "baseline_a": "A: colour histogram + SVM",
    "baseline_b": "B: small CNN",
    "effnet_b0_frozen": "EfficientNet-B0 frozen, lr 1e-3",
    "effnet_b0_finetune": "EfficientNet-B0 fine-tuned",
    "effnet_b0_finetune_aug": "+ augmentation",
    "effnet_b0_field_finetune": "+ field fine-tune (100 photos)",
    "effnet_b0_scratch": "EfficientNet-B0 from scratch",
    "effnet_b0_frozen_lr1e4": "EfficientNet-B0 frozen, lr 1e-4",
    "resnet50_finetune": "ResNet-50 fine-tuned",
    "effnet_b0_finetune_aug_160": "+ augmentation, 160 px",
}
LADDER = ["baseline_a", "baseline_b", "effnet_b0_frozen", "effnet_b0_finetune",
          "effnet_b0_finetune_aug", "effnet_b0_field_finetune"]
ABLATIONS = [
    ("1. Pre-training", "effnet_b0_finetune", "effnet_b0_scratch", "pretrained", "from scratch"),
    ("2. Augmentation", "effnet_b0_finetune_aug", "effnet_b0_finetune", "on", "off"),
    ("3. Freezing (lr 1e-4)", "effnet_b0_frozen_lr1e4", "effnet_b0_finetune", "frozen", "fine-tuned"),
    ("4. Resolution (augmented)", "effnet_b0_finetune_aug", "effnet_b0_finetune_aug_160", "224 px", "160 px"),
    ("Architecture", "resnet50_finetune", "effnet_b0_finetune", "ResNet-50", "EfficientNet-B0"),
]
PER_CLASS = ["baseline_a", "effnet_b0_frozen", "effnet_b0_finetune_aug", "effnet_b0_field_finetune"]
FINAL_MODEL = "effnet_b0_field_finetune"
SEEDS_EXPECTED = {"baseline_a": [0]}


def load_runs() -> dict[str, list[dict]]:
    by_config = defaultdict(list)
    for run_dir in sorted(RUNS.iterdir()):
        if not (run_dir / "metrics.json").exists():
            continue
        run = json.loads((run_dir / "run.json").read_text())
        metrics = json.loads((run_dir / "metrics.json").read_text())
        if run["status"] != "finished" or run["git_uncommitted_changes"]:
            raise SystemExit(f"{run_dir.name}: not a finished run from a clean commit")
        res = metrics["results"]
        field_counts = res["field_test"]["confusion_matrix"]
        predicted = [sum(row[j] for row in field_counts) for j in range(len(field_counts))]
        by_config[run["name"]].append({
            "folder": run_dir.name,
            "config": run["name"],
            "seed": metrics["seed"],
            "commit": run["git_commit"][:7],
            "lab_acc": res["test"]["accuracy"],
            "lab_f1": res["test"]["macro_f1"],
            "field_acc": res["field_test"]["accuracy"],
            "field_f1": res["field_test"]["macro_f1"],
            "gap": res["test"]["accuracy"] - res["field_test"]["accuracy"],
            "per_class": res["field_test"]["per_class_accuracy"],
            "lab_per_class": res["test"]["per_class_accuracy"],
            "top_share": max(predicted) / res["field_test"]["n"],
            "best_epoch": metrics.get("best_epoch"),
            "epochs_run": metrics.get("epochs_run"),
            "floors": metrics["floors"],
            "n": (res["test"]["n"], res["field_test"]["n"]),
            "field_class_n": [sum(row) for row in field_counts],
            "field_cm": field_counts,
        })
    for name, runs in by_config.items():
        seeds = sorted(r["seed"] for r in runs)
        if seeds != SEEDS_EXPECTED.get(name, [0, 1, 2]):
            raise SystemExit(f"{name}: seeds {seeds}, expected {SEEDS_EXPECTED.get(name, [0, 1, 2])}")
        runs.sort(key=lambda r: r["seed"])
    missing = set(LABELS) - set(by_config)
    if missing:
        raise SystemExit(f"no runs for {sorted(missing)}")
    if set(by_config) - set(LABELS):
        raise SystemExit(f"runs for configs not in LABELS: {sorted(set(by_config) - set(LABELS))}")
    if len({r["n"] for runs in by_config.values() for r in runs}) != 1:
        raise SystemExit("runs were scored on test sets of different sizes")
    return by_config


def mean_sd(values: list[float]) -> tuple[float, float | None]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None


def pct(values: list[float]) -> str:
    m, s = mean_sd(values)
    return f"{m * 100:.1f}" if s is None else f"{m * 100:.1f} ± {s * 100:.1f}"


def f1(values: list[float]) -> str:
    m, s = mean_sd(values)
    return f"{m:.3f}" if s is None else f"{m:.3f} ± {s:.3f}"


def col(runs: list[dict], key: str) -> list[float]:
    return [r[key] for r in runs]


def signed(x: float, digits: int) -> str:
    return f"{x:+.{digits}f}"


def ladder_table(by_config: dict) -> list[str]:
    gap_a = statistics.mean(col(by_config["baseline_a"], "gap"))
    lines = ["| Rung | Seeds | Lab acc (%) | Lab F1 | Field acc (%) | Field F1 | Gap (points) | Closed vs A |",
             "|---|---|---|---|---|---|---|---|"]
    for name in LADDER:
        runs = by_config[name]
        closed = gap_a - statistics.mean(col(runs, "gap"))
        lines.append(f"| {LABELS[name]} | {len(runs)} | {pct(col(runs, 'lab_acc'))} | {f1(col(runs, 'lab_f1'))} "
                     f"| {pct(col(runs, 'field_acc'))} | {f1(col(runs, 'field_f1'))} | {pct(col(runs, 'gap'))} "
                     f"| {closed * 100:.1f} ({closed / gap_a:.0%}) |")
    before, after = by_config["effnet_b0_finetune_aug"], by_config["effnet_b0_field_finetune"]
    d = {k: (statistics.mean(col(after, k)) - statistics.mean(col(before, k))) * 100
         for k in ("lab_acc", "field_acc", "gap")}
    lines += ["", f"Field fine-tune: the gap changes by {signed(d['gap'], 1)} points, made of field accuracy "
              f"{signed(d['field_acc'], 1)} and lab accuracy {signed(d['lab_acc'], 1)}, so part of the narrower gap "
              "is lab accuracy lost, not field accuracy gained. The 100-photo slice and the field test both come "
              "from PlantDoc (near-duplicates kept on one side), so this measures adaptation to PlantDoc's photos, "
              "not to field photos in general."]
    floors = by_config["baseline_a"][0]["floors"]
    lines += ["", f"Floors: chance {floors['chance_accuracy']:.0%}; always predicting the largest training class "
              f"({floors['majority_class'].split('___')[1].replace('_', ' ')}) scores "
              f"{floors['majority_accuracy_test']:.1%} on the lab test and "
              f"{floors['majority_accuracy_field_test']:.1%} on the field test."]
    return lines


def ablation_table(by_config: dict) -> list[str]:
    lines = ["| Comparison | Arm | Lab acc (%) | Field acc (%) | Field F1 | Gap (points) "
             "| Δ field acc | Δ field F1 | Δ gap |",
             "|---|---|---|---|---|---|---|---|---|"]
    for title, first, second, first_arm, second_arm in ABLATIONS:
        a, b = by_config[first], by_config[second]
        d = {k: statistics.mean(col(a, k)) - statistics.mean(col(b, k)) for k in ("field_acc", "field_f1", "gap")}
        for i, (runs, arm) in enumerate(((a, first_arm), (b, second_arm))):
            deltas = (f"{signed(d['field_acc'] * 100, 1)} | {signed(d['field_f1'], 3)} | {signed(d['gap'] * 100, 1)}"
                      if i == 0 else " | | ")
            lines.append(f"| {title if i == 0 else ''} | {arm} | {pct(col(runs, 'lab_acc'))} "
                         f"| {pct(col(runs, 'field_acc'))} | {f1(col(runs, 'field_f1'))} "
                         f"| {pct(col(runs, 'gap'))} | {deltas} |")
    return lines


def short(cls: str) -> str:
    crop, disease = cls.split("___")
    disease = disease.replace("Tomato_", "").replace("_", " ")
    return f"{crop} {disease.lower()}" if disease != "healthy" else f"{crop} healthy"


def per_class_table(by_config: dict) -> list[str]:
    classes = list(by_config["baseline_a"][0]["per_class"])
    lines = ["| Model | " + " | ".join(short(c) for c in classes) + " | Most-predicted class share |",
             "|---|" + "---|" * (len(classes) + 1)]
    for name in PER_CLASS:
        runs = by_config[name]
        cells = [f"{statistics.mean(r['per_class'][c] for r in runs) * 100:.0f}" for c in classes]
        lines.append(f"| {LABELS[name]} | " + " | ".join(cells) + f" | {pct(col(runs, 'top_share'))} |")
    return lines


def lab_per_class_table(by_config: dict) -> list[str]:
    classes = list(by_config["baseline_a"][0]["lab_per_class"])
    lines = ["| Model | " + " | ".join(short(c) for c in classes) + " |",
             "|---|" + "---|" * len(classes)]
    for name in PER_CLASS:
        runs = by_config[name]
        cells = [f"{statistics.mean(r['lab_per_class'][c] for r in runs) * 100:.1f}" for c in classes]
        lines.append(f"| {LABELS[name]} | " + " | ".join(cells) + " |")
    return lines


def error_table(by_config: dict) -> list[str]:
    """Final model, field test: per-class precision, recall and F1 (mean over seeds), and each class's
    most frequent wrong prediction, counted over all seeds."""
    runs = by_config[FINAL_MODEL]
    classes = list(runs[0]["per_class"])
    k = len(classes)
    lines = ["| True class | Photos | Precision | Recall | F1 | Most frequent wrong prediction (share of the class) |",
             "|---|---|---|---|---|---|"]
    for i, c in enumerate(classes):
        prec, rec, f1s = [], [], []
        for r in runs:
            cm = r["field_cm"]
            tp, row_n, col_n = cm[i][i], sum(cm[i]), sum(cm[j][i] for j in range(k))
            p = tp / col_n if col_n else 0.0
            q = tp / row_n
            prec.append(p)
            rec.append(q)
            f1s.append(2 * p * q / (p + q) if p + q else 0.0)
        wrong = [sum(r["field_cm"][i][j] for r in runs) if j != i else -1 for j in range(k)]
        j = max(range(k), key=wrong.__getitem__)
        total = sum(sum(r["field_cm"][i]) for r in runs)
        lines.append(f"| {short(c)} | {sum(runs[0]['field_cm'][i])} | {f1(prec)} | {f1(rec)} | {f1(f1s)} "
                     f"| {short(classes[j])} ({wrong[j] / total:.0%}) |")
    return lines


def called_healthy(run: dict) -> float:
    """Share of diseased field photos the model calls healthy."""
    healthy = list(run["per_class"]).index("Tomato___healthy")
    diseased = [row for i, row in enumerate(run["field_cm"]) if i != healthy]
    return sum(row[healthy] for row in diseased) / sum(map(sum, diseased))


def run_rows(by_config: dict) -> list[dict]:
    order = LADDER + [n for n in LABELS if n not in LADDER]
    return [r for name in order for r in by_config[name]]


def every_run_table(by_config: dict) -> list[str]:
    lines = ["| Config | Seed | Lab acc (%) | Field acc (%) | Field F1 | Best epoch | Epochs run | Commit |",
             "|---|---|---|---|---|---|---|---|"]
    for r in run_rows(by_config):
        lines.append(f"| `{r['config']}` | {r['seed']} | {r['lab_acc'] * 100:.1f} | {r['field_acc'] * 100:.1f} "
                     f"| {r['field_f1']:.3f} | {r['best_epoch'] or '–'} | {r['epochs_run'] or '–'} "
                     f"| `{r['commit']}` |")
    return lines


def write_csv(by_config: dict) -> None:
    fields = ["config", "seed", "lab_acc", "lab_f1", "field_acc", "field_f1", "gap", "top_share",
              "best_epoch", "epochs_run", "commit", "folder"]
    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(run_rows(by_config))


def main() -> None:
    by_config = load_runs()
    lab_n, field_n = next(iter(by_config.values()))[0]["n"]
    class_n = by_config["baseline_a"][0]["field_class_n"]
    md = [
        "# Results",
        "",
        "Generated by `scripts/summarise_results.py` from `results/runs/`; do not edit by hand.",
        f"Lab test: PlantVillage, n = {lab_n}. Field test: PlantDoc, n = {field_n}. 10 classes.",
        "Values are mean ± sample standard deviation over seeds 0–2; Baseline A is one run (the linear SVM's "
        "objective has a single optimum, so the seed does not change the result). Gap = lab accuracy − field accuracy, in percentage points. "
        "Closed vs A = Baseline A's gap minus this gap, and its share of A's gap.",
        "PlantVillage was split by photo, so most lab test photos share a leaf with training and lab accuracy is "
        "probably too high (README, Split by leaf).",
        "",
        "## Table 1: the ladder",
        "",
        *ladder_table(by_config),
        "",
        "## Table 2: ablations",
        "",
        "Δ = first arm minus second arm, using the means; a positive Δ field acc favours the first arm.",
        "",
        *ablation_table(by_config),
        "",
        "- Ablation 3: the frozen arm stopped at the 30-epoch cap with validation F1 still rising, so it may be "
        "under-trained.",
        "- Ablation 4: the same images and settings, cached at 160 px instead of 224 px, so the random crops are "
        "160 px too.",
        "- Architecture: not a single change; each model keeps its own torchvision head "
        "(dropout 0.0 for ResNet-50, 0.2 for EfficientNet-B0). All other settings are copied from "
        "EfficientNet-B0 untuned, and ResNet-50's field accuracy varies far more across seeds.",
        "",
        "## Table 3: field accuracy per class (%)",
        "",
        f"Mean over seeds. Each class has between {min(class_n)} and {max(class_n)} field photos, "
        "so single-class differences are noisy. "
        "Most-predicted class share = fraction of field photos assigned to the single most-predicted class "
        "(a uniform classifier gives about 10%).",
        "",
        *per_class_table(by_config),
        "",
        "## Table 4: every run",
        "",
        "The field fine-tune keeps its last epoch (fixed 20 epochs, no selection); Baseline A has no epochs. "
        "Each run folder's `config.toml` is a verbatim copy of the config file, so seeds 1 and 2 show "
        "`seed = 0`; the seed actually used is passed with `--seed` and recorded in `run.json` and "
        "`metrics.json`, which is where this table reads it.",
        "",
        *every_run_table(by_config),
        "",
        "## Table 5: field errors of the final model",
        "",
        "Final model (EfficientNet-B0 with field fine-tune, 100 photos), PlantDoc field test. "
        "Precision, recall and F1 are means ± SD over seeds 0–2; "
        "recall is the per-class accuracy of Table 3. The wrong-prediction share is counted over all three seeds.",
        "",
        *error_table(by_config),
        "",
        "Diseased field photos called healthy: "
        f"{pct([called_healthy(r) for r in by_config[FINAL_MODEL]])}% (mean ± SD over seeds 0–2).",
        "",
        "## Table 6: lab accuracy per class (%)",
        "",
        "Mean over seeds, PlantVillage lab test; the same models as Table 3. Shows where the field fine-tune "
        "loses lab accuracy.",
        "",
        *lab_per_class_table(by_config),
        "",
    ]
    OUT_MD.write_text("\n".join(md))
    write_csv(by_config)
    print(f"wrote {OUT_MD.relative_to(REPO_ROOT)} and {OUT_CSV.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
