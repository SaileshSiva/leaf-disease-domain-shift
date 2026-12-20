"""Starting a run: seeding, and a folder that records what the run was.

    from leafshift.run import seed_everything, start_run
    with start_run(cfg, config_path) as run_dir:
        seed_everything(cfg["seed"])
        ...                                   # train and evaluate; print freely
        save_results(run_dir / "metrics.json", metrics)

Each run gets results/runs/<config name>_seed<N>_<YYYYMMDD-HHMMSS>/, never
reused, holding:
    config.toml   the config file, copied byte for byte
    log.txt       everything the run printed, warnings and errors included
    run.json      seed actually used, start and end time, status, git commit
                  (and whether there were uncommitted changes), command,
                  library versions and the splits hash
    metrics.json  written by the training script
The seed in run.json is the one used; it differs from config.toml when the
command line overrode it.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from leafshift.data import DEFAULT_SIZE, REPO_ROOT, cache_dir_for, load_cache_meta

RUNS_DIR = REPO_ROOT / "results" / "runs"
PACKAGES = ("numpy", "pandas", "Pillow", "scikit-learn", "torch", "torchvision")


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, numpy and torch (CPU, CUDA and MPS: torch.manual_seed covers all three).

    deterministic=True also asks torch for deterministic kernels. Ops without a
    deterministic version only warn, so a run never fails for this; the GPU can
    still differ from the CPU in the last digits. CUBLAS_WORKSPACE_CONFIG is
    what CUDA needs for deterministic matrix products (PyTorch reproducibility
    notes); it has no effect on a Mac.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
        return len(text)

    def flush(self):
        for s in self.streams:
            s.flush()


def find_source_run(name: str, seed: int, runs_dir: Path = RUNS_DIR) -> dict:
    """The committed, finished run of config `name` with this seed, and its checkpoint.

    Checkpoints are not committed, so in a fresh clone the committed run has no best.pt.
    Then exactly one finished, uncommitted rerun with a best.pt is used instead.
    """
    committed = set(_git("ls-files", str(runs_dir)).splitlines())
    committed_runs, reruns = [], []
    for run_json in sorted(runs_dir.glob(f"{name}_seed{seed}_*/run.json")):
        info = json.loads(run_json.read_text())
        if info["name"] == name and info["seed"] == seed and info["status"] == "finished":
            if str(run_json.relative_to(REPO_ROOT)) in committed:
                committed_runs.append((run_json.parent, info))
            elif (run_json.parent / "best.pt").exists():
                reruns.append((run_json.parent, info))
    if len(committed_runs) != 1:
        raise FileNotFoundError(f"expected one committed, finished run of {name} with seed {seed}; "
                                f"found {len(committed_runs)}")
    is_committed = True
    run_dir, info = committed_runs[0]
    if not (run_dir / "best.pt").exists():
        if not reruns:
            raise FileNotFoundError(f"{run_dir / 'best.pt'} is missing and no local rerun has one; "
                                    f"run `python scripts/train.py configs/{name}.toml --seed {seed}`")
        if len(reruns) > 1:
            raise FileNotFoundError(f"{run_dir / 'best.pt'} is missing and {len(reruns)} local reruns "
                                    f"have one; keep only one")
        is_committed = False
        run_dir, info = reruns[0]
    checkpoint = run_dir / "best.pt"
    return {"run": str(run_dir.relative_to(REPO_ROOT)), "committed": is_committed,
            "git_commit": info["git_commit"], "checkpoint": checkpoint,
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}


@contextmanager
def start_run(cfg: dict, config_path: str | Path, runs_dir: Path = RUNS_DIR):
    started = datetime.now().astimezone()
    run_dir = runs_dir / f"{cfg['name']}_seed{cfg['seed']}_{started:%Y%m%d-%H%M%S}"
    info = {
        "name": cfg["name"],
        "seed": cfg["seed"],
        "config": cfg,
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "started": started.isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_uncommitted_changes": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "splits_csv_sha256": load_cache_meta(cache_dir_for(cfg.get("image_size", DEFAULT_SIZE)))["splits_csv_sha256"],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {p: version(p) for p in PACKAGES},
    }
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config_path, run_dir / "config.toml")

    clock = time.perf_counter()
    stdout, stderr = sys.stdout, sys.stderr
    with (run_dir / "log.txt").open("w", buffering=1) as log:  # line-buffered, so a long run can be watched
        sys.stdout, sys.stderr = _Tee(stdout, log), _Tee(stderr, log)
        print(f"run folder: {run_dir.relative_to(REPO_ROOT) if run_dir.is_relative_to(REPO_ROOT) else run_dir}")
        try:
            yield run_dir
            info["status"] = "finished"
        except BaseException:
            info["status"] = "failed"
            traceback.print_exc(file=log)  # the terminal gets it once, when the error reaches the top
            raise
        finally:
            sys.stdout, sys.stderr = stdout, stderr
            info["finished"] = datetime.now().astimezone().isoformat(timespec="seconds")
            info["duration_s"] = round(time.perf_counter() - clock, 1)
            (run_dir / "run.json").write_text(json.dumps(info, indent=2) + "\n")
