"""Check how far the PlantVillage split shares leaves across train, val and test,
and write a second split that keeps each identified leaf on one side.

    python scripts/leaf_split_check.py           # print the overlap in data/splits/splits.csv
    python scripts/leaf_split_check.py --write   # also write data/splits_by_leaf/splits.csv

Leaf identifiers come from PlantVillage's own leaf-map.json. In the second split,
photos without one go to train only. One is left out, because its camera series
also has identified leaves.
Mosaic virus has no identifiers, so it is absent from that split's val and test.
The PlantDoc rows are copied unchanged.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from make_splits import CLASSES, COLUMNS, OUT_DIR, PV_TEST_FRACTION, PV_VAL_FRACTION, RAW_DIR, REPO_ROOT, SEED

LEAF_MAP = RAW_DIR / "plantvillage" / "leaf-map.json"
LEAF_SPLIT_CSV = REPO_ROOT / "data" / "splits_by_leaf" / "splits.csv"


def file_key(path: str) -> str:
    """The original camera file name, as leaf-map.json spells it."""
    return Path(path).stem.split("___")[-1].split("copy")[0].strip().lower()


def add_leaves(pv: pd.DataFrame) -> pd.DataFrame:
    leaf_map = json.loads(LEAF_MAP.read_text())
    leaves = []
    for path, cls in zip(pv["path"], pv["source_class"]):
        matches = [m for m in leaf_map.get(file_key(path), []) if m.split(":::")[0] == cls]
        leaves.append(matches[0] if len(matches) == 1 else None)
    series = [re.sub(r"\d.*$", "", file_key(p)).strip() for p in pv["path"]]
    return pv.assign(leaf=leaves, series=series)


def report_overlap(pv: pd.DataFrame) -> None:
    known = pv[pv["leaf"].notna()]
    print(f"{len(known)} of {len(pv)} photos have a leaf identifier ({known['leaf'].nunique()} leaves)")
    train_leaves = set(known.loc[known["split"] == "train", "leaf"])
    for split in ("val", "test"):
        rows = known[known["split"] == split]
        shared = int(rows["leaf"].isin(train_leaves).sum())
        total = int((pv["split"] == split).sum())
        print(f"{split}: {total} photos, {len(rows)} with an identifier, "
              f"{shared} show a leaf also in train ({shared / total:.1%} of all)")


def split_by_leaf(pv: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    parts = []
    for cls in CLASSES:
        rows = pv[pv["class"] == cls].sort_values("path")
        # An unidentified photo from an identified series could show a leaf in test.
        doubtful = rows["leaf"].isna() & rows["series"].isin(rows.loc[rows["leaf"].notna(), "series"])
        rows = rows[~doubtful]
        sizes = rows.groupby("leaf").size().sort_index()
        want = {"test": round(len(rows) * PV_TEST_FRACTION), "val": round(len(rows) * PV_VAL_FRACTION)}
        side, taken = {}, {"test": 0, "val": 0}
        for leaf in sizes.index[rng.permutation(len(sizes))]:
            for split in ("test", "val"):
                if taken[split] + sizes[leaf] <= want[split]:
                    side[leaf] = split
                    taken[split] += sizes[leaf]
                    break
        parts.append(rows.assign(split=rows["leaf"].map(side).fillna("train")))
    return pd.concat(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", action="store_true", help="also write the split that keeps leaves together")
    args = parser.parse_args()

    splits = pd.read_csv(OUT_DIR / "splits.csv")
    pv = add_leaves(splits[splits["dataset"] == "plantvillage"])
    print("current split")
    report_overlap(pv)
    if not args.write:
        return

    new = split_by_leaf(pv, np.random.default_rng(SEED))
    assert (new[new["leaf"].notna()].groupby("leaf")["split"].nunique() == 1).all(), "a leaf is in two splits"
    print("\nsplit by leaf")
    report_overlap(new)
    out = pd.concat([new[COLUMNS], splits[splits["dataset"] == "plantdoc"]])
    out = out.sort_values(["dataset", "split", "class", "path"])
    print(out.groupby(["class", "split"]).size().unstack(fill_value=0).to_string())
    LEAF_SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(LEAF_SPLIT_CSV, index=False, lineterminator="\n")
    print(f"wrote {LEAF_SPLIT_CSV.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
