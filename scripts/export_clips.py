#!/usr/bin/env python
"""Export per-clip .npy + .mp4 pairs from already preprocessed arrays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from videogen.config import load_data_config
from videogen.factory import build_clip_exporter

DEFAULT_CONFIG = Path("configs/data_ucf101_51va.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_data_config(args.config)
    output_dir = config.preprocess.output_dir
    meta_path = output_dir / "meta.json"
    if not meta_path.exists():
        raise SystemExit(f"{meta_path} not found; run scripts/preprocess.py first")

    meta = json.loads(meta_path.read_text())
    class_names = meta["class_names"]
    exporter = build_clip_exporter(config)
    counts: dict[str, int] = {}
    for split in ("train", "test"):
        if not (output_dir / f"{split}.npy").exists():
            continue
        counts[split] = exporter.export_split(
            split=split,
            array_path=output_dir / f"{split}.npy",
            labels_path=output_dir / f"{split}_labels.npy",
            ids_path=output_dir / f"{split}_ids.json",
            class_names=class_names,
            clips_root=output_dir / "clips",
        )
        print(f"{split}: wrote {counts[split]} .npy + .mp4 pairs")

    meta["clip_files"] = {"root": "clips", "counts": counts}
    meta.setdefault("preprocess", {})["save_clip_files"] = True
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"clip files under {output_dir / 'clips'}")


if __name__ == "__main__":
    main()
