#!/usr/bin/env python
"""Encode preprocessed clips and prompts into the offline latent/text cache."""

from __future__ import annotations

import argparse
from pathlib import Path

from videogen.config import load_latent_cache_config
from videogen.factory import build_latent_cache_pipeline

DEFAULT_CONFIG = Path("configs/latent_cache.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_latent_cache_config(args.config)
    report = build_latent_cache_pipeline(config).run()

    print(f"cache written to {report.output_dir}")
    for split, count in report.split_counts.items():
        print(f"  {split:5s}: {count} latents, shape per clip {report.latent_shape}")
    print(f"  text prompts: {report.text_rows} rows (last row = empty CFG prompt)")


if __name__ == "__main__":
    main()
