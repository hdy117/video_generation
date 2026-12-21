# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

From-scratch tiny text-to-video model (latent DiT + tiny 3D VAE, rectified flow, frozen CLIP text conditioning) for learning; single RTX 5080 Laptop 16 GB VRAM. **`AGENTS.md` is the authoritative project contract** — read it before changing code; its coding principles (Python + OOP, composition over inheritance, interfaces vs implementations, `@dataclass` configs, dependency injection via `factory.py`, one main class per file, files < 250 lines, shape in every docstring) are review gates, not suggestions. Do not commit/push unless explicitly asked.

Current state: only the **data phase** is implemented (`src/vidgen/data/`, `utils/`, `config.py`, `factory.py`, 3 CLI scripts). There is no `models/`, `training/`, `sampling/`, or `interfaces/` package yet.

## Commands

```bash
# Tests (pyproject sets pythonpath=["src"], so no install needed for pytest)
python -m pytest tests/ -q
python -m pytest tests/test_pipeline.py::test_name -q

# CLI scripts need the package importable: either `pip install -e .` or PYTHONPATH=src
PYTHONPATH=src python scripts/download_dataset.py --config configs/data_ucf101_51va.yaml
PYTHONPATH=src python scripts/preprocess.py       --config configs/data_ucf101_51va.yaml
PYTHONPATH=src python scripts/export_clips.py     --config configs/data_ucf101_51va.yaml
```

Dependencies live in `pyproject.toml` (`torch`, `pyarrow`, `av`, `Pillow`, `matplotlib`, `modelscope`, `PyYAML`, `numpy`). The parquet tests and `parquet_source.py` require `pyarrow`; if the active interpreter lacks it, those test files fail at collection.

## Data spec (source of truth: `configs/data_ucf101_51va.yaml` and `docs/design.md` top note)

`MTEB/UCF101-51VA` → uint8 clips `[N, 50, 120, 160, 3]` (T, H, W, channels-last), 10 Hz, 5 s. Source 320×240 is resized (PIL bicubic) to 160×120. Clips shorter than 5 s are **discarded, never padded** (`ShortClipError`). `AGENTS.md`'s v1 table still says 128×128 — stale; several module docstrings still say "128x128" — stale. 160×120 is current, and latent/token shapes must be re-derived for it.

## Architecture: config → factory → CLI

All wiring is in `src/vidgen/factory.py`: `build_*` functions take frozen dataclasses from `config.py` (`load_data_config` parses YAML and rejects missing sections early) and inject collaborators into classes. CLI scripts in `scripts/` only do parse args → build → run → print. Components take their collaborators via constructor; nothing reads global config. New components should follow this pattern (and the `scripts/` layout in `AGENTS.md` §4).

### Preprocessing pipeline (`PreprocessPipeline.run`)

Two passes so expensive decode is only done for clips that can yield a window:

1. `discover_split_files` groups `raw_dir/data/<split>-*.parquet` by the filename prefix before `-`.
2. **Pass 1** — `DatasetScanner.scan`: probes container metadata via `AvVideoReader.probe` (falls back to full decode when duration/fps missing) without storing frames; `DurationSelector.select` keeps probes with `duration_s >= prefer_min_duration_s`. `DatasetScanner.load_class_names` requires dataset label names to exactly equal `CLASS_NAMES` (51 classes in `captions.py`), otherwise it raises.
3. **Pass 2** — stream selected rows with `ParquetVideoSource.iter_clips`; decode bytes with `AvVideoReader.read`; `ClipPreprocessor.build` picks a random `start_s` (seeded deterministically from config seed + split/shard/row), samples a 10 Hz grid with `TemporalSampler`, resizes with `FrameResizer`; a `ShortClipError` here skips the clip and counts it. Per-row exceptions are recorded as `SourceFailure`, never abort the run.
4. `MemmapClipWriter` writes `{split}.npy` via a `.tmp.npy` and compacts to the number actually written. Written alongside: `{split}_labels.npy`, `{split}_ids.json`, `captions.json`, `meta.json` (`MetaWriter`, includes counts, duration summary, failures, label histogram), `previews/` grids + histogram (`DataPreviewWriter`), and per-clip `clips/{split}/{class}/{idx}_{stem}.{npy,mp4,txt}` plus `index.json` (`ClipFileExporter`).

Parquet rows have `video` as either `struct<bytes, path>` (HuggingFace Video format) or raw bytes; `ParquetVideoSource._unpack_video` handles both. Class names are read from the HF schema metadata `b"huggingface"` → `info.features.label.names`.

### Captions

`CaptionBank` maps each UCF101 class to 1 canonical phrase (`CANONICAL_PHRASES`) + 6 template expansions (`TEMPLATES`); `write_json` serializes all prompts to `outputs/.../captions.json` for later training reuse. Adding/renaming a class requires updating `CLASS_NAMES`, `CANONICAL_PHRASES`, and the scanner's equality check still passes.

### Video I/O

`src/vidgen/utils/video_io.py`: `AvVideoReader` decodes/probes in-memory bytes with PyAV (no temp files); `write_mp4` encodes libx264 (falls back to mpeg4 if unavailable) and requires even width/height for yuv420p.

## Tests

`tests/conftest.py` provides `encode_video_bytes`, `make_frames` (pixel value encodes frame index), and the `video_bytes_factory` fixture for synthetic in-memory MP4s. Higher-level tests (`test_pipeline.py`, `test_parquet_source.py`) build tiny synthetic parquet shards with the HF metadata schema and run `build_data_preprocessor` end-to-end on `tmp_path`. Tests use real temp directories; add tests alongside any new class per `AGENTS.md` §2.6.

When new phases land (VAE, latent cache, DiT, sampling), note the protocol in `AGENTS.md` §6: overfit 8 clips is a mandatory gate before full training, and `bench.py` gates any new config on 16 GB VRAM.
