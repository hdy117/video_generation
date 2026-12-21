# Latent & Text Cache Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Offline-cache Wan2.1 VAE video latents and frozen CLIP text embeddings into memmap files so DiT flow-matching training only reads cached tensors.

**Architecture:** `LatentCachePipeline` reads the preprocessed `uint8 [N, 50, 120, 160, 3]` arrays, crops to `encode_frames=49` (`T % 4 == 1`), encodes in batches with the frozen `WanVaeAdapter`, and streams fp16 latents into a memmap. Text prompts (51 classes × 7 prompts + 1 empty CFG prompt) are encoded once with a frozen CLIP `CLIPTextModel`. Both artifacts are written under `data/latents/ucf101_51va/` with a `cache_meta.json`.

**Tech Stack:** Python 3.12, PyTorch, transformers (CLIPTextModel/CLIPTokenizer), numpy memmap, PyYAML.

**Spec:** user-approved design in session (see AGENTS.md workflow section added in Task 6).

## Global Constraints

- Do not modify `vae/wan2.1/` source tree; load `wan/modules/vae.py` via `importlib` as `WanVaeAdapter` already does.
- No auto commit/push (AGENTS.md §1.6).
- One main class per file, files < 250 lines, dataclass configs, dependency injection via `factory.py`, shape contract in every docstring.
- Video VAE input: `float [B, 3, T, H, W] in [-1, 1]`, `T % 4 == 1`, `H % 8 == 0`, `W % 8 == 0`; latent `[B, 16, (T-1)//4+1, H/8, W/8]`.
- Data: `50` frames cropped to `49` (drop last frame); 160×120 → latent `[N, 16, 13, 15, 20]`.
- CLIP text: frozen ViT-B/32, `max_length=77`, output `[N, 77, 512]` + `[N, 77]` mask; empty prompt `""` is the CFG unconditional row.
- VRAM ≤ 16 GB; batch size 8 for Wan VAE encode (~2.9 GB peak).

## Review Focus

- Non-string or empty prompt list passed to `ClipTextEncoder.encode` → clear `ValueError`, empty string `""` must still be accepted.
- Prompts longer than `max_length` are truncated, still `[N, L, D]`.
- Source split shorter than `encode_frames` or with 0 clips → `ValueError` before any partial output.
- Missing `captions.json` / `{split}.npy` / `{split}_labels.npy` → `FileNotFoundError` naming the path.
- Batch tail when `N % batch_size != 0` must be encoded and written, not dropped.

---

### Task 1: Shared dtype resolver

**Files:**
- Create: `src/vidgen/utils/dtypes.py`
- Create: `tests/test_dtypes.py`
- Modify: `src/vidgen/models/wan_vae.py` (import `resolve_dtype` from utils, keep re-export)

**Interfaces:**
- Produces: `resolve_dtype(name: str) -> torch.dtype`, `SUPPORTED_DTYPES: tuple[torch.dtype, ...]`

- [ ] Write `tests/test_dtypes.py`: maps float32/float16/bfloat16; rejects `"int8"`.
- [ ] Run it; expect ImportError/ModuleNotFoundError (RED).
- [ ] Create `utils/dtypes.py`; update `wan_vae.py` to import from it.
- [ ] Run `python -m pytest tests/test_dtypes.py tests/test_wan_vae.py -q`; PASS.

### Task 2: Generic memmap array writer

**Files:**
- Create: `src/vidgen/utils/memmap_writer.py`
- Create: `tests/test_memmap_writer.py`

**Interfaces:**
- Produces:
  - `MemmapArrayWriter(path: Path, capacity: int, item_shape: tuple[int, ...], dtype: np.dtype | str)`
  - `.open() -> MemmapArrayWriter`, `.append(item: np.ndarray) -> int`, `.finalize() -> int`
  - Writes via `{stem}.tmp.npy` and compacts to written count; rejects wrong shape/dtype/exceeding capacity.

- [ ] Write failing tests: fp16 round-trip, compaction when fewer appended, wrong shape/dtype rejected, capacity exceeded rejected.
- [ ] Implement `MemmapArrayWriter` (mirror `MemmapClipWriter`, dtype-agnostic).
- [ ] Run tests; PASS.

### Task 3: CLIP text encoder + config

**Files:**
- Create: `src/vidgen/models/clip_text_encoder.py`
- Create: `tests/test_clip_text_encoder.py`
- Modify: `src/vidgen/config.py` (`ClipTextConfig`, `load_clip_text_config`)
- Modify: `src/vidgen/models/__init__.py` (export `ClipTextEncoder`, `EncodedText`)
- Modify: `src/vidgen/factory.py` (`build_clip_text_encoder`)

**Interfaces:**
- Produces:
  - `ClipTextConfig(model_dir: Path, max_length: int = 77, device: str = "cuda", dtype: str = "bfloat16")`
  - `load_clip_text_config(path: Path) -> ClipTextConfig`
  - `@dataclass EncodedText(embeddings: Tensor [N,L,D], attention_mask: Tensor [N,L] bool)`
  - `ClipTextEncoder(model_dir: Path, *, device="cuda", dtype=torch.bfloat16, max_length=77)` with `.hidden_dim`, `.max_length`, `.encode(prompts: Sequence[str]) -> EncodedText`
  - `build_clip_text_encoder(config: ClipTextConfig) -> ClipTextEncoder`

- [ ] Write failing tests using a tiny CLIPTextModel + tiny CLIPTokenizer in `tmp_path` (vocab chars, bos/eos ids 0/1, hidden_size=16, 2 layers, max_position_embeddings=16): output shapes `[N, L, D]`, mask `[N, L]`, empty string mask sum == 2, long prompt truncation to L, rejects empty prompt list and non-string, model params frozen, config loader defaults/validation.
- [ ] Implement config + encoder + factory; run tests; PASS.

### Task 4: Latent cache config + factory

**Files:**
- Create: `configs/latent_cache.yaml`
- Modify: `src/vidgen/config.py` (`LatentCacheConfig`, `load_latent_cache_config`, refactor vae parsing helper)
- Modify: `src/vidgen/factory.py` (`build_latent_cache_pipeline`)

**Interfaces:**
- Produces:
  - `LatentCacheConfig(source_dir, output_dir, vae: WanVaeConfig, text: ClipTextConfig, splits=("train","test"), encode_frames=49, batch_size=8, save_dtype="float16")`
  - `load_latent_cache_config(path: Path) -> LatentCacheConfig`

- [ ] Write failing tests: YAML parsing with nested `vae`/`text`, defaults, rejects `encode_frames=50` (not 4k+1), non-positive batch size, missing sections.
- [ ] Implement; run tests; PASS.

### Task 5: LatentCachePipeline + CLI

**Files:**
- Create: `src/vidgen/data/latent_cache.py`
- Create: `scripts/cache_latents.py`
- Create: `tests/test_latent_cache.py`
- Modify: `src/vidgen/factory.py` (wire pipeline: WanVaeAdapter + ClipTextEncoder)

**Interfaces:**
- Produces:
  - `LatentCacheReport(output_dir: Path, split_counts: dict[str, int], latent_shape: tuple[int, ...], text_rows: int)`
  - `LatentCachePipeline(config: LatentCacheConfig, vae: WanVaeAdapter, text_encoder: ClipTextEncoder)` with `.run() -> LatentCacheReport`
  - Outputs in `output_dir`: `latents_{split}.npy` fp16 `[N,16,13,15,20]`, `{split}_labels.npy` copy, `text_embeds.npy` fp16 `[358,77,512]`, `text_mask.npy` uint8 `[358,77]`, `text_index.json` (`unconditional_row`, `class_rows`, `prompts`), `cache_meta.json` (config, counts, latent per-channel mean/std, created_at).
  - `build_latent_cache_pipeline(config) -> LatentCachePipeline`
  - CLI `python scripts/cache_latents.py --config configs/latent_cache.yaml`

- [ ] Write failing tests with tiny WanVAE_ adapter (dim=4, z_dim=16, dim_mult=[1,1,1,1], temperal_downsample=[False,True,True]) and tiny CLIP fixture, synthetic `train.npy [3,50,8,8,3] uint8`, captions.json: output shapes/dtypes, values match direct adapter encode (fp16 tolerance), tail batch, labels copied, text rows = prompts + 1 empty row, mask empty row sum == 2, meta mean/std finite; errors for T < encode_frames, missing files, 0 clips.
- [ ] Implement pipeline + script; run tests; PASS.

### Task 6: Docs, AGENTS.md workflow, .gitignore

**Files:**
- Modify: `AGENTS.md` (workflow wireframe section, commands, repo structure, status)
- Modify: `.gitignore` (add `ckpt/`)

- [ ] Add workflow section with the 3-stage wireframe (preprocess → latent/text cache → DiT).
- [ ] Add `python scripts/cache_latents.py --config configs/latent_cache.yaml` command.
- [ ] Add `ckpt/` to `.gitignore`.
- [ ] Run full `python -m pytest tests/ -q`; all PASS.
- [ ] Run real cache once in background: `PYTHONPATH=src python scripts/cache_latents.py --config configs/latent_cache.yaml`.
