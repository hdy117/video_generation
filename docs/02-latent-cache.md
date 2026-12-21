# 02 — Latent & Text Cache（当前状态）

> 基于 `data/latents/ucf101_51va/cache_meta.json`（生成时间 2026-12-21T09:54:52Z）与离线校验结果。
> 源数据：`data/processed/ucf101_51va/`（160×120，10 Hz，50 帧 uint8 T-H-W-C，见 `docs/01-data.md`）。
> 目的：训练前把全部视频编码成 Wan2.1 VAE latent、把全部 prompt 编码成 CLIP text embedding，训练循环只读 memmap，不再运行 VAE / CLIP。

## 1. 流水线

```text
阶段 1：数据预处理（已实现）
  MTEB/UCF101-51VA parquet
    ──decode / 10Hz / resize 160×120──► data/processed/ucf101_51va/
         train.npy [3275, 50, 120, 160, 3] uint8
         test.npy  [1222, 50, 120, 160, 3] uint8
         captions.json (51 类 × 7 prompts) / *_labels.npy / meta.json
                            │
阶段 2：Latent & Text Cache（本文件，scripts/cache_latents.py）
                            ▼
  video [N,50,120,160,3] uint8
    │ 裁成 49 帧 (T = 4k+1) → [-1,1] → [N,3,49,120,160]
    ▼
  frozen Wan2.1 VAE encode (bf16, no grad)
    ▼
  latents_{split}.npy  [N, 16, 13, 15, 20] fp16 memmap

  captions.json 357 条 prompts + "" = 358 条
    │ tokenize max_length=77
    ▼
  frozen CLIP ViT-B/32 text tower
    ▼
  text_embeds.npy  [358, 77, 512] fp16
  text_mask.npy    [358, 77]      uint8
  text_index.json  class → prompt rows（第 357 行 = "" 供 CFG）
  cache_meta.json  配置 / counts / latent per-channel mean·std
                            │
阶段 3：DiT + Flow Matching（下一步）
                            ▼
  Dataset 只读 memmap：latent [B,16,13,15,20] + text [B,77,512] (+mask)
```

## 2. Wan2.1 VAE 适配（`vg/models/wan_vae.py`）

- **不改 `vae/wan2.1/`**：`load_wan_vae_module` 用 `importlib.util.spec_from_file_location` 按路径加载 `vae/wan2.1/wan/modules/vae.py` 单文件，不触发 `wan/__init__.py` 的 t5/clip 重型导入。
- **权重**：`vae/wan2.1/ckpt/Wan2.1_VAE.pth`（126.9M 参数），参数冻结（`eval()`, `requires_grad_(False)`），bf16 autocast（权重保持 fp32，与 Wan 官方 `WanVAE` 行为一致）。
- **接口**：`WanVaeAdapter.encode(video)` / `.decode(latent)`：

| 方向 | 输入 shape / 取值 | 输出 shape / 取值 |
|---|---|---|
| `encode` | `float [B, 3, T, H, W] ∈ [-1, 1]`，`T = 4k+1`，`H % 8 == 0`，`W % 8 == 0` | `float [B, 16, (T-1)//4+1, H//8, W//8]`（已按 Wan mean/std 标准化） |
| `decode` | `float [B, 16, T_lat, H_lat, W_lat]` | `float [B, 3, 4*T_lat-3, 8*H_lat, 8*W_lat] ∈ [-1, 1]`（clamp） |

- **帧数硬约束 `T = 4k + 1`**：Wan 原生 encoder 按 1, 4, 4, … 分块，T=50 时会静默丢掉第 50 帧；adapter 显式校验并抛 `ValueError`。数据 50 帧编码前裁成 **49 帧**（丢弃最后一帧）。
- 实测（160×120、49 帧、RTX 5080 Laptop）：latent `[1, 16, 13, 15, 20]`，encode+decode PSNR ≈ 34.9 dB，peak VRAM ≈ 0.92 GB；bf16 单条 encode ≈ 0.18 s / decode ≈ 0.26 s；batch 8 encode ≈ 0.465 s/clip（peak 2.92 GB），batch 16 ≈ 0.438 s/clip（peak 5.30 GB）。
- 480p×81 帧仅作对照：encode 9.7 s / 7.2 GB，decode 16.6 s / 8.7 GB——当前 160×120 数据完全不需要。

## 3. 文本编码（`vg/models/clip_text_encoder.py`）

- **模型**：frozen CLIP ViT-B/32 text tower（`CLIPTextModel`，63M 参数，冻结），权重来自 ModelScope `openai-mirror/clip-vit-base-patch32`，本地目录 `ckpt/clip-vit-base-patch32`（`ckpt/` 已 gitignore）。
- **接口**：`ClipTextEncoder.encode(prompts: Sequence[str]) -> EncodedText(embeddings [N, 77, 512], attention_mask [N, 77] bool)`；`max_length=77`，超长截断；空列表 / 非 str 抛 `ValueError`。
- **空 prompt**：`""` → token `[BOS, EOS]` 共 2 个有效 token（mask sum = 2），作为 CFG 的 unconditional embedding。
- **缓存行序**：按 `captions.json` 的 `class_names` 顺序依次排列每类的 7 条 prompts（类 `i` 占 `[7i, 7i+6]`），最后一行 `357` 是空串（`unconditional_row = 357`）。
  - `ApplyEyeMakeup → 0..6`、`PlayingCello → 231..237`、`WritingOnBoard → 350..356`。
- 实测：357 条 prompts 在 CUDA 上 < 1 s，peak VRAM 0.77 GB。

## 4. 输出产物（`data/latents/ucf101_51va/`，~576 MB）

| 文件 | 形状 / dtype | 大小 | 说明 |
|---|---|---|---|
| `latents_train.npy` | `[3275, 16, 13, 15, 20]` fp16 | 408.7 MB | Wan2.1 VAE latent（已标准化） |
| `latents_test.npy` | `[1222, 16, 13, 15, 20]` fp16 | 152.5 MB | 同上 |
| `train_labels.npy` | `[3275]` int64 | 26 KB | 与 `data/processed/.../train_labels.npy` 完全一致 |
| `test_labels.npy` | `[1222]` int64 | 10 KB | 同上 |
| `text_embeds.npy` | `[358, 77, 512]` fp16 | 28.2 MB | CLIP text tower `last_hidden_state` |
| `text_mask.npy` | `[358, 77]` uint8 | 27 KB | 1 = 有效 token，0 = padding |
| `text_index.json` | — | 24 KB | `unconditional_row`、`class_rows`、`prompts` |
| `cache_meta.json` | — | 2.4 KB | 配置、counts、latent per-channel mean/std |

**Latent 统计**（`cache_meta.json` → `latent_stats`）：train 与 test 的 per-channel mean/std 几乎一致（如 ch0 mean −0.050 / −0.044，ch1 0.519 / 0.522，ch2 −0.258 / −0.250），全部 finite，无 NaN。

**Cache 约定：**

- 源数组帧数 < `encode_frames` 或为空 → 抛错，不产出半成品。
- `MemmapArrayWriter` 先写 `{stem}.tmp.npy`，`finalize()` 时 compact 到实际写入数并原子替换。
- `encode_frames` 必须满足 `T % 4 == 1`（默认 49）。
- `cache_meta.json` 里保存 `encode_frames`、`save_dtype`、`latent_shape`、`split_counts`、`latent_stats`、`vae`、`text` 配置。

## 5. 复现命令

```bash
# 依赖：pyproject.toml（torch、transformers、numpy、protobuf、pyarrow、av、modelscope 等）
# CLIP 权重（首次）：
python - <<'PY'
from modelscope import snapshot_download
snapshot_download("openai-mirror/clip-vit-base-patch32", local_dir="ckpt/clip-vit-base-patch32")
PY

PYTHONPATH=. python scripts/cache_latents.py --config configs/latent_cache.json
```

- 配置 `configs/latent_cache.json`（由 `scripts/gen_configs.py` 从 `proto/vg_config.proto` 的 `LatentCacheConfig` 生成）：`source_dir` / `output_dir` / `splits` / `encode_frames: 49` / `batch_size: 8` / `save_dtype: float16`，嵌套 `vae` 段（checkpoint、module path、z_dim=16、cuda、bfloat16）与 `text` 段（model_dir、max_length=77、cuda、bfloat16）。
- 实测耗时：train ~24 分钟 + test ~8 分钟（4,497 clips，bs=8，bf16 autocast，RTX 5080 Laptop）。

## 6. 测试（`tests/test_wan_vae.py`、`tests/test_clip_text_encoder.py`、`tests/test_latent_cache.py`）

- `WanVaeAdapter`：tiny `WanVAE_`（dim=4）与真实权重 round-trip；T=50 被拒绝；H/W 非 8 倍数被拒绝；decode clamp。
- `ClipTextEncoder`：输出 shape `[N,L,D]` + mask、空串 2 tokens、长 prompt 截断、空列表 / 非 str 抛错、参数冻结。
- `LatentCachePipeline`：最小合成数据端到端（tiny VAE + tiny CLIP）：输出 shape/dtype、与直接 VAE encode 数值一致、tail batch、短于 `encode_frames` / 缺文件报错。
- 全量测试：`python -m pytest tests/ -q` → 128 passed（含配置 proto/JSON 校验与生成、VAE/CLIP 适配、cache pipeline）。

## 7. 对后续 DiT 训练的含义

- latent 输入：`[B, 16, 13, 15, 20]` fp16 memmap（训练时转 float32）；已含 Wan per-channel mean/std 标准化，无需再归一化。
- 文本输入：`text_embeds.npy` 行号 + `text_mask.npy`；每个 clip 按 label 查 `text_index.json` 的 `class_rows[class_name]` 随机选一条（或 10% 换成 `unconditional_row = 357`）。
- DiT patch：1×2×2（H pad 15→16）→ 1,040 tokens，patch dim 64；配置需 `scripts/bench.py` 实测后定稿。
- 解码生成结果：`WanVaeAdapter.decode(latent [B,16,13,15,20])` → `[B,3,49,120,160]`，写 MP4 时转 uint8 并注意宽高需为偶数（160×120 满足）。
