# 07 — 训练与测试数据说明

> 日期：2026-12-27（2026-12-29 更新：新增固定 49 帧裁剪 cache 与训练/eval 规则）
> 描述 UCF101-51VA 数据从 raw parquet → processed → latent/text cache 的全流程。
> 预处理/可变长度 cache 规则：**train 与 test 都按可变长度 T=4k+1（37 ≤ T ≤ 121，最长 121 帧 / 31 个 latent 帧）预处理与编码**（§1–§5）。
> **训练与 eval 统一使用 49 帧视频配置**（§7）：从可变长度 clip 裁剪 49 帧窗口（stride 28 帧，重叠 21 帧 ≤ 窗口一半）生成固定长度 latent cache；模型 `latent_frames=13`。

## 1. 总览

| split | raw parquet 行数 | 纳入 clip 数 | 帧数规则 | latent | 有效 latent 帧 |
|---|---|---|---|---|---|
| **train** | 4,893 | **4,194** | 可变 T=4k+1，T ∈ {37,41,…,121}（10 fps） | `latents_train.npy` `[4194, 16, 31, 15, 20]` fp16（尾部 0 padding） | 每条 `L=(T-1)/4+1` ∈ {10..31}，存 `latent_lengths_train.npy` |
| **test** | 1,944 | **1,635** | 可变 T=4k+1，T ∈ {37,41,…,121}（10 fps） | `latents_test.npy` `[1635, 16, 31, 15, 20]` fp16（尾部 0 padding） | 每条 `L` ∈ {10..31}，存 `latent_lengths_test.npy` |
| 合计 | 6,837 | **5,829** | — | — | — |

- 数据源：`MTEB/UCF101-51VA`（HuggingFace parquet），51 个动作类别，源视频 320×240、25 fps；
  时长范围：train 1.6–71.0 s，test 1.2–31.7 s。
- 原始目录：`data/raw/ucf101_51va/data/{train-*.parquet ×7, test-*.parquet ×3}`。
- 文本 prompts：51 类 × 7 条改写 + 1 条空串（CFG unconditional）= **358 行**
  （`text_embeds.npy [358, 77, 512]` fp16，`text_mask.npy [358, 77]` uint8，
  `text_index.json` 中 `unconditional_row = 357`）。

## 2. 预处理规则（train & test）

Wan2.1 VAE 要求时间帧数 **T % 4 == 1**（`T=4k+1`）；为覆盖更多/更长的 clip，规则更新为：

- 源视频解码 → 10 fps 时间网格采样 (`TemporalSampler`) → bicubic resize 160×120 → uint8 RGB。
- 对每个 clip：设 M = 从 t=0 起可用的 10 Hz 采样点数（连续有效点数）；
  - **最短 37 帧**：M < 37 的 clip 不纳入（train 排除 699 条，test 排除 309 条）；
  - **最长 121 帧**：取 `T = max{4k+1 | 37 ≤ T ≤ min(121, M)}`：
    - M ≥ 121：随机起点取 **121 帧**窗口（12.1 s）；
    - 37 ≤ M < 121：取整段可用内容的最大合法 4k+1（37/41/…/117），**不补帧**；
  - 超出 T 的部分以 **0 padding** 存成定长数组 `[N, 121, 120, 160, 3]`，实际长度由
    `{split}_lengths.npy` 记录。
- **train 与 test 使用同一规则**（此前 test 是 `duration≥5s`、固定 49 帧；旧 test 缺
  class 6/14，新 test 覆盖全部 51 类）。

### 2.1 帧数分布（T=4k+1，37..121）

| T | latent L | train 条数 | test 条数 |
|---:|---:|---:|---:|
| 37 | 10 | 255 | 112 |
| 41 | 11 | 320 | 127 |
| 45 | 12 | 267 | 120 |
| 49 | 13 | 307 | 148 |
| 53 | 14 | 281 | 105 |
| 57 | 15 | 262 | 109 |
| 61 | 16 | 192 | 92 |
| 65 | 17 | 181 | 64 |
| 69 | 18 | 196 | 56 |
| 73 | 19 | 147 | 54 |
| 77 | 20 | 157 | 50 |
| 81 | 21 | 164 | 36 |
| 85 | 22 | 99 | 45 |
| 89 | 23 | 116 | 54 |
| 93 | 24 | 121 | 52 |
| 97 | 25 | 210 | 99 |
| 101 | 26 | 198 | 58 |
| 105 | 27 | 133 | 42 |
| 109 | 28 | 74 | 29 |
| 113 | 29 | 52 | 21 |
| 117 | 30 | 62 | 12 |
| 121 | 31 | 400 | 150 |
| **合计** | — | **4,194** | **1,635** |

- train 总帧数 306,466（平均 T≈73.1）；test 总帧数 116,551（平均 T≈71.3）。
- 类别覆盖：
  - train：51 类全覆盖，每类 22–120 条（中位数 87；class 14 有 48 条、class 6 有 22 条）；
  - test：51 类全覆盖（旧版缺 class 6/14），每类 1–49 条（中位数 33），仍偏不均衡。
- 与旧版对照：旧 train 仅 3,275 条（duration≥5s、固定 49 帧），旧 test 1,222 条（49 帧）。

## 3. 预处理产物（processed）

目录：`data/processed/ucf101_51va/`

| 文件 | 形状 / 说明 |
|---|---|
| `train.npy` | `[4194, 121, 120, 160, 3]` uint8（约 28 GiB），尾部 0 padding |
| `train_lengths.npy` | `[4194]` int32，实际 T ∈ {37..121}（step 4） |
| `train_labels.npy` | `[4194]` int64，类别 0..50 |
| `train_ids.json` | 每条 `{shard,row_index,source_id,label,start_s,frames}` |
| `train_var_meta.json` | 预处理报告：num_scanned=4893 / num_written=4194 / num_too_short=699 / length_histogram / failures=[] |
| `test.npy` | `[1635, 121, 120, 160, 3]` uint8（约 11 GiB），尾部 0 padding |
| `test_lengths.npy` | `[1635]` int32，实际 T ∈ {37..121} |
| `test_labels.npy` | `[1635]` int64 |
| `test_ids.json` | 同 train 格式 |
| `test_var_meta.json` | num_scanned=1944 / num_written=1635 / num_too_short=309 / length_histogram / failures=[] |
| `meta.json` | 旧版固定 50 帧预处理报告（保留作历史对照，不再对应当前数组） |
| `captions.json` | 51 类 × 7 prompts |
| `clips/train/{class}/` | 4,194 条逐 clip `.npy`（实际 T 帧）+ `.mp4` + `.txt` + `index.json` |
| `clips/test/{class}/` | 1,635 条逐 clip `.npy/.mp4/.txt` + `index.json` |

复现命令：

```bash
# 默认 --split both（train + test），min_frames=37，max_frames=121
PYTHONPATH=. python scripts/preprocess_train_all.py --split both
```

实现：`vg/data/variable_train.py::VariableTrainPreprocessor`（默认 `min_frames=37, max_frames=121`）；
`ClipFileExporter` 支持 `lengths_path` 按实际 T 导出逐 clip 文件。

## 4. Latent / Text Cache

目录：`data/latents/ucf101_51va/`

| 文件 | 形状 / dtype | 说明 |
|---|---|---|
| `latents_train.npy` | `[4194, 16, 31, 15, 20]` fp16（约 1.25 GB） | 前 L_i 帧有效，尾部为 0 padding |
| `latent_lengths_train.npy` | `[4194]` int32 | 有效 latent 帧数 L_i ∈ {10..31} |
| `train_labels.npy` | `[4194]` int64 | 与 latent 行号对齐 |
| `latents_test.npy` | `[1635, 16, 31, 15, 20]` fp16（约 0.49 GB） | 前 L_i 帧有效，尾部为 0 padding |
| `latent_lengths_test.npy` | `[1635]` int32 | 有效 latent 帧数 L_i ∈ {10..31} |
| `test_labels.npy` | `[1635]` int64 | 与 latent 行号对齐 |
| `text_embeds.npy` | `[358, 77, 512]` fp16 | CLIP ViT-B/32 文本 embedding |
| `text_mask.npy` | `[358, 77]` uint8 | 1=有效 token |
| `text_index.json` | — | `class_rows`（每类 7 行）、`prompts`、`unconditional_row=357` |
| `cache_meta.json` | — | created_at / split_counts / latent_shape / latent_stats / `latent_lengths_histograms` |

- VAE：frozen Wan2.1 VAE（时间 4×、空间 8× 压缩，16 通道，bf16 autocast），输出 latent 已按
  VAE mean/std 归一化；输入要求 `T % 4 == 1`；decode 31 latent 帧 → 121 视频帧。
- 可变长度编码：按 T 分组编码（每组只用该组有效 T 帧，避免 padding 帧影响 VAE 因果卷积），
  得到 `[B,16,L,15,20]` 写入输出前 L 帧，其余帧为 0；`latent_lengths_{split}.npy` 记录 L。
- `cache_meta.json`：`split_counts = {"train": 4194, "test": 1635}`，
  `latent_shape = [16, 31, 15, 20]`，`latent_lengths_histograms` 给出 train/test 的 L 分布
  （与表 2.1 的 T↔L 对应：T=37↔L=10，…，T=121↔L=31）；
  latent per-channel 统计（仅有效帧）：train mean≈0.0702 / std≈0.7873，
  test mean≈0.0697 / std≈0.7962（逐通道值见 `latent_stats`）。
- 重建命令：

```bash
# configs/latent_cache.json（batch_size=8）；本次重跑后 cache_meta.json 的
# latent_lengths_histograms 含 train + test
PYTHONPATH=. python scripts/cache_latents.py --config configs/latent_cache.json
```

## 5. 训练 / 评估如何使用可变长度（含 test）

- `LatentDataset`（`vg/data/dataset.py`）：读取 `latents_{split}.npy` 与
  `latent_lengths_{split}.npy`，每条返回 `latent [C,31,15,20]`（padded）、
  `valid_frames`（int64 标量）、`text_embed`、`text_mask`、`label`、`text_row`；
  无 length 文件时 `valid_frames` 默认为 latent T。
- 训练 `DiTTrainer._train_step`：batch 内存在 `valid_frames < 31` 时构造
  `latent_mask [B,31] bool` 传给 `DiTCustom.forward(..., latent_mask=...)`；
  MSE loss 只在有效 latent 帧上求平均；全满长 batch 走原路径（不传 mask）。
- `DiTCustom`：`latent_mask` 展开为 token mask `[B,1,1,n_tokens]` 传给
  `DiTBlockCustom.self_mask`（self-attention 屏蔽 padding token）；RoPE 网格为完整 31 帧。
  **可变长度训练仅支持 `--arch dit_custom`**。
- 评估（test 也是可变长度）：
  - `compute_flow_loss_full`（`flow_loss_full` / `run_full_eval` / `TestLossTracker`）按
    `valid_frames` 构造 `latent_mask`，只统计有效帧的 flow MSE；
  - `TestLossTracker` 预置的 GPU 子集也带 `latent_mask`；
  - `sample_class` 使用 `model.config` 的 latent shape（`16×31×15×20`）从噪声生成，
    VAE decode 得到 121 帧视频（12.1 s @10 fps），26 步 Euler/CFG 评估不变。
- **模型配置要求**：可变长度 cache（§4）下输入 latent 区域最大 31 帧，所以使用可变长度
  cache 训练/eval 的模型配置需设 `latent_frames = 31`（已有
  `configs/model_dit_d768_h12_kv6_l31.json` 与 `..._t50_l31.json`，patch 1×2×2 时
  token 网格 `31×8×10=2480`，patch_dim=64）。
  **2026-12-29 起训练 / test / eval / 采样统一改用固定 49 帧配置（§7）**：模型配置
  `latent_frames = 13`（如 `configs/model_dit_d768_h12_kv6_t50_patch1x1.json`，patch 1×1×1
  → tokens 3900），数据用 §7 的 49 帧 crop cache；可变长度 cache 与 `latent_frames=31`
  配置保留给旧实验（exp_007–exp_010）复现。

## 6. 注意事项 / 已知限制

1. 旧实验 `exp_001`–`exp_006` 的输出与 checkpoint 保留，但其训练/测试数据路径下的 cache 已更新为
   可变长度（train 4,194 / test 1,635，最长 121 帧）；重跑旧配置需要旧 49 帧数据。
2. 新 test 共 1,635 条：从 raw test 1,944 条中排除 M<37（309 条），保留全部 51 类（每类 1–49 条）；
   与旧 test（1,222 条、缺 class 6/14）不可直接比较旧的 FVD/CLIP/flow loss 数值。
3. 短 clip 通过 `latent_mask` 只训练/评估有效帧；生成采样固定输出 121 帧（31 latent 帧），
   与短 clip 实际时长不同属预期。
4. `meta.json` 仍为旧版固定 50 帧预处理报告；当前 train/test 统计见
   `train_var_meta.json` / `test_var_meta.json` 与 `cache_meta.json`。
5. 评估计算量明显增加：tokens 1040→2480（patch 2×2）、VAE decode 49→121 帧，
   全类评估与 test flow loss 耗时约 2.4×；训练显存/时间也相应增加。

## 7. 固定 49 帧训练 / eval 配置（2026-12-29 起）

**规则：训练、test、eval、采样统一使用 49 帧视频（latent 13 帧）。** 由可变长度 clip
裁剪得到 49 帧窗口，避免 exp_010 中「训练 clip 的有效 latent 帧中位数 14.5、生成固定 31 帧」
导致的长帧监督稀疏问题。

### 7.1 裁剪规则

- 窗口 `window_frames = 49`（满足 Wan VAE `T % 4 == 1`，latent 13 帧）；起点
  `0, stride, 2*stride, ...`，`stride_frames = 28`（视频帧）→ **相邻 crop 重叠
  `49 - 28 = 21` 帧（42.9%），满足「同一视频裁剪最多重叠一半」（≤ 49/2 = 24.5 帧）**。
  约束在代码中强制校验（`vg/data/crop_cache.py::crop_starts`）：`overlap * 2 > window_frames`
  直接抛 `ValueError`（如 stride 24 → 重叠 25 帧会被拒绝）。
- 只保留 `T >= 49` 的 clip（T < 49 无 crop）；每个 crop `[start : start+49]` **独立**经
  frozen Wan2.1 VAE encode 成 latent `[16, 13, 15, 20]` fp16。注意 Wan VAE 是 causal 的，
  对长 clip 的缓存 latent 做时间切片 ≠ 重新 encode 该 49 帧窗口（k>0 时 PSNR 约低 2–3 dB），
  所以按窗口重新 encode，而不是切片。
- 实现：`vg/data/crop_cache.py::CropLatentCachePipeline`；脚本 `scripts/cache_latent_crops.py`。
- 输出目录（可直接作为 `data_dir` 给 `LatentDataset` / 训练 / eval）：

| 文件 | 形状 / dtype | 说明 |
|---|---|---|
| `latents_{split}.npy` | `[N_crops, 16, 13, 15, 20]` fp16 | 每个 crop 一个 49 帧 latent |
| `latent_lengths_{split}.npy` | `[N_crops]` int32 | 全部 = 13（定长） |
| `{split}_labels.npy` | `[N_crops]` int64 | 源 clip 的类别 |
| `{split}_crop_clip_index.npy` | `[N_crops]` int64 | crop 来自 `{split}.npy` 的哪一行 clip |
| `{split}_crop_start_frame.npy` | `[N_crops]` int64 | crop 在源 clip 内的起始视频帧（0/28/56/...） |
| `text_embeds.npy` / `text_mask.npy` / `text_index.json` | 同 §4 | 从 base cache（`data/latents/ucf101_51va/`）复制 |
| `cache_meta.json` | — | `kind="crop_latent_cache"`、window/stride/overlap、split_counts、crops_per_clip_histogram 等 |

### 7.2 数据需求（49 帧配置）

**每个 49 帧 crop 作为一个训练 / 测试样本（clip）**，两类数据：

1. **正式训练与测试：全部 51 类**的 49 帧 crop（`data/latents/ucf101_51va_49f_s28/`，
   不加 `--classes`）：

| split | 源 clip 数 | T≥49 的 clip 数 | crops 数 | 每 clip crop 数分布（0/1/2/3） |
|---|---|---|---|---|
| train | 4,194 | 3,352 | **5,859** | 842 / 1,566 / 1,065 / 721 |
| test | 1,635 | 1,276 | **2,178** | 359 / 628 / 394 / 254 |

```bash
PYTHONPATH=. python scripts/cache_latent_crops.py \
  --output-dir data/latents/ucf101_51va_49f_s28 \
  --window-frames 49 --stride-frames 28 --splits train,test --batch-size 8
```

2. **Smoke 实验：5 类 × 10 clips = 50 clips**，每个 clip 都是 49 帧（`exp_012`）：
   从 5 类 49 帧 crop cache（`data/latents/ucf101_51va_49f_s28_5cls/`，见下）中每类取
   前 10 条 T≥49 的**不同源 clip** 的 `start=0` crop（50 个不同源 clip，每类 10 条），
   用 `INDICES` 显式指定 50 个 crop 行号；eval 仍是这 5 类（test 186 crops）。

5 类 49 帧 crop cache（`data/latents/ucf101_51va_49f_s28_5cls/`，供 smoke 子集 / 5 类实验用）：
类别 0,1,2,3,4；window 49 帧 / stride 28 帧 / overlap 21 帧（42.9%）。

| split | 源 clip 数 | T≥49 的 clip 数 | crops 数 | 每类 crops（0/1/2/3/4） | 每 clip crop 数分布（0/1/2/3） |
|---|---|---|---|---|---|
| train | 428 | 307 | **448** | 114 / 90 / 113 / 95 / 36 | 121 / 189 / 95 / 23 |
| test | 169 | 126 | **186** | 52 / 42 / 34 / 47 / 11 | 43 / 81 / 30 / 15 |

```bash
PYTHONPATH=. python scripts/cache_latent_crops.py \
  --output-dir data/latents/ucf101_51va_49f_s28_5cls --classes 0,1,2,3,4 \
  --window-frames 49 --stride-frames 28 --splits train,test --batch-size 8
```

- exp_012 smoke 的 50 个 crop 行号（`INDICES`，每类 10 个不同源 clip、start=0）：
  `[0,1,3,6,7,9,11,13,15,16, 114,115,117,120,123,125,127,129,130,132,
  204,207,210,213,216,217,219,221,222,223, 317,319,320,322,323,325,326,327,328,329,
  412,413,414,415,416,418,419,420,421,422]`。

### 7.3 训练 / test / eval 如何使用 49 帧配置

- **模型配置**：`configs/model_dit_d768_h12_kv6_t50_patch1x1.json`（`latent_frames=13`，
  patch 1×1×1，tokens = 13×15×20 = **3,900**，130.05M 参数；对应 `t_total=50`）。
- **训练**：`LatentDataset` 直接读 49 帧 crop cache（所有样本 `valid_frames=13`，无 padding，
  不走 `latent_mask` 路径）；`train_dit.py --config ...` 或实验脚本。
- **test flow loss / test_loss 曲线**：同一 49 帧 crop cache 的 `test` split（全量 51 类 2,178 crops；
  5 类 186 crops）；`TestLossTracker` 的 16 条子集也从其中均匀抽取。
- **eval 采样**：`DiTEvaluator.sample_class` 用模型配置的 latent shape `16×13×15×20` 从噪声采样
  → VAE decode 得到 **49 帧视频**（4.9 s @10 fps）；eval 类别 = 训练用到的类别（全量实验 51 类；
  smoke 5 类），canonical prompt，seed = `config.seed + class_index`，Euler 25 步、CFG 4.0
  （可用 `--guidance-scale` 改）。
- **性能参考**（RTX 5080 Laptop，bs16，bf16）：3,900 tokens 单步训练 ~3.2 s（含每步
  test loss 前向 ~0.7 s），peak VRAM ~5.6 GB；exp_010 的 9,300 tokens 为 ~18 s/step。
- **49 帧实验**：
  - `exp_011_*`：5 类 49 帧 crop cache 全部 448 crops（非 50 clip 子集），bs16、400 步、warmup 40、
    lr 3e-4 cosine、eta_min=1e-4。
  - `exp_012_dit_custom_smoke_5cls50clip_49frame_*`：**5 类 50 clip smoke**（每类 10 条不同源 clip，
    每个 clip 是 49 帧 crop，`INDICES` 见 §7.2），其余同 exp_011。
