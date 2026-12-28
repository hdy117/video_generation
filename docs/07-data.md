# 07 — 训练与测试数据说明

> 日期：2026-12-27
> 描述 UCF101-51VA 数据从 raw parquet → processed → latent/text cache 的全流程。
> 当前规则：**train 与 test 都按可变长度 T=4k+1（37 ≤ T ≤ 121，最长 121 帧 / 31 个 latent 帧）预处理与编码**。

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
- **模型配置要求**：输入 latent 区域最大 31 帧，所以新训练/eval 模型配置需设
  `latent_frames = 31`（已有 `configs/model_dit_d768_h12_kv6_l31.json` 与
  `..._t50_l31.json`，patch 1×2×2 时 token 网格 `31×8×10=2480`，patch_dim=64）。
  旧的 `latent_frames=13` 配置仅供旧 49 帧数据/旧 checkpoint 使用，不再匹配当前 data cache。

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
