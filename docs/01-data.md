# 01 — 数据说明（当前状态）

> 基于 `data/processed/ucf101_51va/meta.json`（生成时间 2026-12-05T16:34:35Z）与重新抽检 `train.npy` / `test.npy` / `captions.json` / `clips/` 得到。
> 数据规格以 `configs/data_ucf101_51va.json` 为准：**160×120，10 Hz，50 帧（5 秒），uint8，T-H-W-C**。
> 当前状态：数据预处理、frozen Wan2.1 VAE / CLIP 文本编码器、离线 latent/text cache 已实现；DiT 训练尚未开始。相关产物见 `docs/02-latent-cache.md`。

## 1. 数据来源

| 项目 | 值 |
|---|---|
| 数据集 | `MTEB/UCF101-51VA`（ModelScope） |
| 原始位置 | `data/raw/ucf101_51va/`（5.1 GB，10 个 parquet shard，共 6,837 行） |
| 原始字段 | `video`（bytes / HF Video struct）、`audio`、`label`（51 类 class label） |
| 源视频 | UCF101 子集，统一 320×240；容器时长 1.2–71.0 s |
| 类别数 | 51（`CLASS_NAMES`，定义见 `vg/data/captions.py`） |
| 许可 | 仅研究/学习用途，**不得再分发原始视频**；`data/` 已加入 `.gitignore` |

原始 shard 组成（`meta.json` 的 `dataset` / `splits`）：

| split | shard 数 | 原始行数 |
|---|---|---|
| train | 7（`train-00000…00006-of-00007.parquet`） | 4,893 |
| test | 3（`test-00000…00002-of-00003.parquet`） | 1,944 |

## 2. 预处理结果总览

| split | 扫描行数 | ≥5 s 选中 | 写入 `.npy` | 短于 5 s 丢弃 | 解码失败 | 保留率 |
|---|---|---|---|---|---|---|
| train | 4,893 | 3,275 | 3,275 | 1,618 | 0 | 66.9% |
| test | 1,944 | 1,222 | 1,222 | 722 | 0 | 62.9% |
| **合计** | **6,837** | **4,497** | **4,497** | **2,340** | **0** | **65.8%** |

- 过滤规则：`duration_s >= prefer_min_duration_s = 5.0`，**短于 5 秒直接丢弃，不 pad**（`DurationSelector`）。
- 所有选中 clip：源分辨率统一 320×240 → PIL bicubic resize 到 160×120；按 10 Hz 采样 50 帧（`TemporalSampler`）；每个源视频随机取一个 5 s 窗口（`start_s ∈ [0, duration-5]`，按 `seed=0` + split/shard/row 确定性抽取），一个源 clip 只产出一条样本。
- 所有 4,497 条选中记录均成功解码、写入；`num_skipped_short = 0`，`decode_failures = []`。

## 3. 目录与文件格式

```text
data/
├── raw/ucf101_51va/                 # 5.1 GB，原始 parquet（gitignored）
│   ├── README.md                    # HF dataset card（含 51 类 names）
│   └── data/{split}-0000X-of-0000Y.parquet
└── processed/ucf101_51va/           # 25 GB
    ├── train.npy                    # 9.4 GB  uint8 [3275, 50, 120, 160, 3]
    ├── test.npy                     # 3.5 GB  uint8 [1222, 50, 120, 160, 3]
    ├── train_labels.npy             # int64 [3275]，取值 0–50，范围与 captions 对齐
    ├── test_labels.npy              # int64 [1222]
    ├── train_ids.json               # 3275 条来源记录
    ├── test_ids.json                # 1222 条来源记录
    ├── captions.json                # 51 类 × 7 条 prompt（canonical + 6 templates）
    ├── meta.json                    # 统计、时长直方图、类别直方图、失败记录
    ├── previews/
    │   ├── train_grid.png           # 8 个 clip × 10 帧网格
    │   ├── test_grid.png
    │   └── duration_histogram.png
    └── clips/                       # 13 GB，浏览用逐 clip 导出
        ├── train/{ClassName}/{idx:06d}_{source_stem}.{npy,mp4,txt}
        │   └── index.json
        └── test/{ClassName}/...
            └── index.json
```

### 3.1 数组（`train.npy` / `test.npy`）

- dtype `uint8`，shape `[N, T, H, W, C] = [N, 50, 120, 160, 3]`，RGB，未经归一化（0–255）。
- 行序即写入顺序（与 parquet shard / row 扫描顺序一致）；`{split}_labels.npy[i]` 与 `{split}_ids.json[i]`、`clips/{split}/index.json` 的第 `i` 个 clip 一一对应（已验证 label 对齐）。
- 单条 clip 字节数 = 50 × 120 × 160 × 3 = 2,880,000 B（≈ 2.75 MiB）；train 9,432,000,128 B，test 3,519,360,128 B。

### 3.2 `{split}_ids.json`

每项字段：

| 字段 | 示例（train #0） | 说明 |
|---|---|---|
| `shard` | `train-00000-of-00007.parquet` | 源 parquet 文件名 |
| `row_index` | `2` | 在 shard 内的行号（每个 shard 从 0 开始） |
| `source_id` | `v_ApplyEyeMakeup_g08_c03.avi` | 来自 parquet video 字段的 path |
| `label` | `0` | 0–50 类索引 |
| `start_s` | `0.626` | 随机 5 s 窗口起点（秒） |

`start_s` 统计：train 均值 1.843 s、最大 17.455 s；test 均值 1.862 s、最大 26.29 s。

### 3.3 `captions.json`

- `class_names`：51 个类名（与 parquet HF schema metadata 的 `label.names` 完全一致，否则 `DatasetScanner.load_class_names` 会报错）。
- `templates`：6 个模板：`a video of {phrase}`、`footage showing {phrase}`、`a short clip of {phrase}`、`the scene shows {phrase}`、`a video clip featuring {phrase}`、`a recording of {phrase}`。
- `prompts[class_name]`：7 条字符串 = 1 条 canonical phrase（`CANONICAL_PHRASES`）+ 6 条模板展开。例：
  `PlayingCello` → `a person playing the cello`, `a video of a person playing the cello`, …

### 3.4 `clips/` 逐 clip 导出

- 每个 split 共写入 `train 3275 + test 1222 = 4497` 组，每组 3 个文件：
  - `.npy`：`uint8 [50, 120, 160, 3]`，单条 clip 数组；
  - `.mp4`：`libx264` / `yuv420p`、10 fps、CRF 18，浏览用（有损，与 `.npy` 不完全一致）；
  - `.txt`：7 行 prompt（每行一条）。
- 文件名 `{全局 clip 序号:06d}_{source 文件名 stem}.{ext}`，按类分目录。
- `index.json`：`{"split", "count", "clips": [...]}`，其中每个 clip 合并了 `ids.json` 字段 + `index`、`class_name`、`text`（canonical）、`prompts`（7 条）、`npy` / `mp4` / `txt` 相对路径。
  - 注意：`index.json` 中 `index` 是 split 内全局序号（不是类内序号），类目录名只是按 label 归类。

## 4. 时长分布（全部扫描行，过滤前）

| split | 行数 | min | mean | median | max |
|---|---|---|---|---|---|
| train | 4,893 | 1.60 s | 7.06 s | 6.12 s | 71.04 s |
| test | 1,944 | 1.20 s | 6.84 s | 5.80 s | 31.72 s |

- `<5 s`：train 1,618 / test 722，合计 2,340 条被丢弃。
- 完整 1 s 分桶直方图见 `meta.json` → `splits.{split}.duration_s.histogram_{edges,counts}` 与 `previews/duration_histogram.png`。
- 长尾：train 有 1 条 ≥ 71 s、test 有 1 条 ≥ 31 s；由于每个源视频只抽一个随机 5 s 窗口，长视频也仅贡献一条样本。

## 5. 类别分布

`meta.json` → `splits.{split}.label_histogram`（按 `class_names` 顺序，已写入条数）：

| class | train | test | total |
|---|---:|---:|---:|
| ApplyEyeMakeup | 79 | 34 | 113 |
| ApplyLipstick | 65 | 26 | 91 |
| Archery | 64 | 26 | 90 |
| BabyCrawling | 63 | 29 | 92 |
| BalanceBeam | 27 | 8 | 35 |
| BandMarching | 97 | 26 | 123 |
| BasketballDunk | 5 | **0** | 5 |
| BlowDryHair | 73 | 26 | 99 |
| BlowingCandles | 26 | 10 | 36 |
| BodyWeightSquats | 36 | 11 | 47 |
| Bowling | 66 | 28 | 94 |
| BoxingPunchingBag | 92 | 48 | 140 |
| BoxingSpeedBag | 84 | 32 | 116 |
| BrushingTeeth | 89 | 30 | 119 |
| **CliffDiving** | **0** | **0** | **0** |
| CricketBowling | 12 | 11 | 23 |
| CricketShot | 22 | 7 | 29 |
| CuttingInKitchen | 51 | 24 | 75 |
| FieldHockeyPenalty | 33 | 16 | 49 |
| FloorGymnastics | 73 | 29 | 102 |
| FrisbeeCatch | 16 | 2 | 18 |
| FrontCrawl | 65 | 29 | 94 |
| Haircut | 81 | 9 | 90 |
| HammerThrow | 94 | 33 | 127 |
| Hammering | 55 | 9 | 64 |
| HandstandPushups | 33 | 10 | 43 |
| HandstandWalking | 54 | 16 | 70 |
| HeadMassage | 69 | 37 | 106 |
| IceDancing | 110 | 46 | 156 |
| Knitting | 86 | 33 | 119 |
| LongJump | 66 | 16 | 82 |
| MoppingFloor | 64 | 30 | 94 |
| ParallelBars | 58 | 27 | 85 |
| PlayingCello | 118 | 43 | 161 |
| PlayingDaf | 110 | 40 | 150 |
| PlayingDhol | 114 | 49 | 163 |
| PlayingFlute | 99 | 45 | 144 |
| PlayingSitar | 109 | 41 | 150 |
| Rafting | 71 | 20 | 91 |
| ShavingBeard | 113 | 38 | 151 |
| Shotput | 10 | 6 | 16 |
| SkyDiving | 74 | 25 | 99 |
| SoccerPenalty | 14 | 7 | 21 |
| StillRings | 69 | 22 | 91 |
| SumoWrestling | 63 | 26 | 89 |
| Surfing | 83 | 30 | 113 |
| TableTennisShot | 72 | 28 | 100 |
| Typing | 78 | 35 | 113 |
| UnevenBars | 57 | 18 | 75 |
| WallPushups | 33 | 5 | 38 |
| WritingOnBoard | 80 | 26 | 106 |
| **合计** | **3,275** | **1,222** | **4,497** |

### 5.1 需要注意的分布问题

- **完全缺失的类**：`CliffDiving` 在原始集合中没有任何 ≥5 s 的 clip → train/test 均为 0（captions 里有该类，但训练时永远不会出现，采样该类 prompt 属于 out-of-distribution）。
- **test 缺失**：`BasketballDunk` 无 test 样本（仅 train 5 条）。
- **实际覆盖**：train 50/51 类，test 49/51 类，合并 50/51 类。
- **类别不均衡**：train 每类 0–118（中位数 66，非零最少 `BasketballDunk` 5 条）；test 每类 0–49（中位数 26，非零最少 `FrisbeeCatch` 2 条）。样本量 <15 的类：`BasketballDunk`(5/0)、`Shotput`(10/6)、`CricketBowling`(12/11)、`SoccerPenalty`(14/7)、`FrisbeeCatch`(16/2)。
- **命名差异（无影响）**：源 `source_id` 中为 `HandStandPushups`（大写 S），类名为 `HandstandPushups`；33 train / 10 test 条，仅文件名大小写不同，不涉及 label 错配。
- 如后续需要覆盖全部 51 类，可考虑放宽时长阈值或用 last-frame pad，或者更换/扩充数据源（见 `docs/plan.md` §6 风险表）。

## 6. 复现命令

```bash
# 依赖：pyproject.toml（pyarrow / av / Pillow / matplotlib / modelscope / protobuf / numpy）
pip install -e .            # 或运行脚本时加 PYTHONPATH=.

python scripts/download_dataset.py --config configs/data_ucf101_51va.json
python scripts/preprocess.py       --config configs/data_ucf101_51va.json
python scripts/export_clips.py     --config configs/data_ucf101_51va.json   # 仅重新导出 clips/
```

- `preprocess.py` 一次产出 `{split}.npy`、`{split}_labels.npy`、`{split}_ids.json`、`captions.json`、`meta.json`、`previews/`、`clips/`；
- `export_clips.py` 只从已有数组重建 `clips/{split}/` 与 `index.json`（并将 `clip_files` 写回 `meta.json`）；
- 预处理参数全部在 `configs/data_ucf101_51va.json` 的 `preprocess` 段，种子固定 `seed: 0`。

## 7. 对后续阶段的关键含义

- 训练输入：`[B, 50, 120, 160, 3]` uint8 → 需按训练约定转 float / 归一化到 `[-1, 1]`；T-H-W-C 布局，而 VAE/DiT 的 tensor 契约是 `[B, C, T, H, W]`，dataset 层需 transpose 并归一化。（现已离线完成：`docs/02-latent-cache.md`）
- **Wan2.1 VAE 已是 frozen 组件**（2026-12-21）：数据 50 帧编码前裁成 49 帧（`T = 4k + 1` 硬约束，adapter 会校验）；输出 latent 为 `[B, 16, 13, 15, 20]` fp16，存于 `data/latents/ucf101_51va/latents_{train,test}.npy`。2×2 patch **不整除 H=15**，DiT patch/token 方案与最终配置仍需重算并用 `scripts/bench.py` 验证（`AGENTS.md` §3 顶部说明）。
- 文本条件：51 类 × 7 条 prompt 已固定在 `captions.json`，并已离线编码为 `text_embeds.npy [358, 77, 512]` fp16 + `text_mask.npy` + `text_index.json`（最后一行 357 为空 prompt，供 CFG）；训练时可按类名索引；需处理 `CliffDiving` 无训练样本、`BasketballDunk` 无 test 样本。
- 时长过滤丢弃了约 34% 的原始 clip；`meta.json` 保留了全部丢弃行的时长直方图与 0 条失败记录，可作为数据审计依据。
