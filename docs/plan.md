# 实现计划 — 小型 Text-to-Video（v1）

> 配套设计文档：`docs/design.md`。编码原则以根目录 `AGENTS.md` 为准：**Python、OOP、结构简洁、接口与实现分离**。

## 0. 范围

- 数据：`MTEB/UCF101-51VA`，51 类，6,837 clips
- 规格：160×120，10 Hz，5 秒（50 帧）；短于 5 秒丢弃，不 pad
- 架构：tiny 3D VAE + latent DiT + rectified flow + frozen CLIP cross-attention
- 条件：text-conditional（51 类 canonical descriptions + templates）
- 硬件：单卡 RTX 5080 Laptop，16 GB VRAM

## 1. 里程碑与验收

| 里程碑 | 交付物 | Gate | GPU 时间 |
|---|---|---|---|
| M0 脚手架 | 项目结构、interfaces、factory、依赖、`bench.py` | VAE/DiT 各跑一步，记录 peak VRAM 与 step time | < 1h |
| M1 数据 | `train.npy`、`test.npy`、captions、统计 | 实际 train 3,275 / test 1,222（全部 ≥5s，无 padding）；50 帧/160×120；caption 覆盖 51 类 | 1–3h |
| M2 VAE | VAE checkpoint、recon grid | test PSNR ≥ 24 dB；肉眼能认出动作 | 4–12h |
| M3 Latent | `latents_train.npy`、`latents_test.npy` | 均值/方差正常；无 NaN | < 0.5h |
| M4 DiT overfit | overfit 曲线、8 个重建样本 | 能重建这 8 个 clip 的大致运动 | < 1h |
| M5 DiT 全量 | 最终 checkpoint、每类样例 MP4 | 每类 prompt 至少一个动作可辨认的样本 | 6–15h |
| M6 评估/文档 | 评估报告、`docs/01–05`、README | 所有命令可复现 | 1–2h |

## 2. 任务清单

### Phase 0 — 脚手架（M0）

- [ ] 创建 `.gitignore`（`data/`、`outputs/`、`*.ckpt`、`*.npy`）
- [ ] `README.md` 骨架：安装、数据、训练、采样命令
- [ ] `requirements.txt` 或 `pyproject.toml`：`pyarrow`、`av`、`tensorboard`、`PyYAML`、`datasets`（可选）
- [ ] `configs/` 三个 YAML：data / vae / dit
- [ ] `src/vidgen/interfaces/`：只放 Protocol / ABC
  - [ ] `data.py`：`ClipDataset`、`LatentDataset`
  - [ ] `logger.py`：`MetricsLogger`
  - [ ] `checkpoint.py`：`CheckpointStore`
  - [ ] `sampler.py`：`Sampler`
  - [ ] `text_encoder.py`：`TextEncoder`
- [ ] `src/vidgen/config.py`：所有 config 用 dataclass
- [ ] `src/vidgen/factory.py`：`build_*` 函数，根据 config 的 `type` 返回实现
- [ ] `src/vidgen/` 其余包骨架：`models/`、`data/`、`training/`、`sampling/`、`utils/`
- [ ] `utils/seed.py`、`utils/logging.py`、`utils/checkpoint.py`
- [ ] `scripts/bench.py`：对 VAE/DiT 测 batch size → peak VRAM、step time
- [ ] `tests/test_shapes.py` 骨架；`tests/fakes.py`（fake logger / fake checkpoint）
- [ ] Gate：跑通一次 VAE forward/backward 和 DiT forward/backward，输出 benchmark 表

### Phase 1 — 数据（M1）

- [ ] `scripts/download_dataset.py`：`modelscope.snapshot_download` 或逐 shard 下载，支持断点续传
- [ ] 用 `pyarrow` 检查 parquet schema：`video` 字段是 `struct<bytes,path>` 还是 binary
- [ ] `src/vidgen/data/preprocess.py`：解码 → 10 Hz 重采样 → 160×120 resize → 50 帧窗口；短于 5s 丢弃，不 pad
- [ ] `src/vidgen/data/captions.py`：51 类 canonical English descriptions + 5–8 templates
- [ ] `scripts/preprocess.py`：写 `train.npy`、`test.npy`、`labels.npy`、`meta.json`
- [ ] 数据统计：时长分布、≥5s 数量、类别直方图、解码失败数
- [ ] 可视化：随机 8 个 clip 的 50 帧网格
- [ ] Gate：train clips 3,275（全部 ≥5s，无 padding）；shape `[N,50,120,160,3]`；caption 覆盖所有 label

### Phase 2 — VAE（M2）

- [ ] `src/vidgen/interfaces/model.py`（如需要）：`Autoencoder` 协议
- [ ] `src/vidgen/models/vae3d.py`：causal 3D encoder/decoder
- [ ] tests：`T=50`/`T=100` 的 shape；encode/decode round-trip
- [ ] overfit 8 clips：1k steps，recon loss 明显下降
- [ ] `src/vidgen/training/trainer.py`：`BaseTrainer`（template method）
- [ ] `src/vidgen/training/vae_trainer.py`：32 帧窗口、batch 4–8、bf16、grad checkpointing、resume
- [ ] `scripts/train_vae.py`：只做 parse → build → run
- [ ] recon 评估：PSNR/SSIM + 原视频/重建视频并排网格
- [ ] Gate：test PSNR ≥ 24 dB；动作可辨认

### Phase 3 — Latent cache（M3）

- [ ] `scripts/cache_latents.py`：全量 encode，保存 fp16 `[N,8,25,16,16]`
- [ ] 统计 latent per-channel mean/std；写入 config
- [ ] Gate：无 NaN；标准化后均值≈0、方差≈1

### Phase 4 — DiT overfit（M4）

- [ ] `src/vidgen/models/flow.py`：插值、velocity target、Euler sampler
- [ ] `src/vidgen/models/clip_text_encoder.py`：frozen CLIP 封装 + template embedding cache
- [ ] `src/vidgen/models/dit.py`：patchify、AdaLN、self-attn、cross-attn、unpatchify
- [ ] tests：patchify/unpatchify round-trip；`t=0/1` 边界；Euler shape
- [ ] `src/vidgen/training/dit_trainer.py`：flow loss、EMA、checkpoint/resume
- [ ] `scripts/train_dit.py`：先在 8 个 clip 上 overfit 2k steps
- [ ] Gate：loss 明显下降；采样能重建这 8 个 clip 的大致运动

### Phase 5 — DiT 全量（M5）

- [ ] 全量训练 60k–120k steps：batch 16、lr 3e-4、cosine、EMA 0.9999
- [ ] 每 5k steps 用固定 prompt 采样 4 个视频
- [ ] checkpoint/resume；metrics.csv
- [ ] `src/vidgen/sampling/euler.py` + `cfg.py`；`scripts/sample.py`
- [ ] Gate：每类 canonical prompt 至少一个动作可辨认的样本

### Phase 6 — 评估与文档（M6）

- [ ] `scripts/evaluate.py`：PSNR/SSIM、CLIPScore；FVD 可选
- [ ] `docs/01-data.md`：数据格式、统计、预处理
- [ ] `docs/02-vae.md`：结构、loss、公式、recon 示例
- [ ] `docs/03-diffusion.md`：flow matching、DiT、CFG、采样
- [ ] `docs/04-training.md`：超参、显存、排错
- [ ] `docs/05-results.md`：训练曲线、样例、评估
- [ ] README 完整命令链
- [ ] Gate：干净环境按 README 可复现

## 3. 编码架构约束（与 `AGENTS.md` 第 2 节一致）

- [ ] 所有核心组件是 class；组合优于继承。
- [ ] `interfaces/` 只放 `Protocol` / `ABC`，不写实现。
- [ ] 实现 import interfaces；interfaces 不 import 实现。
- [ ] 依赖通过构造函数注入；trainer 不自己创建 model。
- [ ] 构造统一走 `factory.py`；CLI 只做 `parse → build → run`。
- [ ] 每个 tensor 的 shape 写在 docstring；改 shape 同步改 tests。
- [ ] 一个文件一个主要 class；文件 < 250 行。
- [ ] 配置用 dataclass + YAML，不用裸 dict 传参。
- [ ] 不为了抽象而抽象：只有一个实现且无测试替身需求，不造 interface。

## 4. 时间线（粗略）

| Day | 内容 |
|---|---|
| 1 | M0 + M1：脚手架、interfaces/factory、依赖、下载、预处理、benchmark |
| 2–3 | M2：VAE 训练、recon 评估、latent cache |
| 4–6 | M3–M5：DiT overfit、全量训练、采样 |
| 7 | M6：评估、文档、样例 |

> GPU 时间约 1.5–3 天；受 130 W 功耗墙和实际下载速度影响，日历时间约 4–7 天。

## 5. 验收清单

- [ ] VAE test PSNR ≥ 24 dB
- [ ] 8-clip overfit 成功
- [ ] 每类 prompt 至少一个动作可辨认的 5s 视频
- [ ] 所有命令按 README 顺序可跑通
- [ ] 文档含公式、shape 表、训练曲线、样例
- [ ] `data/`、`outputs/` 未被提交
- [ ] 代码通过 `AGENTS.md` 第 2 节的 OOP / 接口分离检查

## 6. 风险与应对

| 风险 | 应对 |
|---|---|
| ≥5s clips 不足 | last-frame pad 并标记；或升级完整 UCF101（39.5 GB） |
| VAE OOM | batch↓、grad checkpointing、base 64→48→32、32 帧窗口；最终回退 2D VAE |
| DiT 采样全是噪声 | 先 overfit 8 clips；检查 latent normalization、flow 方向、timestep embedding |
| 文本条件弱 | 增加 templates、prompt dropout；必要时 class embedding + text embedding 混合 |
| 下载/解码失败 | 分 shard 下载、续传；用 PyAV 直接解码 bytes |
