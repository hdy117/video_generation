# 实现计划 — 小型 Text-to-Video（v1）

> 配套设计文档：`docs/design.md`。编码原则以根目录 `README.md` 为准：**Python、OOP、结构简洁、接口与实现分离**。
>
> **2026-12-21 更新**：VAE 固定为 frozen Wan2.1 VAE（不再自训）；M2 VAE 训练 → VAE 适配；M3 latent cache 已实现并跑完。当前状态：M1 ✅、M2 ✅、M3 ✅；下一步 M4 DiT overfit。

## 0. 范围

- 数据：`MTEB/UCF101-51VA`，51 类，6,837 clips（实际保留 4,497 条 ≥5s）
- 规格：160×120，10 Hz，5 秒（50 帧，VAE 前裁成 49 帧）；短于 5 秒丢弃，不 pad
- 架构：frozen Wan2.1 VAE + latent DiT + rectified flow + frozen CLIP ViT-B/32 cross-attention
- 条件：text-conditional（51 类 canonical descriptions + templates，已离线编码缓存）
- 硬件：单卡 RTX 5080 Laptop，16 GB VRAM

## 1. 里程碑与验收

| 里程碑 | 交付物 | Gate | GPU 时间 | 状态 |
|---|---|---|---|---|
| M0 脚手架 | 项目结构、interfaces、factory、依赖、`bench.py` | 测出 peak VRAM 与 step time | < 1h | 部分（无 `bench.py`） |
| M1 数据 | `train.npy`、`test.npy`、captions、统计 | 实际 train 3,275 / test 1,222（全部 ≥5s，无 padding）；50 帧/160×120；caption 覆盖 51 类 | 1–3h | ✅ |
| M2 VAE | `WanVaeAdapter` + `ClipTextEncoder` | 160×120/49 帧 encode→decode PSNR ≥ 24 dB（实测 34.9 dB） | < 0.1h | ✅ |
| M3 Latent cache | `latents_{train,test}.npy`、`text_embeds.npy`、`text_mask.npy`、`text_index.json`、`cache_meta.json` | 无 NaN；shape/dtype 正确；text 358 行（末行为空 CFG prompt） | ~0.5h | ✅ |
| M4 DiT overfit | overfit 曲线、8 个重建样本 | 能重建这 8 个 clip 的大致运动 | < 1h | 待做 |
| M5 DiT 全量 | 最终 checkpoint、每类样例 MP4 | 每类 prompt 至少一个动作可辨认的样本 | 6–15h | 待做 |
| M6 评估/文档 | 评估报告、`docs/01–05`、README | 所有命令可复现 | 1–2h | 待做 |

## 2. 任务清单

### Phase 0 — 脚手架（M0，部分完成）

- [x] 创建 `.gitignore`（`data/`、`outputs/`、`ckpt/`、`*.ckpt`、`*.npy`）
- [ ] `README.md` 骨架：安装、数据、训练、采样命令
- [x] `pyproject.toml`（`name = "vg"`，`packages.find include = ["vg*"]`，`pytest pythonpath = ["."]`）：`torch`、`numpy`、`pyarrow`、`av`、`modelscope`、`matplotlib`、`Pillow`、`protobuf`
- [x] `configs/` 配置（JSON，schema 见 `proto/vg_config.proto`；由 `scripts/gen_configs.py` 从 proto builder 生成）
- [x] `vg/proto/`：由 `scripts/gen_proto.py` 生成 `vg_config_pb2.{py,pyi}`；`vg/config.py` + `config_types.py` + `config_proto.py`
- [ ] `vg/interfaces/`：只放 Protocol / ABC
  - [ ] `data.py`：`ClipDataset`、`LatentDataset`
  - [ ] `logger.py`：`MetricsLogger`
  - [ ] `checkpoint.py`：`CheckpointStore`
  - [ ] `sampler.py`：`Sampler`
  - [ ] `text_encoder.py`：`TextEncoder`
- [x] `vg/config.py`：JSON -> proto 校验 -> frozen dataclass
- [x] `vg/factory.py`：`build_wan_vae`、`build_clip_text_encoder`、`build_latent_cache_pipeline`、`build_data_preprocessor` 等
- [ ] `vg/` 其余包骨架：`interfaces/`、`training/`、`sampling/`（`models/`、`data/`、`utils/` 已有实现）
- [ ] `utils/seed.py`、`utils/logging.py`、`utils/checkpoint.py`
- [ ] `scripts/bench.py`：对 VAE/DiT 测 batch size → peak VRAM、step time
- [ ] `tests/test_shapes.py` 骨架；`tests/fakes.py`（fake logger / fake checkpoint）
- [ ] Gate：跑通一次 VAE forward/backward 和 DiT forward/backward，输出 benchmark 表

### Phase 1 — 数据（M1）✅

- [x] `scripts/download_dataset.py`：`modelscope.snapshot_download` 或逐 shard 下载，支持断点续传
- [x] 用 `pyarrow` 检查 parquet schema：`video` 字段是 `struct<bytes,path>` 还是 binary
- [x] `vg/data/preprocess.py`：解码 → 10 Hz 重采样 → 160×120 resize → 50 帧窗口；短于 5s 丢弃，不 pad
- [x] `vg/data/captions.py`：51 类 canonical English descriptions + 5–8 templates
- [x] `scripts/preprocess.py`：写 `train.npy`、`test.npy`、`labels.npy`、`meta.json`
- [x] 数据统计：时长分布、≥5s 数量、类别直方图、解码失败数
- [x] 可视化：随机 8 个 clip 的 50 帧网格
- [x] Gate：train clips 3,275（全部 ≥5s，无 padding）；shape `[N,50,120,160,3]`；caption 覆盖所有 label（详见 `docs/01-data.md`）

### Phase 2 — VAE（M2）✅（frozen Wan2.1 VAE）

- [x] `vg/models/wan_vae.py`：`WanVaeAdapter`（`importlib` 加载 `vae/wan2.1/wan/modules/vae.py`，不改源码；冻结参数；`encode`/`decode` 带 shape 校验：`T % 4 == 1`、`H/W % 8 == 0`）
- [x] `vg/config.py`：`WanVaeConfig`、`ClipTextConfig`；`configs/wan_vae.json`
- [x] `vg/factory.py`：`build_wan_vae`、`build_clip_text_encoder`
- [x] tests：`tests/test_wan_vae.py`（tiny WanVAE_ + 真实权重 round-trip；T=50 被拒绝）；`tests/test_clip_text_encoder.py`
- [x] recon 检查：真实 clip 160×120/49 帧 encode→decode PSNR 34.9 dB；peak VRAM 0.92 GB；bf16 encode 0.18 s / decode 0.26 s
- [x] `vg/models/clip_text_encoder.py`：frozen CLIP ViT-B/32 text tower（63M，冻结），输出 `[N,77,512]` + mask；模型 `ckpt/clip-vit-base-patch32`（ModelScope `openai-mirror/clip-vit-base-patch32`）

### Phase 3 — Latent & Text cache（M3）✅

- [x] `vg/utils/memmap_writer.py`：`MemmapArrayWriter`（通用 dtype，tmp + compact）
- [x] `vg/utils/dtypes.py`：`resolve_dtype`
- [x] `vg/data/latent_cache.py`：`LatentCachePipeline`；视频 50 帧裁 49 帧 → Wan2.1 VAE encode → fp16 `[N,16,13,15,20]`；text 357 prompts + 空串 → `[358,77,512]` fp16 + mask + `text_index.json`；`cache_meta.json` 含 per-channel mean/std
- [x] `configs/latent_cache.json`：`encode_frames: 49`、`batch_size: 8`、`save_dtype: float16`、嵌套 `vae`/`text` 段
- [x] `scripts/cache_latents.py`：只做 parse → build → run
- [x] 全量运行（~32 分钟，4,497 clips）：`data/latents/ucf101_51va/`，详见 `docs/02-latent-cache.md`
- [x] Gate：无 NaN；train/test labels 与源一致；text 358 行（末行空串 mask sum = 2）

### Phase 4 — DiT overfit（M4，待做）

- [ ] `vg/models/flow.py`：插值、velocity target、Euler sampler
- [ ] `vg/data/dataset.py`：读 `data/latents/ucf101_51va/` memmap（latent + labels + text index）
- [ ] `vg/models/dit.py`：patchify、AdaLN、self-attn、cross-attn、unpatchify（输入 latent `[B,16,13,15,20]` → patch 1×2×2，H pad 15→16 → 1,040 tokens，patch dim 64）
- [ ] tests：patchify/unpatchify round-trip；`t=0/1` 边界；Euler shape
- [ ] `vg/training/dit_trainer.py`：flow loss、EMA、checkpoint/resume
- [ ] `scripts/train_dit.py`：先在 8 个 clip 上 overfit 2k steps
- [ ] Gate：loss 明显下降；采样能重建这 8 个 clip 的大致运动

### Phase 5 — DiT 全量（M5）

- [ ] 全量训练 60k–120k steps：batch 16、lr 3e-4、cosine、EMA 0.9999
- [ ] 每 5k steps 用固定 prompt 采样 4 个视频
- [ ] checkpoint/resume；metrics.csv
- [ ] `vg/sampling/euler.py` + `cfg.py`；`scripts/sample.py`
- [ ] Gate：每类 canonical prompt 至少一个动作可辨认的样本

### Phase 6 — 评估与文档（M6）

- [ ] `scripts/evaluate.py`：PSNR/SSIM、CLIPScore；FVD 可选
- [x] `docs/01-data.md`：数据格式、统计、预处理
- [x] `docs/02-latent-cache.md`：frozen Wan2.1 VAE + CLIP text cache、shape、统计、复现命令
- [ ] `docs/03-diffusion.md`：flow matching、DiT、CFG、采样
- [ ] `docs/04-training.md`：超参、显存、排错
- [ ] `docs/05-results.md`：训练曲线、样例、评估
- [ ] README 完整命令链
- [ ] Gate：干净环境按 README 可复现

## 3. 编码架构约束（与 `README.md` 第 2 节一致）

- [ ] 所有核心组件是 class；组合优于继承。
- [ ] `interfaces/` 只放 `Protocol` / `ABC`，不写实现。
- [ ] 实现 import interfaces；interfaces 不 import 实现。
- [ ] 依赖通过构造函数注入；trainer 不自己创建 model。
- [ ] 构造统一走 `factory.py`；CLI 只做 `parse → build → run`。
- [ ] 每个 tensor 的 shape 写在 docstring；改 shape 同步改 tests。
- [ ] 一个文件一个主要 class；文件 < 250 行。
- [ ] 配置用 JSON + proto 校验 + dataclass，不用裸 dict 传参。
- [ ] 不为了抽象而抽象：只有一个实现且无测试替身需求，不造 interface。

## 4. 时间线（粗略）

| Day | 内容 |
|---|---|
| 1 | M0 + M1：脚手架、interfaces/factory、依赖、下载、预处理、benchmark |
| 2 | M2 + M3：frozen Wan2.1 VAE 适配、CLIP 文本塔、latent/text cache（已跑完） |
| 3–5 | M4–M5：DiT overfit、全量训练、采样 |
| 6 | M6：评估、文档、样例 |

> GPU 时间约 1 天（VAE 不再训练，缓存 ~32 分钟）；受 130 W 功耗墙影响，日历时间约 3–6 天。

## 5. 验收清单

- [x] VAE recon PSNR ≥ 24 dB（frozen Wan2.1 VAE 实测 34.9 dB，160×120/49 帧）
- [x] latent/text cache 无 NaN、shape/dtype 正确（M3 gate）
- [ ] 8-clip overfit 成功
- [ ] 每类 prompt 至少一个动作可辨认的 5s 视频
- [ ] 所有命令按 README 顺序可跑通
- [ ] 文档含公式、shape 表、训练曲线、样例
- [ ] `data/`、`outputs/`、`ckpt/` 未被提交
- [ ] 代码通过 `README.md` 第 2 节的 OOP / 接口分离检查

## 6. 风险与应对

| 风险 | 应对 |
|---|---|
| ≥5s clips 不足 | last-frame pad 并标记；或升级完整 UCF101（39.5 GB） |
| VAE 帧数不满足 `T = 4k+1` | `WanVaeAdapter` 强制校验并抛 `ValueError`；50 帧裁 49 帧 |
| 缓存 encode OOM | 降 `configs/latent_cache.json` 的 `batch_size`（8→4→2；实测 bs=8 peak ≈ 2.9 GB、bs=16 ≈ 5.3 GB） |
| DiT 采样全是噪声 | 先 overfit 8 clips；检查 latent normalization、flow 方向、timestep embedding |
| 文本条件弱 | 增加 templates、prompt dropout；必要时 class embedding + text embedding 混合 |
| 下载/解码失败 | 分 shard 下载、续传；用 PyAV 直接解码 bytes |
