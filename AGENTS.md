# AGENTS.md — video_generation

> 项目级 agent 指令。通用风格（中文 prose、English technical terms、图内英文）继承自全局 AGENTS.md；本文件写项目特定约束。

## 0. 项目是什么

从零训练一个小的 **text-to-video** 模型，用于学习 video generation 的完整链路。目标不是 SOTA，而是**可解释、可复现、每个 shape 都说得清**。

- 硬件：单卡 RTX 5080 **Laptop**，16,303 MiB VRAM，`sm_120`，130 W 功耗墙。
- 软件：Python 3.12，PyTorch 2.13.0+cu130，torchvision 0.28，transformers 5.14，ffmpeg 8.0.1。
- 当前阶段：数据预处理已实现；VAE 固定为 frozen Wan2.1 VAE（`WanVaeAdapter`）且 CLIP 文本编码器（`ClipTextEncoder`）已接入；离线 latent/text cache 已完成；配置由 proto schema 约束（JSON + `vg_config_pb2`）；DiT/训练阶段尚未开始（见 `docs/plan.md`）。

## 1. 不可违反的约束

1. **DiT from scratch，VAE 用预训练**：DiT 从零训练；VAE 固定使用 frozen Wan2.1 VAE 权重（`vae/wan2.1/ckpt/Wan2.1_VAE.pth`，经 `vg/models/wan_vae.py` 的 `WanVaeAdapter` 接入，**不修改 `vae/wan2.1/` 源码**）。允许使用 frozen CLIP text encoder 做条件、VGG/LPIPS 做 loss；所有 pretrained 组件必须在 `docs/design.md` 中列明。
2. **v1 数据规格**：160×120（源 320×240 resize），10 Hz，50 帧（5 秒），text-conditional；短于 5 秒的 clip 丢弃，不 pad。模型层的 latent/token 表需按此重算（见 `docs/design.md` 顶部变更说明）。**Wan2.1 VAE 要求帧数满足 `T = 4k + 1`（且 `H % 8 == 0`、`W % 8 == 0`）**；数据 50 帧编码前裁成 49 帧（丢最后一帧），或训练时用合法帧数（如 49/53），不满足时 adapter 抛 `ValueError`。
3. **只走 latent diffusion**：frozen Wan2.1 VAE + latent DiT。不要在 pixel-space 上做 full-attention DiT（token 数不可接受）。
4. **数据**：`MTEB/UCF101-51VA`（ModelScope，5.4 GB）。仅研究/学习用途，不得再分发原始视频；`data/` 加入 `.gitignore`。
5. **16 GB VRAM 是硬边界**：任何新配置先跑 `scripts/bench.py`；OOM 时按 `docs/design.md` 第 6.3 节的降级阶梯处理。
6. **不主动 commit / push**，除非用户明确要求。

## 2. 编码原则（强制）

> 四句话：**Python 实现，OOP 设计，结构简洁，接口与实现分离。**
> 这不是建议，是代码 review 的通过标准。违反其中任何一条，先改代码再谈功能。

### 2.1 Python + OOP

- 语言固定为 **Python 3.12 + PyTorch**；不使用其他语言写训练/模型核心。
- 核心组件一律用 **class** 表达：model、dataset、trainer、sampler、text encoder、logger、checkpoint store。
- **组合优于继承（composition over inheritance）**：
  - model 由 `Block` / `Layer` 组合；
  - trainer 由 `model`、`loss`、`optimizer`、`sampler`、`logger`、`checkpoint` 组合；
  - 不写 `BaseModel → MyModel → MyModelV2` 这种继承链。
- 继承只允许两种用途：
  1. 继承 `torch.nn.Module`；
  2. 继承 interface 的抽象基类（且只在需要共享实现时）。
- 每个 class 只承担一个职责；**一个文件一个主要 class**；单个文件目标 **< 250 行**。
- 配置与数据传递用 `@dataclass`，不要用裸 `dict` 在模块之间乱传。
- 不写全局可变状态；依赖通过构造函数注入，不在 class 内部 `new` 全局对象、不读全局 config。

### 2.2 接口与实现分离

- `vg/interfaces/` **只放 `typing.Protocol` / `abc.ABC`，不放任何实现**。
- 实现放 `models/`、`data/`、`training/`、`sampling/`、`utils/`；**实现可以 import interfaces，interfaces 不能 import 实现**。
- 只在这些真正会替换/多实现的地方抽 interface：
  - `TextEncoder`
  - `MetricsLogger`
  - `CheckpointStore`
  - `Sampler`
  - `ClipDataset` / `LatentDataset`
- **不要为了抽象而抽象**：只有一个实现、且没有测试替身需求的 class，不强行造 interface。
- **依赖注入（dependency injection）**：所有协作者从构造函数传入；trainer 不自己创建 model，model 不自己创建 optimizer。
- **Factory 统一构造**：`vg/factory.py` 提供 `build_*` 函数，根据 config 的 `type` 字段返回具体实现。CLI 脚本只做三步：`parse config → build objects → run`。
- 公开 API 通过各 package 的 `__init__.py` 导出；内部方法用 `_` 前缀。
- 优先 `typing.Protocol`（结构化接口）；只有需要共享部分实现时才用 `abc.ABC`。

### 2.3 结构简洁

- 目录和模块保持扁平；不为了「将来可能」造多层 package。
- 一个函数只做一件事；函数超过 ~60 行就拆。
- 重复逻辑放 `utils/` 或基类，不复制粘贴。
- 配置进 JSON + dataclass；CLI 参数保持最少，复杂配置只走 JSON。
- **Config schema 以 `proto/vg_config.proto` 为准**：所有 JSON 先经 protobuf（`json_format.ParseDict(..., ignore_unknown_fields=False)`）校验字段名/类型/枚举，再转 frozen dataclass（`vg/config_types.py`）。改字段先改 `.proto`，再跑 `python scripts/gen_proto.py` 重新生成 `vg/proto/vg_config_pb2.{py,pyi}`；**`configs/*.json` 由 `scripts/gen_configs.py` 中的 proto builder 直接生成**（不要手改 JSON），改完 builder 跑 `PYTHONPATH=. python scripts/gen_configs.py`。JSON ↔ proto 互转走 `vg/config_proto.py`（`json_to_proto` / `proto_to_dict` / `proto_to_json` / `write_proto_json`；重复 key、未知字段、非法枚举都抛 `ValueError`）。
- 注释解释 **why**，不解释 what；每个 tensor 必须标 shape。
- 不引入不必要的依赖；优先标准库 + torch + 已安装包。

### 2.4 Shape 即契约

- 每个 model / interface 的 docstring 必须写清输入输出 shape，例如：
  `input: [B, 3, T, H, W] → output: [B, 8, T/2, H/8, W/8]`。
- 改 shape 必须同步更新 `tests/test_shapes.py`。
- 训练脚本启动时打印参数量、每个 batch 的 shape、tokens 数、peak VRAM。

### 2.5 最小示例（照着写）

```python
# vg/interfaces/text_encoder.py
from typing import Protocol
import torch


class TextEncoder(Protocol):
    """Text -> token embeddings. Output: [N, L, hidden_dim]."""

    hidden_dim: int

    def encode(self, prompts: list[str]) -> torch.Tensor:
        """Return float tensor [N, L, hidden_dim]."""
        ...
```

```python
# vg/models/clip_text_encoder.py
import torch
from transformers import CLIPModel, CLIPTokenizer


class ClipTextEncoder:
    """Frozen CLIP ViT-B/32 text encoder. Output: [N, 77, 512]."""

    hidden_dim = 512

    def __init__(self, model_dir: str, *, max_length: int = 77) -> None:
        self._tokenizer = CLIPTokenizer.from_pretrained(model_dir)
        self._model = CLIPModel.from_pretrained(model_dir).eval()
        self._max_length = max_length
        for p in self._model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode(self, prompts: list[str]) -> torch.Tensor:
        batch = self._tokenizer(
            prompts, padding="max_length", truncation=True,
            max_length=self._max_length, return_tensors="pt",
        ).to(self._model.device)
        return self._model.get_text_features(**batch)  # [N, 77, 512]
```

```python
# 训练入口：只做装配
trainer = DiTTrainer(
    model=build_model(cfg.model),
    text_encoder=build_text_encoder(cfg.text_encoder),
    sampler=build_sampler(cfg.sampler),
    logger=build_logger(cfg.logger),
    checkpoint=build_checkpoint(cfg.checkpoint),
)
trainer.fit()
```

### 2.6 测试要求

- `tests/test_shapes.py`：所有 model / interface 的 shape 契约。
- `tests/test_flow.py`：flow matching 的边界条件和 Euler 更新。
- trainer 测试使用 **fake logger / fake checkpoint**（实现同一 interface），不允许真实写盘。
- 任何新 class 至少有一个测试；没有测试的组件不允许进入 `main` 路径。

## 3. 固定架构（v1）

> **注意：** VAE 固定为 frozen Wan2.1 VAE：160×120、T=49（`T % 4 == 1`）时 latent 为 `[B, 16, 13, 15, 20]`；DiT 用 patch 1×2×2（latent height pad 15→16）→ `13 × 8 × 10 = 1,040` tokens，patch dim 64。模型与训练配置见 `configs/model_dit.json` / `configs/train_dit.json`（由 `proto/vg_config.proto` 生成），`bench.py` 实测后再定稿。

| 组件 | 规格 |
|---|---|
| 分辨率 / 帧率 / 长度 | 160×120 / 10 Hz / 50 帧（编码前裁成 49 帧） |
| VAE | frozen Wan2.1 VAE：3D causal，spatial 8×，temporal 4×，16 latent channels，126.9M 参数，bf16 autocast（权重 fp32 冻结） |
| Latent | 160×120、T=49 → `[B, 16, 13, 15, 20]`（已按 Wan mean/std 标准化） |
| DiT | patch 1×2×2（H pad 15→16），1,040 tokens，d=384，12 layers，6 heads，cross-attn to text（`configs/model_dit.json`） |
| 条件 | frozen CLIP ViT-B/32，`[B, 77, 512]` → 384；10% prompt dropout；CFG 3–5 |
| Diffusion | rectified flow：`x_t=(1-t)x_0+t x_1`，目标 `x_1-x_0`，Euler 25–50 steps |
| Caption | 51 类 canonical English description + 5–8 templates |
| 参数量 | VAE 126.9M（冻结）；DiT ~30M |

**Wan2.1 VAE 接入约定：**

- 配置 `configs/wan_vae.json`（`WanVaeConfig`）；构造走 `factory.build_wan_vae`。
- 接口：`encode(video: float [B, 3, T, H, W] ∈ [-1, 1]) → latent [B, 16, (T-1)//4+1, H/8, W/8]`；`decode` 反向并 clamp 到 `[-1, 1]`。
- **帧数硬约束：`T = 4k + 1`（k ≥ 0），即 1, 5, 9, 13, …, 49, 53, …；同时 `H % 8 == 0`、`W % 8 == 0`。** 不满足时 adapter 抛 `ValueError`（Wan 原生 encoder 按 1, 4, 4, … 分块，会静默丢帧：实测 T=50 丢掉第 50 帧）。latent 时间长度为 `(T-1)//4 + 1 = k + 1`：T=49 → 13，T=53 → 14。
- 数据：50 帧 clip 编码前裁成 49 帧（丢弃最后一帧），latent 为 `[B, 16, 13, 15, 20]`。
- 加载：`importlib` 按路径加载 `vae/wan2.1/wan/modules/vae.py`，不触发 `wan/__init__.py` 的重型导入；不改 `vae/wan2.1/` 任何文件。
- 实测（160×120、49 帧、RTX 5080 Laptop）：encode+decode peak VRAM ~0.92 GB，PSNR ~34.9 dB，bf16 下单条 encode ~0.18 s / decode ~0.26 s。

## 3.1 工作流：预处理 → Latent/Text Cache → DiT（线框图）

> 目标：训练前把所有视频和文本一次性编码成 latent / embedding 落盘，训练循环只读 memmap，不再跑 VAE / CLIP。

```text
阶段 1：数据预处理（已实现）
  MTEB/UCF101-51VA parquet
    ──decode / 10Hz / resize 160×120──► data/processed/ucf101_51va/
         train.npy [3275, 50, 120, 160, 3] uint8
         test.npy  [1222, 50, 120, 160, 3] uint8
         captions.json (51 类 × 7 prompts) / *_labels.npy / meta.json
                            │
阶段 2：Latent & Text Cache（已实现，scripts/cache_latents.py，离线一次）
                            ▼
  video [N,50,120,160,3] uint8
    │ 裁成 49 帧 (T = 4k+1) → [-1,1] → [N,3,49,120,160]
    ▼
  frozen Wan2.1 VAE encode (bf16, no grad)
    ▼
  latents_{split}.npy  [N, 16, 13, 15, 20] fp16 memmap
  {split}_labels.npy   拷贝自源数据

  captions.json 357 条 prompts + "" → 358 条
    │ tokenize max_length=77
    ▼
  frozen CLIP ViT-B/32 text tower
    ▼
  text_embeds.npy  [358, 77, 512] fp16
  text_mask.npy    [358, 77]      uint8
  text_index.json  class → prompt rows（第 357 行 = "" 供 CFG）
  cache_meta.json  配置 / counts / latent per-channel mean·std
                            │
阶段 3：DiT + Flow Matching（下一步，尚未实现）
                            ▼
  Dataset 只读 memmap：latent [B,16,13,15,20] + text [B,77,512] (+mask)
```

**Cache 约定：**

- 配置 `configs/latent_cache.json`（`LatentCacheConfig`，含嵌套 `vae` / `text` 段）；构造走 `factory.build_latent_cache_pipeline`。
- 输出目录 `data/latents/ucf101_51va/`（`output_dir` 可配）；写入用 `MemmapArrayWriter`（tmp 文件 + compact）。
- `encode_frames` 必须满足 `T % 4 == 1`（默认 49）；源数组帧数不足或为空时抛错，不产出半成品。
- 文本行顺序：按 `captions.json` 的 `class_names` 依次排列每个类的 prompts，最后一行是空串 `""`（`unconditional_row`），供 CFG 使用。
- 训练阶段只读缓存：`text_index.json` 提供每个类对应的 embedding 行号。

**日志：** 统一用 `from vg.utils import get_logger; log = get_logger(__name__)`（loguru，stderr，默认 INFO，环境变量 `VG_LOG_LEVEL=DEBUG` 可调）。

## 4. 仓库结构

```text
video_generation/
├── AGENTS.md
├── README.md
├── docs/
│   ├── design.md
│   ├── plan.md
│   ├── 01-data.md
│   ├── 02-latent-cache.md
│   ├── 03-diffusion.md
│   ├── 04-training.md
│   └── 05-results.md
├── proto/
│   └── vg_config.proto     # config schema（data / latent cache / model / training）
├── configs/
│   ├── data_ucf101_51va.json
│   ├── wan_vae.json
│   ├── latent_cache.json
│   ├── model_dit.json          # DiT model config
│   └── train_dit.json          # DiT training config
├── scripts/                    # thin CLI: parse -> build -> run
│   ├── download_dataset.py
│   ├── preprocess.py
│   ├── export_clips.py
│   ├── bench.py
│   ├── cache_latents.py
│   ├── gen_proto.py            # regenerate protobuf .py/.pyi
│   ├── gen_configs.py          # generate configs/*.json from proto
│   ├── train_dit.py
│   ├── sample.py
│   └── evaluate.py
├── vg/
│   ├── interfaces/             # Protocol / ABC only, zero implementation
│   │   ├── data.py
│   │   ├── logger.py
│   │   ├── checkpoint.py
│   │   ├── sampler.py
│   │   └── text_encoder.py
│   ├── models/                 # implementations
│   │   ├── wan_vae.py
│   │   ├── clip_text_encoder.py
│   │   ├── dit.py
│   │   └── flow.py
│   ├── data/
│   │   ├── dataset.py
│   │   ├── latent_cache.py
│   │   ├── preprocess.py
│   │   └── captions.py
│   ├── proto/                  # generated protobuf (do not edit)
│   │   ├── vg_config_pb2.py
│   │   └── vg_config_pb2.pyi
│   ├── training/
│   │   ├── trainer.py          # BaseTrainer (template method)
│   │   ├── dit_trainer.py
│   │   └── ema.py
│   ├── sampling/
│   │   ├── euler.py
│   │   └── cfg.py
│   ├── config.py               # JSON -> proto validate -> dataclass
│   ├── config_proto.py         # JSON <-> proto conversion helpers
│   ├── config_types.py         # frozen dataclass configs
│   ├── factory.py              # build_* from config
│   └── utils/
│       ├── video_io.py
│       ├── memmap_writer.py
│       ├── dtypes.py
│       ├── logging.py          # get_logger (loguru)
│       ├── checkpoint.py
│       └── seed.py
├── tests/                      # 128 个测试（python -m pytest tests/ -q）
│   ├── test_config*.py         # JSON/proto 配置校验、互转、生成一致性
│   ├── test_wan_vae.py / test_clip_text_encoder.py / test_latent_cache.py
│   ├── test_pipeline.py / test_preprocess.py / ...
│   └── test_shapes.py / test_flow.py（DiT 阶段待补）
├── data/                       # gitignored
└── outputs/                    # gitignored
```

## 5. 常用命令

> 脚本导入 `vg` 包：`pip install -e .` 一次即可，或运行时加 `PYTHONPATH=.`（如 `PYTHONPATH=. python scripts/cache_latents.py ...`）。

```bash
# 数据
python scripts/download_dataset.py --config configs/data_ucf101_51va.json
python scripts/preprocess.py --config configs/data_ucf101_51va.json

# Latent / Text cache（VAE、CLIP 冻结，离线一次）
python scripts/cache_latents.py --config configs/latent_cache.json

# 训练
python scripts/bench.py --config configs/wan_vae.json
python scripts/train_dit.py --config configs/train_dit.json

# 采样 / 评估
python scripts/sample.py --config configs/train_dit.json --prompt "a person playing the cello" --seed 0
python scripts/evaluate.py --config configs/train_dit.json

# Config schema
python scripts/gen_proto.py    # 改 proto/ 后重新生成 pb2 .py/.pyi
PYTHONPATH=. python scripts/gen_configs.py   # 由 proto builder 重新生成 configs/*.json

# 测试
pytest tests/ -q
```

所有脚本必须：读 JSON config、写 `outputs/{run_name}/`、固定 seed、支持 resume。

## 6. 训练协议（gate 顺序）

1. `bench.py`：测 peak VRAM / step time，确定 batch。
2. 数据预处理：可视化检查 10 Hz 采样和 160×120 resize。
3. VAE：使用 frozen Wan2.1 VAE，不训练；用 `WanVaeAdapter` 在 8 clips 上做 encode→decode 重建检查（实测 160×120/49 帧 PSNR ≈ 34.9 dB，参考门槛 ≥ 24 dB）后才继续。
4. Latent cache：检查均值/方差、无 NaN。
5. DiT overfit 8 clips：loss 明显下降、能重建这 8 个 clip，才允许全量训练。
6. 全量 DiT：每 5k steps 采样固定 prompt；记录 metrics。
7. 评估：每类 canonical prompt 生成样本；CLIPScore + 人工检查。

**禁止跳过 overfit gate。**

## 7. 当前状态与下一步

- 状态：数据阶段已实现（train 3,275 / test 1,222）；frozen Wan2.1 VAE 适配器已接入（`vg/models/wan_vae.py`）；frozen CLIP ViT-B/32 文本编码器已接入（`vg/models/clip_text_encoder.py`）；离线 latent/text cache 已实现（`vg/data/latent_cache.py` + `scripts/cache_latents.py`）；DiT/训练阶段尚未开始。
- 下一步：DiT + flow matching 训练（`configs/model_dit.json` + `configs/train_dit.json`，读 `data/latents/ucf101_51va/` 缓存）。
- 待验证：DiT 实际 VRAM 与 step time（先跑 `scripts/bench.py --config configs/model_dit.json`）。
- 见 `docs/plan.md` 的 checklist。

## 8. 参考

- `docs/design.md`：完整设计与公式。
- `docs/plan.md`：实现计划与验收标准。
- `docs/04-training.md`：超参、显存、排错。
