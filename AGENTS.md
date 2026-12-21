# AGENTS.md — video_generation

> 项目级 agent 指令。通用风格（中文 prose、English technical terms、图内英文）继承自全局 AGENTS.md；本文件写项目特定约束。

## 0. 项目是什么

从零训练一个小的 **text-to-video** 模型，用于学习 video generation 的完整链路。目标不是 SOTA，而是**可解释、可复现、每个 shape 都说得清**。

- 硬件：单卡 RTX 5080 **Laptop**，16,303 MiB VRAM，`sm_120`，130 W 功耗墙。
- 软件：Python 3.12，PyTorch 2.13.0+cu130，torchvision 0.28，transformers 5.14，ffmpeg 8.0.1。
- 当前阶段：设计文档已写，尚未开始实现（见 `docs/plan.md`）。

## 1. 不可违反的约束

1. **From scratch**：不得使用任何预训练 video model 或 VAE 权重。允许使用 frozen CLIP text encoder 做条件、VGG/LPIPS 做 loss；所有 pretrained 组件必须在 `docs/design.md` 中列明。
2. **v1 数据规格**：160×120（源 320×240 resize），10 Hz，50 帧（5 秒），text-conditional；短于 5 秒的 clip 丢弃，不 pad。模型层的 latent/token 表需按此重算（见 `docs/design.md` 顶部变更说明）。
3. **只走 latent diffusion**：tiny 3D VAE + latent DiT。不要在 128×128×50 上做 pixel-space full-attention DiT（token 数不可接受）。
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

- `src/vidgen/interfaces/` **只放 `typing.Protocol` / `abc.ABC`，不放任何实现**。
- 实现放 `models/`、`data/`、`training/`、`sampling/`、`utils/`；**实现可以 import interfaces，interfaces 不能 import 实现**。
- 只在这些真正会替换/多实现的地方抽 interface：
  - `TextEncoder`
  - `MetricsLogger`
  - `CheckpointStore`
  - `Sampler`
  - `ClipDataset` / `LatentDataset`
- **不要为了抽象而抽象**：只有一个实现、且没有测试替身需求的 class，不强行造 interface。
- **依赖注入（dependency injection）**：所有协作者从构造函数传入；trainer 不自己创建 model，model 不自己创建 optimizer。
- **Factory 统一构造**：`src/vidgen/factory.py` 提供 `build_*` 函数，根据 config 的 `type` 字段返回具体实现。CLI 脚本只做三步：`parse config → build objects → run`。
- 公开 API 通过各 package 的 `__init__.py` 导出；内部方法用 `_` 前缀。
- 优先 `typing.Protocol`（结构化接口）；只有需要共享部分实现时才用 `abc.ABC`。

### 2.3 结构简洁

- 目录和模块保持扁平；不为了「将来可能」造多层 package。
- 一个函数只做一件事；函数超过 ~60 行就拆。
- 重复逻辑放 `utils/` 或基类，不复制粘贴。
- 配置进 YAML + dataclass；CLI 参数保持最少，复杂配置只走 YAML。
- 注释解释 **why**，不解释 what；每个 tensor 必须标 shape。
- 不引入不必要的依赖；优先标准库 + torch + 已安装包。

### 2.4 Shape 即契约

- 每个 model / interface 的 docstring 必须写清输入输出 shape，例如：
  `input: [B, 3, T, H, W] → output: [B, 8, T/2, H/8, W/8]`。
- 改 shape 必须同步更新 `tests/test_shapes.py`。
- 训练脚本启动时打印参数量、每个 batch 的 shape、tokens 数、peak VRAM。

### 2.5 最小示例（照着写）

```python
# src/vidgen/interfaces/text_encoder.py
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
# src/vidgen/models/clip_text_encoder.py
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

> **注意：** 下表按 128×128 编写。2026-12-06 数据改为 160×120 后，VAE latent 为 `[B,8,25,15,20]`；2×2 patch 不整除 15，DiT token 数需重算。模型配置在重新 `bench.py` 后再定稿。

| 组件 | 规格 |
|---|---|
| 分辨率 / 帧率 / 长度 | 128×128 / 10 Hz / 50 帧 |
| VAE | 3D causal，spatial 8×，temporal 2×，8 latent channels，base 64 |
| Latent | `[B, 8, 25, 16, 16]` |
| DiT | patch 1×2×2，1,600 tokens，d=384，12 blocks，6 heads，cross-attn to text |
| 条件 | frozen CLIP ViT-B/32，`[B, 77, 512]` → 384；10% prompt dropout；CFG 3–5 |
| Diffusion | rectified flow：`x_t=(1-t)x_0+t x_1`，目标 `x_1-x_0`，Euler 25–50 steps |
| Caption | 51 类 canonical English description + 5–8 templates |
| 参数量 | VAE ~12–18M；DiT ~30M |

## 4. 仓库结构

```text
video_generation/
├── AGENTS.md
├── README.md
├── docs/
│   ├── design.md
│   ├── plan.md
│   ├── 01-data.md
│   ├── 02-vae.md
│   ├── 03-diffusion.md
│   ├── 04-training.md
│   └── 05-results.md
├── configs/
│   ├── data_ucf101_51va.yaml
│   ├── vae3d_128.yaml
│   └── dit_flow_128x50.yaml
├── scripts/                    # thin CLI: parse -> build -> run
│   ├── download_dataset.py
│   ├── preprocess.py
│   ├── bench.py
│   ├── train_vae.py
│   ├── cache_latents.py
│   ├── train_dit.py
│   ├── sample.py
│   └── evaluate.py
├── src/vidgen/
│   ├── interfaces/             # Protocol / ABC only, zero implementation
│   │   ├── data.py
│   │   ├── logger.py
│   │   ├── checkpoint.py
│   │   ├── sampler.py
│   │   └── text_encoder.py
│   ├── models/                 # implementations
│   │   ├── vae3d.py
│   │   ├── dit.py
│   │   ├── clip_text_encoder.py
│   │   └── flow.py
│   ├── data/
│   │   ├── dataset.py
│   │   ├── preprocess.py
│   │   └── captions.py
│   ├── training/
│   │   ├── trainer.py          # BaseTrainer (template method)
│   │   ├── vae_trainer.py
│   │   ├── dit_trainer.py
│   │   └── ema.py
│   ├── sampling/
│   │   ├── euler.py
│   │   └── cfg.py
│   ├── config.py               # dataclass configs
│   ├── factory.py              # build_* from config
│   └── utils/
│       ├── video_io.py
│       ├── logging.py
│       ├── checkpoint.py
│       └── seed.py
├── tests/
│   ├── test_shapes.py
│   ├── test_flow.py
│   └── test_data.py
├── data/                       # gitignored
└── outputs/                    # gitignored
```

## 5. 常用命令

```bash
# 数据
python scripts/download_dataset.py --config configs/data_ucf101_51va.yaml
python scripts/preprocess.py --config configs/data_ucf101_51va.yaml

# 训练
python scripts/bench.py --config configs/vae3d_128.yaml
python scripts/train_vae.py --config configs/vae3d_128.yaml
python scripts/cache_latents.py --config configs/vae3d_128.yaml
python scripts/train_dit.py --config configs/dit_flow_128x50.yaml

# 采样 / 评估
python scripts/sample.py --config configs/dit_flow_128x50.yaml --prompt "a person playing the cello" --seed 0
python scripts/evaluate.py --config configs/dit_flow_128x50.yaml

# 测试
pytest tests/ -q
```

所有脚本必须：读 YAML config、写 `outputs/{run_name}/`、固定 seed、支持 resume。

## 6. 训练协议（gate 顺序）

1. `bench.py`：测 peak VRAM / step time，确定 batch。
2. 数据预处理：可视化检查 10 Hz 采样和 128×128 crop。
3. VAE：先在 8 clips 上过拟合，再全量训练；recon PSNR ≥ 24 dB 才继续。
4. Latent cache：检查均值/方差、无 NaN。
5. DiT overfit 8 clips：loss 明显下降、能重建这 8 个 clip，才允许全量训练。
6. 全量 DiT：每 5k steps 采样固定 prompt；记录 metrics。
7. 评估：每类 canonical prompt 生成样本；CLIPScore + 人工检查。

**禁止跳过 overfit gate。**

## 7. 当前状态与下一步

- 状态：设计文档已写，尚未开始实现。
- 下一步：M0（项目骨架 + interfaces/factory + 依赖 + bench）。
- 待验证：≥5s clip 数量、parquet video 解码路径、VAE/DiT 实际 VRAM 与 step time。
- 见 `docs/plan.md` 的 checklist。

## 8. 参考

- `docs/design.md`：完整设计与公式。
- `docs/plan.md`：实现计划与验收标准。
- `docs/04-training.md`：超参、显存、排错。
