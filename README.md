# README.md — video_generation

> 项目说明与约束（原 AGENTS.md 重命名而来）。通用风格（中文 prose、English technical terms、图内英文）继承自全局 AGENTS.md；本文件写项目特定约束与使用说明。

## 0. 项目是什么

从零训练一个小的 **text-to-video** 模型，用于学习 video generation 的完整链路。目标不是 SOTA，而是**可解释、可复现、每个 shape 都说得清**。

- 硬件：单卡 RTX 5080 **Laptop**，16,303 MiB VRAM，`sm_120`，130 W 功耗墙。
- 软件：Python 3.12，PyTorch 2.13.0+cu130，torchvision 0.28，transformers 5.14，ffmpeg 8.0.1。
- 当前阶段：数据预处理已实现；VAE 固定为 frozen Wan2.1 VAE（`WanVaeAdapter`）且 CLIP 文本编码器（`ClipTextEncoder`）已接入；离线 latent/text cache 已完成；配置由 proto schema 约束（JSON + `vg_config_pb2`）；注意力基础模块已实现（`AttentionBase` / `SelfAttentionFast` / `CrossAttentionFast` / `RollingKVCache`，含教学文档 `vg/models/attention_guide.md`）；DiT block / 训练阶段尚未开始（见 `docs/plan.md`）。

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

### 3.2 注意力模块约定（`vg/models/`）

- `AttentionBase`（`attention_base.py`）：`SelfAttentionFast` / `CrossAttentionFast` 的共享底座（`x_norm`、`q/k/v_proj`、`atten_out_proj`、`attn_out_norm`、`ffn`）。输入 `[..., L, d_model]`（至少 3 维，最后一维 = `d_model`），输出同 shape；支持任意 lead dims、GQA/MQA（`n_kv_head` 必须整除 `n_head`，`<= 0` 回退为 `n_head`）。
- `SelfAttentionFast`（`self_attention_fast.py`）：Q/K/V 都来自 `x`；`forward(x)` 训练用（支持 `is_causal`），`inference(x)` 推理用（`@torch.no_grad()`，`max_kv_cache > 0` 时接入 `RollingKVCache`）。causal decode 分支：prefill 用 `is_causal=True`，单 token decode 用 `is_causal=False`，多 token decode 用显式 `_decode_causal_mask`（`kv_pos <= (kv_len - n_tokens) + i`）；`reset_cache()` 清空。
- `CrossAttentionFast`（`cross_attention_fast.py`）：Q 来自 `x`，K/V 来自 `x_kv`（独立 `kv_norm`）；没有 `is_causal` 概念（`_attn_block_` 不接收 `is_causal`，SDPA 恒 `False`），不使用 rolling cache（`x_kv` 固定；`max_kv_cache` 参数仅继承保留）。`attn_mask` 支持通用 `[..., a, b, n_tokens_kv]`：`a` = head 维（`1` / `n_kv_head` / `n_head`，`n_kv_head` 自动 `repeat_interleave` 到 `n_head`），`b` = query 维（`1` / `Lq`），lead dims 可广播；简写 `[*lead, b, kv]` / `[*lead, kv]` / `[b, kv]` / `[kv]`；整型（uint8）转 bool、浮点视为 additive、device 自动对齐；输出秩 = `x.ndim + 1`。
- adaLN 独立模块（`adaln.py`，**不改 attention 模块**）：`modulate(x, shift, scale)` 实现 `x * (1 + scale) + shift`；`AdaLNModulation(d_model, n_mod=9, zero_init=True)` 把 `cond [B, d_model]` 映射成 9 个 `[B, 1, d_model]`（最后一层零初始化）；`AdaLNSelfAttention` / `AdaLNCrossAttention` 组合并复用 `SelfAttentionFast` / `CrossAttentionFast` 的投影、GQA、mask 校验（`x_norm` 置为 Identity、用无仿射 `norm` + `modulate` 代替、释放内部 FFN）；`AdaLNFFN` 是 adaLN 调制的 FFN（`modulate(LayerNorm(x)) → Linear → GELU → Linear`，残差乘 gate）。
- `DiTBlock`（`dit_block.py`）：adaLN-Zero 调制的 `self-attn → cross-attn → FFN`。`x [B, N, d_model]`、`cond [B, d_model]`（时间步 embedding）、`context [B, Lkv, d_model]`（文本）、可选 `attn_mask` → `[B, N, d_model]`；`adaLN_modulation` 把 cond 映射成 9 路 `shift/scale/gate`（每子层 3 路），零初始化（初始 block 为恒等映射）。
- `RollingKVCache`（`rolling_cache.py`）：预分配环形 buffer `[*lead_dims, n_head, capacity, head_dim]`（non-persistent `register_buffer`），`index_copy_` 写入 + 写指针 / `torch.roll` 读出时间序，无 `cat`；`append(k, v)` / `get()` / `reset()`。
- 教学文档：`vg/models/attention_guide.md`（self/cross attention 原理、例子、对比、mask 形状、本代码实现对照、FAQ）；`docs/adaln_guide.html`（adaLN 教学页）。
- 测试：`tests/test_transformer_fast.py`（Self/Cross attention 的 shape、causal、GQA、mask、KV cache）、`tests/test_rolling_cache.py`、`tests/test_adaln.py`（adaLN 组件）、`tests/test_dit_block.py`（DiTBlock）；上述模块分支覆盖率保持 100%。

## 4. 仓库结构

```text
video_generation/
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
│   ├── train_dit.json          # DiT training config
│   ├── model_dit_smoke.json    # 小模型（dim=64, 2 layers）smoke 配置
│   └── train_dit_smoke.json    # 4 步 smoke 训练配置
├── experiments/                # 每个实验一对同名 json + py（规范见 §6「实验规范」）
│   ├── exp_001_dit_custom_overfit_clip8_bs8_2k.json
│   └── exp_001_dit_custom_overfit_clip8_bs8_2k.py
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
│   ├── evaluate.py
│   └── tensorboard.sh          # 启动 TensorBoard 查看训练曲线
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
│   │   ├── attention_base.py   # AttentionBase（注意力共享底座）
│   │   ├── self_attention_fast.py
│   │   ├── cross_attention_fast.py
│   │   ├── rolling_cache.py    # RollingKVCache
│   │   ├── adaln.py            # adaLN 独立模块（modulate / AdaLN*）
│   │   ├── attention_guide.md  # self/cross attention 教学文档
│   │   ├── dit_block.py        # DiTBlock（adaLN-Zero 调制）
│   │   ├── dit.py              # DiT（patchify + blocks + unpatchify）
│   │   ├── dit_block_custom.py # DiTBlockCustom（3 分支 SDPA + 共享 FFN）+ 3D RoPE
│   │   ├── dit_custom.py       # DiTCustom（DiTBlockCustom + RoPE + unpatchify）
│   │   ├── adaln_custom.py     # AdalnCustom
│   │   ├── flow.py             # RectifiedFlow（插值 / velocity / MSE）
│   │   └── clip_image_encoder.py  # frozen CLIP 图像/文本（CLIPScore）
│   ├── data/
│   │   ├── dataset.py          # LatentDataset（memmap + text cache）
│   │   ├── text_cache.py       # TextCache（text_embeds/mask/index）
│   │   ├── latent_cache.py
│   │   ├── preprocess.py
│   │   └── captions.py
│   ├── proto/                  # generated protobuf (do not edit)
│   │   ├── vg_config_pb2.py
│   │   └── vg_config_pb2.pyi
│   ├── training/
│   │   ├── trainer.py          # BaseTrainer (template method)
│   │   ├── dit_trainer.py      # DiTTrainer（flow loss + EMA + checkpoint/resume）
│   │   ├── evaluator.py        # DiTEvaluator（flow loss + 采样 + CLIPScore）
│   │   └── ema.py
│   ├── sampling/
│   │   ├── euler.py
│   │   └── cfg.py
│   ├── config.py               # JSON -> proto validate -> dataclass
│   ├── config_proto.py         # JSON <-> proto conversion helpers
│   ├── config_types.py         # frozen dataclass configs
│   ├── factory.py              # build_* from config
│   ├── experiment.py           # 实验运行器（命名校验 + 装配训练 + experiment.json）
│   └── utils/
│       ├── video_io.py
│       ├── memmap_writer.py
│       ├── dtypes.py
│       ├── logging.py          # get_logger (loguru)
│       ├── metrics.py          # CsvMetricsLogger / TensorBoardMetricsLogger / CompositeMetricsLogger / psnr / ssim
│       ├── checkpoint.py       # TorchCheckpointStore
│       └── seed.py             # seed_everything
├── tests/                      # 326 个测试（python -m pytest tests/ -q）
│   ├── test_config*.py         # JSON/proto 配置校验、互转、生成一致性
│   ├── test_wan_vae.py / test_clip_text_encoder.py / test_latent_cache.py
│   ├── test_transformer_fast.py / test_rolling_cache.py   # 注意力模块
│   ├── test_adaln.py           # adaLN 独立模块
│   ├── test_dit_block.py       # DiTBlock（adaLN-Zero）
│   ├── test_shapes.py / test_flow.py   # DiT shape 契约 / flow matching
│   ├── test_sampling.py        # EulerSampler / CFG
│   ├── test_data.py            # TextCache / LatentDataset
│   ├── test_trainer.py         # DiTTrainer / EMA / evaluator / metrics
│   ├── fakes.py                # FakeMetricsLogger / FakeCheckpointStore
│   ├── test_pipeline.py / test_preprocess.py / ...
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

# 训练（默认 arch=dit；--arch dit_custom 使用 DiTCustom）
python scripts/train_dit.py --config configs/train_dit.json
# smoke（小模型 4 步，只取前 8 条样本，输出 outputs/smoke_dit/）
PYTHONPATH=. python scripts/train_dit.py --config configs/train_dit_smoke.json --max-items 8

# 实验（规范见 §6「实验规范」：每个实验 experiments/exp_NNN_*.json + .py，输出 outputs/exp_NNN_*/）
PYTHONPATH=. python experiments/exp_001_dit_custom_overfit_clip8_bs8_2k.py
# TensorBoard 查看训练曲线（所有训练入口都会写 output_dir/tensorboard）
scripts/tensorboard.sh                                         # 所有实验（--logdir outputs，端口 6006）
scripts/tensorboard.sh exp_001_dit_custom_overfit_clip8_bs8_2k  # 单个实验
scripts/tensorboard.sh all 6007                                # 指定端口
BIND_ALL=1 scripts/tensorboard.sh                              # 允许远程访问（--bind_all）

# 评估（默认读 output_dir/checkpoints 下最新 checkpoint；写 eval_report.json + eval_samples/*.mp4）
python scripts/evaluate.py --config configs/train_dit.json --classes 0,1
PYTHONPATH=. python scripts/evaluate.py --config configs/train_dit_smoke.json --classes 0,1 --steps 4 --loss-batches 1 --seed 0
# 实验评估（--arch 与训练时一致）
PYTHONPATH=. python scripts/evaluate.py --config experiments/exp_001_dit_custom_overfit_clip8_bs8_2k.json --arch dit_custom --classes 0 --steps 25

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

### 实验规范（强制）

1. **每个实验一对同名文件**，放在 `experiments/`：
   - `exp_<NNN>_<主要配置>.json`：训练配置（`TrainingConfig`，走 proto 校验）；
   - `exp_<NNN>_<主要配置>.py`：该实验入口（`ARCH` / `MAX_ITEMS` / `INDICES` 常量 + `vg.experiment.run_experiment(CONFIG, ...)`）。
2. **命名体现主要实验配置**：`exp_<三位序号>_<arch>_<任务/数据>_<关键超参>.json`，如
   `exp_001_dit_custom_overfit_clip8_bs8_2k`（架构 dit_custom、8-clip overfit、batch 8、2000 步）。
   序号从 `001` 递增、不复用；已完成的实验不修改 JSON，改配置就开新序号。
3. **输出目录**：`outputs/exp_<NNN>_<与文件名 stem 完全相同>/`，一个实验一个目录。
   `vg.experiment.run_experiment` 会强制校验 `output_dir == outputs/<config stem>`，不符合直接报错。
4. **训练曲线**：所有训练入口（`train_dit.py` / 实验脚本）同时写 `metrics.csv` 和 `tensorboard/`
   （tags：`loss` / `grad_norm` / `lr` / `step_time_s` / `peak_vram_mb`）。用启动脚本查看：
   - 所有实验：`scripts/tensorboard.sh`（等价 `tensorboard --logdir outputs --port 6006`，浏览器打开 http://localhost:6006）
   - 单个实验：`scripts/tensorboard.sh exp_<NNN>_<name>`（等价 `tensorboard --logdir outputs/exp_<NNN>_<name>/tensorboard`）
   - 换端口：`scripts/tensorboard.sh exp_<NNN>_<name> 6007`；远程访问：`BIND_ALL=1 scripts/tensorboard.sh`（`--bind_all`）。
5. **复现信息**：实验输出目录下的 `experiment.json` 记录 config 路径、`arch`、`max_items`、`indices`、
   steps/batch/seed 及训练结果摘要。
6. **常用产物**：`checkpoints/step_*.pt`、`metrics.csv`、`tensorboard/`、`experiment.json`；
   周期采样在 `samples/step_*/`，评估产物 `eval_report.json` / `eval_samples/*.mp4`。
7. **新实验流程**：复制 `exp_001_*` 的 json + py → 改序号与主要配置名 → json 里 `run_name` 和
   `output_dir` 都改成新文件名 stem → 在 py 里改 `ARCH` / `MAX_ITEMS` / `INDICES` 或超参 → 运行
   `PYTHONPATH=. python experiments/exp_<NNN>_<name>.py`。

## 7. 当前状态与下一步

- 状态：数据阶段已实现（train 3,275 / test 1,222）；frozen Wan2.1 VAE 适配器已接入（`vg/models/wan_vae.py`）；frozen CLIP ViT-B/32 文本编码器已接入（`vg/models/clip_text_encoder.py`）；离线 latent/text cache 已实现（`vg/data/latent_cache.py` + `scripts/cache_latents.py`）；注意力模块已实现（`AttentionBase` / `SelfAttentionFast` + `RollingKVCache` / `CrossAttentionFast`，见 3.2 节）；adaLN 独立模块（`vg/models/adaln.py`）与 `DiTBlock`（adaLN-Zero）已实现；DiT 整体（`vg/models/dit.py`）、flow matching（`vg/models/flow.py`）、dataset（`vg/data/dataset.py` + `text_cache.py`）、`DiTTrainer`、`DiTEvaluator`、Euler/CFG 采样与 `scripts/train_dit.py` / `scripts/evaluate.py` 已实现；smoke 配置（`configs/*_smoke.json`）已跑通。
- DiTCustom（`vg/models/dit_custom.py` + `dit_block_custom.py`：3 分支 SDPA + 共享 FFN + 3D RoPE + unpatchify）已通过 `--arch dit_custom` 接入训练/评估；实验运行器 `vg/experiment.py` + TensorBoard logger 已接入（见 §6「实验规范」）。
- 实测（RTX 5080 Laptop，真实 `model_dit.json` 45.2M 参数，B=16，bf16）：单步 ~0.12 s，peak VRAM ~5.9 GB（不 OOM）。DiT 全量 60k 步在 ~41k 步发散（grad_norm 尖峰），最佳 checkpoint 为 `outputs/dit_flow/checkpoints/step_40000.pt`。
- 实验：`exp_001_dit_custom_overfit_clip8_bs8_2k`（DiTCustom，28.7M 参数，B=8，2000 步，~0.12 s/step，peak VRAM 2.4 GB，输出 `outputs/exp_001_dit_custom_overfit_clip8_bs8_2k/`）：overfit loss 末段均值 0.165（DiT 对照 0.134），8-clip 重建 PSNR 13.20 / SSIM 0.387（DiT 对照 12.47 / 0.353），test flow loss 1.2704 / CLIPScore 0.2215。
- 下一步：DiTCustom 8 个不同类别 overfit 对照（新开 `exp_002_*`）；DiT 从 `step_40000` resume 排查发散；或 DiTCustom 全量训练。
- 见 `docs/plan.md` 的 checklist。

## 8. 参考

- `docs/design.md`：完整设计与公式。
- `docs/plan.md`：实现计划与验收标准。
- `docs/04-training.md`：超参、显存、排错。
