# 从零训练小型 Text-to-Video 模型：技术方案

> 日期：2026-12-05（2026-12-21 更新：VAE 改用 frozen Wan2.1 VAE；预处理与 latent/text cache 已实现）
> 硬件：单张 RTX 5080 Laptop GPU（16 GB VRAM）
> 目标：在单卡 16 GB 上训练一个 **160×120、10 Hz、5 秒（49 帧送入 VAE）** 的文本条件视频生成模型，用于学习 video generation 的完整链路。
> 状态：数据预处理与 latent/text cache 已实现；DiT + flow matching 待实现
>
> **2026-12-06 数据策略变更（用户决定）**：预处理改为源视频 320×240 → **resize 160×120**；5 秒窗口（10 Hz，50 帧）；**短于 5 秒的 clip 直接丢弃，不再 last-frame pad**。
>
> **2026-12-21 架构变更（用户决定）**：VAE 不再自训（下文第 5.2 节 tiny 3D VAE 的 loss / 训练细节已不再适用），改为 **frozen Wan2.1 VAE**（`vae/wan2.1/ckpt/Wan2.1_VAE.pth`，经 `vg/models/wan_vae.py` 的 `WanVaeAdapter` 接入，不改 `vae/wan2.1/` 源码）。Wan-VAE：3D causal，**spatial 8× / temporal 4×**，**16 latent channels**，126.9M 参数，bf16 autocast（权重 fp32 冻结）。帧数硬约束 **`T = 4k + 1`**（且 H、W 被 8 整除）；数据 50 帧编码前裁成 **49 帧**（丢弃最后一帧），得到 latent `[B, 16, 13, 15, 20]`（已按 Wan per-channel mean/std 标准化）。文本编码仍为 frozen CLIP ViT-B/32，且已离线缓存。下文保留的 128×128 / 8ch / tiny VAE 推导仅作历史对照；实际以 `configs/*.json`、`docs/01-data.md`、`docs/02-latent-cache.md` 为准。

---

## 1. Context（为什么做这件事）

你想学习 video generation，并且希望**从头训练**，而不是微调现成大模型。本机只有一张 RTX 5080 **Laptop** GPU（16 GB VRAM，130 W 功耗墙），这决定了我们不能复现 Sora / Wan / CogVideoX 级别的模型，但完全可以训练一个**小而完整**的模型，把下面每一层都亲手搭一遍：

- 数据如何从原始视频变成 `160×120 @ 10 Hz` 的 tensor；
- frozen Wan2.1 VAE 如何把视频压缩到 latent space，以及离线 latent/text cache 如何加速训练；
- DiT（Diffusion Transformer）如何用 flow matching 学习 latent 的生成分布；
- text conditioning 如何通过 cross-attention 注入；
- classifier-free guidance 如何控制生成；
- 采样、评估、可视化如何闭环。

**你在本轮对话中已经做出的四个决定：**

| 决策项 | 选择 |
|---|---|
| 数据集 | `MTEB/UCF101-51VA`（ModelScope，5.4 GB，6,837 个真实动作片段，51 类） |
| 第一版时长 | 5 秒（50 帧 @ 10 Hz） |
| 模型架构 | Latent diffusion：frozen Wan2.1 VAE + DiT + rectified flow |
| 条件方式 | Text-conditional（frozen CLIP text encoder） |

**成功标准（v1）：** 一条可复现的命令链能从原始数据训练出模型；给定文本 prompt，采样出 5 秒（49 帧 VAE 输出 / 50 帧源数据）、160×120、10 Hz 的小视频；生成结果能看出与 prompt 对应的大致动作（例如 `playing cello`、`basketball dunk`），画面偏软、细节有限，但运动与语义成立；整个过程有公式、shape 表和可视化文档。

---

## 2. 目标与非目标

### 2.1 Goals

1. 从 ModelScope 下载 `MTEB/UCF101-51VA`，预处理成统一的 `160×120 / 10 Hz / 50 帧` 数据集（已实现）。
2. 用 **frozen Wan2.1 VAE** 把 `49×120×160×3` 视频压缩到 `16×13×15×20` latent；离线缓存为 fp16 memmap（已实现）。
3. 从零训练一个 DiT，用 **rectified flow / flow matching** 在 latent space 上做生成。
4. 用 **frozen CLIP ViT-B/32** 的 text encoder 做 cross-attention conditioning；全部 prompts 离线编码缓存（已实现）。
5. 实现 Euler sampler + classifier-free guidance（CFG），输出可直接播放的 MP4。
6. 提供训练曲线、VAE reconstruction、采样样例和完整数学/可视化文档。
7. 所有关键 shape、显存、吞吐都有 benchmark 和记录，方便你在 16 GB 边界上继续实验。

### 2.2 Non-goals（v1 不做）

- 不追求 SOTA 画质；不追求 open-domain 文本理解。
- 不做音频生成、不做 >10 秒长视频、不做多卡/分布式。
- 不微调任何现成的 video diffusion 模型；**VAE 例外**：固定使用 frozen Wan2.1 VAE 权重（用户 2026-12-21 决定，DiT 仍 from scratch）。
- 不做 web demo、不做产品化 API。

### 2.3 Anti-goals（做了就算失败）

- 用现成的 video diffusion 权重微调，伪装成「从头训练」。
- 直接调用闭源视频生成 API 产出结果。
- 训练脚本无法复现、超参没有记录、shape 说不清楚。

---

## 3. 环境与约束

已实测的本机环境：

| 项目 | 值 | 对方案的影响 |
|---|---|---|
| GPU | NVIDIA GeForce RTX 5080 Laptop GPU | 16 GB VRAM 是主要瓶颈 |
| Compute capability | 12.0（`sm_120`，Blackwell） | 需要 PyTorch 2.7+ / CUDA 12.8+；当前版本满足 |
| VRAM | 16,303 MiB | batch size、模型宽度、gradient checkpointing 都要精打细算 |
| PyTorch | 2.13.0+cu130，`torch.cuda.is_available() == True` | bf16 autocast 可用；无需换环境 |
| Python | 3.12.13（`/home/dhu/miniconda3/envs/py312`） | — |
| RAM | 37 GB | 数据预处理、parquet 解码够用 |
| 磁盘 | `/shared_disk_e` 剩余约 244 GB | 5.4 GB 原始数据 + 约 17 GB 预处理数据 + checkpoints 足够 |
| ffmpeg | 8.0.1 | 视频解码/写 MP4 可用 |
| ModelScope | 可访问，`modelscope` SDK 1.40.3 已安装 | 数据和 CLIP 权重都从 ModelScope 下载 |
| HuggingFace | 可达但 API 较慢 | 不作为主数据源；ModelScope 优先 |

**核心约束：** 16 GB VRAM 下，160×120×50 帧**不能**用 pixel-space full-attention DiT 直接硬刚。必须先用 VAE 做空间/时间压缩，再在 latent space 上做 diffusion。这也是现代 video model 的标准做法（VAE + latent DiT），学习价值最高。

---

## 4. 数据方案

### 4.1 数据源选择

**主数据集：`MTEB/UCF101-51VA`（ModelScope）**

| 项目 | 值 |
|---|---|
| 下载大小 | 5.43 GB（10 个 parquet shards） |
| 片段数 | 6,837（4,893 train / 1,944 test） |
| 类别数 | 51（UCF101 中有音频的子集） |
| 字段 | `video`（视频 bytes）、`audio`、`label`（class label） |
| 源视频 | UCF101，约 320×240，25/30 fps，片段约 3–10 秒 |
| 许可 | 研究/学习用途；UCF101 原始数据集为学术用途，**不要再分发** |

**为什么选它：**

- 5.4 GB 下载轻，preprocess 快；
- 有类别 label，可以生成 text prompt；
- 真实动作视频，比 synthetic 更有「视频生成」的体感；
- 4,893 个 train clips 对 10M–30M 参数的小模型足够学出动作语义。

**备选/升级路径：**

| 数据集 | 大小 | 用途 |
|---|---|---|
| `MTEB/kinetics-400` | 16.7 GB，7,968 clips，400 类，片段本身 10s | 如果 10s 是硬需求，这是最干净的 10s 数据源 |
| `bjlfzs/UCF-101` | 39.5 GB，13,320 clips，101 类 | 如果 51 类子集训练效果饱和，升级到完整 UCF101 |
| `DiffSynth-Studio/example_video_dataset` | 33 MB，37 个 demo 视频 | 只用于 smoke test，不用于正式训练 |

> 注意：`Lnyinghua/UCF101`（12 GB）是抽好的 feature（`.npy`），不是原始视频，不能用于本方案。

### 4.2 预处理规格

目标格式：**160×120 分辨率，10 Hz 帧率，5 秒 = 50 帧**（源视频统一 320×240，按 4:3 等比缩放一半）。

| 步骤 | 具体做法 | 理由 |
|---|---|---|
| 解码 | 从 parquet 的 `video` bytes 解码为逐帧 RGB | 统一后续处理 |
| 重采样 | 按时间戳 `t = 0, 0.1, ..., 4.9s` 取帧；源 25/30 fps 时按 `floor(t × fps + 0.5)` 取最近帧 | 10 Hz 把 temporal token 数降低 2.5–3×，对动作语义损失很小 |
| 缩放 | 每帧 bicubic resize 到 160×120 | 源 320×240 与目标同为 4:3，不会拉伸 |
| 截取 | 选择 50 帧窗口；片段 ≥5s 时随机起点（固定 seed） | 训练样本长度统一 |
| 过滤 | **只保留 ≥5s 的片段；短于 5s 直接丢弃，不做 last-frame pad** | 避免重复帧污染训练目标 |
| 存储 | `uint8` memmap，shape `[N, 50, 120, 160, 3]`（channel-last），配 `labels.npy` 和 `meta.json` | 随机读取最快，无需每步解码 |
| 归一化 | 训练时转 float、`[-1, 1]` | diffusion 的标准输入范围 |

**存储估算：**

- 每 clip：`50 × 120 × 160 × 3 = 2,880,000 bytes ≈ 2.88 MB`
- 4,497 个 clip（train 3,275 + test 1,222）≈ **12.9 GB**（聚合数组）；per-clip `.npy` 再一份，约 12.9 GB；MP4 约 0.3 GB。
- VAE latent cache（已实现）：Wan2.1 VAE 4×8×8 → `[N, 16, 13, 15, 20]` fp16，train 408 MB + test 152 MB ≈ **0.56 GB**；文本 embedding `[358, 77, 512]` fp16 ≈ 28 MB。

**过滤策略：** UCF101 片段长度不均。train 有 3,275 个 ≥5s 的 clip，test 有 1,222 个；全部保留。短于 5s 的 train 1,618 个、test 722 个全部丢弃，不进入数据集。

### 4.3 Caption 方案（text-conditional 的关键）

UCF101-51VA 只有 51 个类别 label，没有自然语言 caption。第一版用**类别名 → 英文动作描述 → 多个 template** 的方式生成 caption：

- 为 51 个类别手工写 canonical English description，例如：
  - `ApplyEyeMakeup` → `applying eye makeup`
  - `BasketballDunk` → `a person dunking a basketball`
  - `PlayingCello` → `playing the cello`
- 每个类别生成 5–8 个模板句，例如：
  - `a video of a person {phrase}`
  - `someone is {phrase}`
  - `a close-up video showing {phrase}`
  - `the action of {phrase}`
- 训练时每个 clip 随机采一个 template；10% 概率替换成空 prompt（`""`），用于 CFG 的 unconditional branch。
- 已实现：所有 prompts（51 类 × 7 条 = 357 条）加空 prompt 共 358 条，提前过 frozen CLIP ViT-B/32 text tower，缓存 `text_embeds.npy [358, 77, 512]` fp16 + `text_mask.npy [358, 77]` uint8 + `text_index.json`（类名 → 行号，`unconditional_row = 357`）；训练时只做索引，不重复编码。

**必须写清楚的能力边界：** 这不是 open-ended text-to-video。模型学到的是「51 类动作 ↔ 文本 embedding」的对应关系，prompt 换同义句可以，但不会理解任意复杂句子。这是本数据集的限制，也是 v1 的合理范围。若之后要提升语言能力，可以换带 caption 的数据集（如 WebVid 子集）或引入更强的 text encoder。

### 4.4 数据流图

```mermaid
flowchart LR
    A[UCF101-51VA parquet] --> B[Decode video bytes]
    B --> C[Resample to 10 Hz]
    C --> D[Resize 160x120]
    D --> E[50-frame clip = 5 s]
    E --> F[uint8 memmap N x 50 x 120 x 160 x 3]
    F --> G[Crop to 49 frames, float -1..1]
    G --> H[Frozen Wan2.1 VAE encode]
    H --> I[latents N x 16 x 13 x 15 x 20 fp16]
    A --> J[Class labels]
    J --> K[Canonical description + templates]
    K --> L[Frozen CLIP ViT-B/32 text tower]
    L --> M[text_embeds 358 x 77 x 512 + mask + index]
```

上图的含义：视频走左侧的像素 → VAE latent 链路，label/caption 走右侧的 CLIP 文本 embedding 链路；两条链路都已离线缓存，DiT 训练时按 clip 的行号对齐读取，不再运行 VAE / CLIP。

---

## 5. 模型架构

### 5.1 总览

```mermaid
flowchart LR
    V[Video clip 160x120x49] --> VE[Frozen Wan2.1 VAE encoder]
    VE --> Z[Latent 16 x 13 x 15 x 20]
    Z --> DIT[DiT with rectified flow]
    T[Text prompt] --> TE[Frozen CLIP ViT-B/32 text tower]
    TE --> DIT
    DIT --> S[Euler sampler + CFG]
    S --> Z2[Sampled latent 16 x 13 x 15 x 20]
    Z2 --> VD[Frozen Wan2.1 VAE decoder]
    VD --> OUT[Generated video 49 frames, 160x120 at 10 Hz]
```

**两个阶段（VAE 已冻结，只训练 DiT）：**

1. **VAE 阶段**：使用 frozen Wan2.1 VAE 做 `video ↔ latent` 压缩（4×8×8，16 通道），离线 encode 落盘。
2. **DiT 阶段**：学习 latent 的生成分布，用 text 做条件。

### 5.2 VAE（已改为 frozen Wan2.1 VAE）

> **2026-12-21 起，本节实际使用 `WanVaeAdapter`（`vg/models/wan_vae.py`）包装的 frozen Wan2.1 VAE**：3D causal，spatial 8× / temporal 4×，16 latent channels，126.9M 参数，bf16 autocast。接口契约：`video float [B,3,T,H,W] ∈ [-1,1]`，`T = 4k+1`、`H % 8 == 0`、`W % 8 == 0` → `latent float [B,16,(T-1)//4+1,H/8,W/8]`（已按 Wan mean/std 标准化）；`decode` 反向并 clamp 到 `[-1,1]`。数据 50 帧 → 裁成 49 帧 → latent `[B,16,13,15,20]`。实测 160×120/49 帧：PSNR ≈ 34.9 dB，encode+decode peak VRAM ≈ 0.92 GB，bf16 单条 encode ≈ 0.18 s / decode ≈ 0.26 s。
> 下文 5.2.1–5.2.4 为原自训 tiny 3D VAE 方案，仅作历史对照保留，**不再实现、不参与训练**。

#### 5.2.1 结构（历史：tiny 3D VAE，已废弃）

- Encoder：`Conv3d(3→64)` → 3 个 down stage（每 stage 2 个 `ResBlock3D` + downsample）→ mid block → `Conv3d` 输出 mean / logvar。
- Decoder：对称结构，使用 nearest-neighbor + `Conv3d` 上采样，避免 checkerboard artifact。
- Normalization：`GroupNorm`（8 groups）+ `SiLU`。
- Temporal padding：`Conv3d` 使用 causal padding（时间维只在左侧 pad），为将来 autoregressive extension 留接口。
- Latent channels：**8**（mean 8 + logvar 8；采样时 reparameterize）。
- Base channels：**64**（如果 VRAM 不够，降级到 48 或 32）。
- 参数量：约 12–18M。

#### 5.2.2 Shape 流

> **2026-12-06 变更后的重算：** 160×120 输入经 spatial 8×、temporal 2× 压缩后 latent 为 `[B, 8, 25, 15, 20]`。15 不能被 2 整除，DiT 若继续用 2×2 patch，需要把 latent height pad 到 16，或改用 1×1 patch。下表仍保留 128×128 时期的原始推导，作为对照。

| 阶段 | Tensor shape |
|---|---|
| Input video | `[B, 3, 50, 128, 128]` |
| Stem conv | `[B, 64, 50, 128, 128]` |
| Down block 1（spatial ÷2，temporal ÷1） | `[B, 64, 50, 64, 64]` |
| Down block 2（spatial ÷2，temporal ÷2） | `[B, 128, 25, 32, 32]` |
| Down block 3（spatial ÷2，temporal ÷1） | `[B, 256, 25, 16, 16]` |
| Latent `z` | `[B, 8, 25, 16, 16]` |
| Reconstruction | `[B, 3, 50, 128, 128]` |

**压缩比：** 空间 8×8，时间 2×，通道 3→8。原始每 clip `3×50×128×128 = 2,457,600` 个值，latent 只有 `8×25×16×16 = 51,200` 个值，约 **48× 压缩**。

#### 5.2.3 Loss

$$
\mathcal{L}_{\text{VAE}}
=
\underbrace{\mathbb{E}_{x}\left\|x-\hat{x}\right\|_1}_{\text{reconstruction}}
+
\lambda_p \underbrace{\mathcal{L}_{\text{LPIPS}}(x,\hat{x})}_{\text{perceptual}}
+
\beta \underbrace{D_{\mathrm{KL}}\!\left(q_\phi(z\mid x)\,\|\,p(z)\right)}_{\text{latent regularization}}
$$

| 符号 | 含义 | 形状 / 取值 |
|---|---|---|
| $x$ | 真实视频 clip | `[B, 3, 50, 128, 128]`，取值 `[-1, 1]` |
| $\hat{x}$ | VAE reconstruction | 同上 |
| $z$ | latent | `[B, 8, 25, 16, 16]` |
| $q_\phi(z\mid x)$ | encoder 输出的 diagonal Gaussian | mean / logvar 各 `[B, 8, 25, 16, 16]` |
| $p(z)$ | 标准正态先验 | $\mathcal{N}(0, I)$ |
| $\lambda_p$ | perceptual loss 权重 | 0.1–0.5（默认 0.2） |
| $\beta$ | KL 权重 | $10^{-6}$ 到 $10^{-5}$（默认 $10^{-6}$，避免 posterior collapse） |

**LPIPS 说明：** 用 torchvision 的 VGG16 预训练特征计算 perceptual loss 属于「loss 用 pretrained feature」，不是「模型权重用 pretrained video model」，不违反 from-scratch。若 torchvision 权重下载失败，回退为 VGG feature 的 L1 loss（不加 LPIPS 的 learned linear 层）。

**训练细节：**

- 训练时随机裁 **32 帧**（3.2 秒）的窗口，降低 VRAM；推理/缓存时对完整 50 帧编码（conv3d 支持任意长度）。
- bf16 autocast；每 2 个 ResBlock 做 gradient checkpointing。
- batch size 4–8（从 4 起步，benchmark 后调整）。
- 目标：20k–30k steps；每 1k steps 保存 reconstruction grid。

#### 5.2.4 Latent normalization

训练完 VAE 后，用 train set 统计 latent 的 per-channel mean / std，把 latent 标准化到均值 0、方差 1，再喂给 DiT。这一步对 flow matching 的稳定性很重要，不要省。

### 5.3 DiT（Diffusion Transformer）

#### 5.3.1 Patchify 与 token 数

- 当前输入 latent（frozen Wan2.1 VAE，160×120、T=49）：`[B, 16, 13, 15, 20]`。
- Patch 方案 A：temporal `1`，spatial `2×2`，latent height pad 15→16 → token 网格 `13 × 8 × 10 = 1,040` tokens；patch 维度 `16 × 2 × 2 = 64` → `64 → 384`。
- Patch 方案 B：temporal `1`，spatial `1×1` → `13 × 15 × 20 = 3,900` tokens（显存代价大）。
- 下文保留 128×128 时期 `[B, 8, 25, 16, 16]` → `1,600` tokens 的推导作为对照。
- 线性投影：`32 → 384`（旧）/ `64 → 384`（Wan-VAE latent）；
- 参数量约 **30M**。

#### 5.3.2 Transformer block

每个 block：

1. `LayerNorm` → AdaLN modulation（来自 timestep embedding）→ **self-attention**（6 heads，head dim 64）→ residual；
2. `LayerNorm` → **cross-attention**（Q 来自 video tokens，K/V 来自 text tokens `[B, 77, 384]`）→ residual；
3. `LayerNorm` → AdaLN → **MLP**（hidden 4× = 1536，GELU）→ residual。

AdaLN-Zero：每个 block 用 timestep embedding 生成 9 组 `scale/shift/gate` 参数；gate 初始化为 0，训练更稳。

```mermaid
flowchart TB
    X[Video tokens 1600 x 384] --> LN1[LayerNorm + AdaLN t]
    LN1 --> SA[Self-attention 6 heads]
    SA --> R1[Residual add]
    R1 --> LN2[LayerNorm]
    LN2 --> CA[Cross-attention to text 77 x 384]
    CA --> R2[Residual add]
    R2 --> LN3[LayerNorm + AdaLN t]
    LN3 --> MLP[MLP 4x]
    MLP --> R3[Residual add]
```

#### 5.3.3 Positional embedding

使用 **factorized learned positional embedding**：

- temporal：`25` 个位置，learned `[25, 384]`；
- spatial：`64` 个位置（8×8），learned `[64, 384]`；
- 相加后 broadcast 到 `[B, 1600, 384]`。

将来扩展到 10 秒（50 个 latent frames）时，对 temporal embedding 做插值即可，不必改模型结构。备选方案是 3D RoPE（更优雅、外推更好），但 v1 用 learned embedding 更简单、更直观。

#### 5.3.4 Text encoder

- **Frozen CLIP ViT-B/32**（ModelScope `openai-mirror/clip-vit-base-patch32`，已下载到 `ckpt/clip-vit-base-patch32`）。
- 实现：`ClipTextEncoder`（`vg/models/clip_text_encoder.py`），只加载 text tower（`CLIPTextModel`，63M 参数，冻结），输出 `EncodedText(embeddings [N, 77, 512], attention_mask [N, 77])`。
- Text hidden states：`[B, 77, 512]`；用 linear 投影到 `384`，作为 cross-attention 的 K/V。
- 保留 attention mask，屏蔽 padding tokens（缓存中为 `text_mask.npy`）。
- Text dropout：训练时 10% 换成空 prompt 的 embedding（缓存第 357 行），供 CFG 使用。
- 不训练 CLIP；训练结束后它也用于 CLIPScore 评估（image encoder）。
- 离线缓存：358 条 prompts（51×7 + 空串）→ `text_embeds.npy [358,77,512]` fp16 + `text_mask.npy` + `text_index.json`。

#### 5.3.5 Shape 流

| 阶段 | Shape（160×120 / Wan-VAE 实际） | 对照（旧 128×128 / tiny VAE） |
|---|---|---|
| Latent | `[B, 16, 13, 15, 20]` | `[B, 8, 25, 16, 16]` |
| Patchify | `[B, 1,040, 64]`（2×2 patch，H pad 15→16） | `[B, 1,600, 32]` |
| Input projection | `[B, 1,040, 384]` | `[B, 1,600, 384]` |
| Text hidden（CLIP） | `[B, 77, 512]` | 同左 |
| Text projection | `[B, 77, 384]` | 同左 |
| DiT output | `[B, 1,040, 64]` | `[B, 1,600, 32]` |
| Unpatchify | `[B, 16, 13, 15, 20]` | `[B, 8, 25, 16, 16]` |

#### 5.3.6 Flow matching（rectified flow）

**训练目标：**

$$
x_t = (1-t)\,x_0 + t\,x_1,
\qquad x_0 \sim \mathcal{N}(0, I),
\qquad x_1 = \mathcal{E}(v)
$$

$$
v^\star = x_1 - x_0
$$

$$
\mathcal{L}_{\text{FM}}
=
\mathbb{E}_{x_0,\,x_1,\,t,\,c}
\left[
\left\|v_\theta(x_t, t, c) - v^\star\right\|_2^2
\right]
$$

| 符号 | 含义 | 形状 / 取值 |
|---|---|---|
| $v$ | 真实视频 clip | `[B, 3, 49, 120, 160]`（50 帧源数据裁掉最后一帧） |
| $\mathcal{E}(v)$ | frozen Wan2.1 VAE encoder（已含 mean/std 标准化） | `[B, 16, 13, 15, 20]` |
| $x_1$ | 数据 latent | 同上 |
| $x_0$ | 噪声 latent | 同上，$\mathcal{N}(0,I)$ |
| $t$ | 时间步 | $t \sim \mathcal{U}[0,1]$（可换 logit-normal） |
| $x_t$ | 插值 latent | 同上 |
| $v^\star$ | 目标 velocity | 同上 |
| $c$ | 文本条件 | CLIP embedding 或空 prompt |
| $v_\theta$ | DiT 预测的 velocity | 同上 |

**采样（Euler ODE）：**

$$
x_{t+\Delta t} = x_t + \Delta t \cdot v_\theta(x_t, t, c)
$$

从 $t=0$ 积分到 $t=1$，25–50 步即可。相比 DDPM 的 1000 步，flow matching 的路径更直、采样更快，也是 SD3 / Flux / Wan 等现代模型的做法。

**Classifier-free guidance：**

$$
\tilde{v}_\theta(x_t,t,c)
=
v_\theta(x_t,t,\varnothing)
+
s\left(v_\theta(x_t,t,c) - v_\theta(x_t,t,\varnothing)\right)
$$

| 符号 | 含义 | 取值 |
|---|---|---|
| $\varnothing$ | 空 prompt embedding | `""` 的 CLIP embedding |
| $s$ | guidance scale | 3–5（默认 4） |
| $\tilde{v}_\theta$ | guided velocity | 用于 Euler 更新 |

**注意：** 采样时把 cond / uncond 拼成一个 batch 做 forward，再按上式组合，避免两次串行前向。

#### 5.3.7 复杂度与显存估算

| 项目 | 估计 |
|---|---|
| DiT 参数量 | ~30M |
| Tokens / sample | 1,040（1×2×2 patch，H pad 15→16） |
| Forward FLOPs / sample | ~140 GFLOPs（粗估，含 attention 与 MLP） |
| Training FLOPs / sample | ~3× forward |
| Batch 16 每 step | ~6.7 TFLOPs |
| 实测步时（估计） | 0.2–0.4 s/step（取决于功耗墙、编译、显存带宽） |
| 100k steps 训练时间 | 约 6–11 小时 |
| 显存（batch 16，bf16） | 约 10–15 GB（需 benchmark 确认） |

> 这些是**数量级估计**，不是承诺。实现第一步就是跑 `bench.py` 实测，再决定 batch 和 batch accumulation。

---

## 6. 训练方案

### 6.1 阶段划分

```mermaid
flowchart LR
    S0[Stage 0: env, deps, VRAM benchmark] --> S1[Stage 1: data download and preprocessing]
    S1 --> S2[Stage 2: frozen Wan2.1 VAE + CLIP text encoder]
    S2 --> S3[Stage 3: cache latents and text embeddings]
    S3 --> S4[Stage 4: DiT overfit test on 8 clips]
    S4 --> S5[Stage 5: full DiT training]
    S5 --> S6[Stage 6: sampling, evaluation, docs]
```

**每个阶段的 gate（不通过不进入下一阶段）：**

| Stage | 交付物 | 通过条件 | 状态 |
|---|---|---|---|
| 0 | 项目骨架、依赖、`bench.py` | 能跑一个 VAE/DiT step，打印 peak VRAM 和 step time | 部分（无 `bench.py`） |
| 1 | `train.npy`、`test.npy`、captions、数据统计 | 样本可视化正常；≥3,500 个 train clips | ✅ 完成（train 3,275 / test 1,222） |
| 2 | frozen Wan2.1 VAE（`WanVaeAdapter`）+ frozen CLIP 文本塔（`ClipTextEncoder`） | 160×120/49 帧 encode→decode PSNR ≥ 24 dB（实测 34.9 dB） | ✅ 完成 |
| 3 | latent/text cache + 统计 | latent 无 NaN；输出 shape `[N,16,13,15,20]`；text `[358,77,512]` | ✅ 完成 |
| 4 | overfit 8 clips 的 DiT | 训练 loss 明显下降；采样能重建这 8 个 clip 的大致运动 | 待做 |
| 5 | 完整 DiT checkpoint + samples | 验证 loss 稳定；每类 prompt 能生成对应动作 | 待做 |
| 6 | 评估报告、文档、样例 MP4 | 所有命令可复现 | 待做 |

### 6.2 超参数（初始值，后续按 benchmark 调整）

| 超参数 | VAE（已冻结，不训练） | DiT |
|---|---|---|
| Optimizer | — | AdamW |
| Learning rate | — | 3e-4 |
| Betas | — | (0.9, 0.95) |
| Weight decay | — | 0.01 |
| Batch size | — | 16（可从 8 试） |
| Steps | — | 60k–120k |
| Warmup | — | 2k |
| LR schedule | — | cosine |
| Grad clip | — | 1.0 |
| Precision | bf16 autocast（冻结推理） | bf16 autocast |
| EMA | 不需要 | decay 0.9999 |
| Checkpoint | — | 每 5k steps |
| Sample grid | — | 每 5k steps |

**VAE 缓存输入：** 完整 49 帧 clip（batch 8，fp16 latent 落盘）。
**DiT 训练输入：** 缓存的标准化 latent `[B, 16, 13, 15, 20]`（fp16 memmap）+ 按 `text_index.json` 索引的 CLIP text embedding `[B, 77, 512]` + mask `[B, 77]`（10% 换成空 prompt 行 357）。

### 6.3 显存降级阶梯（按顺序尝试）

> 2026-12-21 起 VAE 为 frozen 且离线缓存，显存压力只在 DiT（和缓存阶段的 VAE encode，实测 bs=8 peak ≈ 2.9 GB、bs=16 ≈ 5.3 GB）。

1. 降 DiT batch size：16 → 8 → 4 → 2。
2. 打开 gradient checkpointing（逐 DiT block）。
3. DiT 宽度：384 → 320；block 数 12 → 10。
4. 打开/关闭 `torch.compile`（编译时间换运行速度，先 benchmark 再决定）。
5. 缓存阶段若 VAE encode OOM：降 `latent_cache.json` 的 `batch_size` 8 → 4 → 2。
6. 若仍 OOM：DiT patch 改为 1×1（tokens 3,900）不可取；改用 temporal/spatial 分摊 attention 或进一步降宽度。

### 6.4 时间预算（粗略）

| 阶段 | GPU 时间 |
|---|---|
| 下载 + 预处理 | 1–3 小时（取决于网络和磁盘） |
| VAE 训练 + recon 评估 | 0（用 frozen Wan2.1 VAE，实测 PSNR 34.9 dB） |
| Latent + text cache | ~32 分钟（实测 train 24 分钟 + test 8 分钟，4,497 clips） |
| DiT overfit test | < 1 小时 |
| DiT 完整训练 | 6–15 小时 |
| 采样 + 评估 + 文档 | 1–2 小时 |
| **合计** | **约 1 天 GPU 时间（不含数据下载）** |

### 6.5 监控与早停信号

- 记录：total loss、reconstruction loss、KL、grad norm、LR、step time、peak VRAM。
- VAE：recon grid 每 1k steps；若 recon 长期模糊/发灰，检查 LPIPS 权重、latent 通道数、KL 是否过大。
- DiT：每 5k steps 用固定 prompt 采样 4 个视频；若 loss 正常但样本全是噪声，检查 latent normalization、timestep 编码、CFG。
- 文本条件失效的信号：换 prompt 后样本几乎不变，或 CFG 增大后只变清晰不变语义。此时先确认 caption 缓存对齐，再考虑增大 text dropout / 调整 CFG。

### 6.6 可复现性

- 所有随机源固定 seed（Python / NumPy / PyTorch / CUDA）。
- 每次 run 保存 `config.json`、`git` 状态（若启用了 git）、数据统计 JSON。
- 训练日志写 `outputs/{run_name}/`，包含 `metrics.csv`、`samples/`、`checkpoints/`。
- **不主动 commit / push**；除非你明确要求。

---

## 7. 评估与可视化

### 7.1 VAE（frozen Wan2.1 VAE）

- **定量：** frame-wise PSNR、SSIM（在 test split 上）；实测单 clip（160×120、49 帧）PSNR ≈ 34.9 dB。
- **定性：** reconstruction grid（原视频 vs 重建视频逐帧对比），以及 MP4 并排播放。
- **通过线：** PSNR ≥ 24 dB（参考门槛），肉眼能认出动作；VAE 冻结不再训练。

### 7.2 DiT

- **定性（主要）：** 固定每个类别的 canonical prompt，生成 4 个样本；保存 MP4 和帧网格；人工检查「动作是否对应 prompt」「运动是否连续」「有没有严重 flicker」。
- **CLIPScore：** 用 frozen CLIP image encoder 计算生成帧与 prompt 的 cosine similarity；作为轻量定量指标。
- **FVD（可选）：** 需要 pretrained I3D 特征；如果权重下载顺利再加，不作为 v1 的硬指标。
- **文本控制测试：** 固定 seed，只换 prompt，观察生成是否随 prompt 改变；再固定 prompt、换 seed，观察多样性。

### 7.3 通过标准（v1 acceptance）

1. VAE test PSNR ≥ 24 dB。
2. 8-clip overfit：DiT 能重建这 8 个 clip 的大致运动。
3. 完整训练后，每个类别的 canonical prompt 至少能生成一个「动作可辨认」的 5 秒视频（人工判断）。
4. 所有脚本在干净环境里按 README 顺序可以跑通。
5. 文档包含公式、shape 表、训练曲线和样例。

---

## 8. 工程结构

```text
video_generation/
├── AGENTS.md                       # 项目级 agent 指令与编码原则
├── README.md                       # 安装、数据下载、训练、采样命令
├── docs/
│   ├── design.md                   # 本设计文档
│   ├── plan.md                     # 实现计划与验收
│   ├── 01-data.md                  # 数据格式、预处理、统计
│   ├── 02-latent-cache.md          # Wan2.1 VAE + CLIP text cache、shape、统计
│   ├── 03-diffusion.md             # flow matching、DiT、CFG、采样
│   ├── 04-training.md              # 超参、显存、日志、故障排查
│   └── 05-results.md               # 训练曲线、样例、评估
├── proto/
│   └── vg_config.proto         # config schema（data / latent cache / model / training）
├── configs/
│   ├── data_ucf101_51va.json
│   ├── wan_vae.json
│   ├── latent_cache.json
│   ├── model_dit.json              # DiT model config
│   └── train_dit.json              # DiT training config
├── scripts/                        # thin CLI: parse -> build -> run
│   ├── download_dataset.py
│   ├── preprocess.py
│   ├── export_clips.py
│   ├── cache_latents.py
│   ├── gen_proto.py                # regenerate protobuf .py/.pyi
│   ├── gen_configs.py              # generate configs/*.json from proto
│   ├── bench.py
│   ├── train_dit.py
│   ├── sample.py
│   └── evaluate.py
├── vg/
│   ├── interfaces/                 # Protocol / ABC only, zero implementation
│   │   ├── data.py                 # ClipDataset / LatentDataset
│   │   ├── logger.py               # MetricsLogger
│   │   ├── checkpoint.py           # CheckpointStore
│   │   ├── sampler.py              # Sampler
│   │   └── text_encoder.py         # TextEncoder
│   ├── models/                     # implementations
│   │   ├── wan_vae.py              # WanVaeAdapter (frozen Wan2.1 VAE)
│   │   ├── clip_text_encoder.py    # ClipTextEncoder (frozen CLIP text tower)
│   │   ├── dit.py
│   │   └── flow.py                 # flow matching loss / sampler
│   ├── data/
│   │   ├── latent_cache.py         # offline latent + text cache
│   │   ├── dataset.py              # memmap dataset、caption 采样
│   │   ├── preprocess.py           # 解码、10 Hz 采样、resize
│   │   └── captions.py             # 51 类描述 + templates
│   ├── training/
│   │   ├── trainer.py              # BaseTrainer (template method)
│   │   ├── dit_trainer.py
│   │   └── ema.py
│   ├── sampling/
│   │   ├── euler.py                # Euler ODE
│   │   └── cfg.py                  # classifier-free guidance
│   ├── proto/                      # generated protobuf (do not edit)
│   │   ├── vg_config_pb2.py
│   │   └── vg_config_pb2.pyi
│   ├── config.py                   # JSON -> proto validate -> dataclass
│   ├── config_types.py             # frozen dataclass configs
│   ├── factory.py                  # build_* from config
│   └── utils/
│       ├── video_io.py             # 读写 MP4 / 网格
│       ├── memmap_writer.py        # generic .npy memmap writer
│       ├── dtypes.py               # dtype name -> torch.dtype
│       ├── logging.py
│       ├── checkpoint.py
│       └── seed.py
├── tests/
│   ├── test_shapes.py              # VAE / DiT / patchify / unpatchify
│   ├── test_flow.py                # 插值、velocity target、Euler
│   └── test_data.py                # memmap、label、caption 覆盖
├── data/                           # gitignore
└── outputs/                        # gitignore
```

**架构约束：** `interfaces/` 只放 `Protocol` / `ABC`，不写实现；实现 import interfaces，反向不成立；依赖通过构造函数注入；构造统一走 `factory.py`；CLI 只做 `parse → build → run`。详见 `AGENTS.md` 第 2 节。

**依赖（在现有环境上新增）：**

- `pyarrow`（读 parquet）
- `av`（PyAV，视频解码/编码）
- `tensorboard`（训练曲线）
- `datasets`（可选；若 parquet 的 HF `Video` feature 需要它来解码）
- JSON 标准库 + `protobuf`（配置 schema 校验）
- CLIP 权重：`modelscope.hub.snapshot_download("openai-mirror/clip-vit-base-patch32")`（已下载到 `ckpt/clip-vit-base-patch32`，`ckpt/` 已 gitignore）
- Wan2.1 VAE 权重：`vae/wan2.1/ckpt/Wan2.1_VAE.pth`（已有，不改 `vae/wan2.1/` 源码）
- LPIPS：VAE 已冻结，不再需要 LPIPS

---

## 9. 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| **文本条件太弱**：51 类模板句信息量低，模型可能忽略 prompt | 生成不可控，CFG 无效 | 每类 5–8 个模板；10% prompt dropout；用 CLIPScore 和换 prompt 测试监控；必要时改为 class embedding + text embedding 混合 |
| **VAE 重建质量** | 生成上限被 frozen Wan2.1 VAE 锁死 | 实测 PSNR 34.9 dB，已满足；无需训练 |
| **Wan2.1 VAE 帧数不满足 `4k+1`** | 原生 encoder 静默丢帧 | `WanVaeAdapter` 强制校验 `T % 4 == 1`、`H/W % 8 == 0`，不满足抛 `ValueError`；数据 50 帧裁成 49 帧 |
| **缓存 encode 阶段 OOM** | 无法生成缓存 | `latent_cache.json` 的 `batch_size` 8→4→2（实测 bs=8 peak ≈ 2.9 GB） |
| **DiT 采样全是噪声** | 训练失败 | 先 overfit 8 clips；检查 latent normalization、timestep embedding、flow 方向（`x1 - x0` 的符号）、EMA |
| **UCF101-51VA 中 ≥5s 的片段太少** | 数据量不足 | 先统计；短片段 last-frame pad 并标记；或升级到完整 UCF101（39.5 GB） |
| **parquet 里的 video 解码路径不确定** | 预处理卡住 | 用 `pyarrow` 检查 schema；必要时用 `datasets` + `av` 逐条解码；先下载 1 个 shard 做 smoke test |
| **ModelScope 下载慢** | 等待 | 用 SDK 断点续传；10 个 shard 可并行；失败可重试 |
| **LPIPS / CLIP 权重下载失败** | 训练/评估受阻 | LPIPS 回退为 VGG feature L1；CLIP 权重可从 ModelScope 或 HF 镜像重试 |
| **bf16 数值不稳定** | loss NaN | VAE 关键层用 fp32；grad clip；降低 lr；检查 KL 项 |
| **10 秒扩展时 token 翻倍** | 显存/时间不够 | v1 只做 5s；10s 用 temporal stride 4 的 latent 或 factorized attention；或改为 5s 自回归续帧 |

---

## 10. 里程碑

| 里程碑 | 内容 | 交付物 |
|---|---|---|
| M0 | 项目骨架、依赖安装、`bench.py` | 可运行的单步 benchmark 报告（待补 DiT bench） |
| M1 | 数据下载 + 预处理 + 统计 | `train.npy`、`test.npy`、`captions.json`、数据报告 ✅ |
| M2 | frozen Wan2.1 VAE 适配 + frozen CLIP 文本编码器 | `WanVaeAdapter`、`ClipTextEncoder`、单 clip PSNR 34.9 dB ✅ |
| M3 | Latent + text cache + 统计 | `latents_{train,test}.npy`、`text_embeds.npy`、`text_mask.npy`、`text_index.json` ✅ |
| M4 | DiT overfit 8 clips | overfit 曲线、8 个重建样本 |
| M5 | DiT 完整训练 | 最终 checkpoint、每类样例 MP4 |
| M6 | 评估、文档、README | `docs/04-training.md`、`docs/05-results.md`、可复现命令 |

---

## 11. 验证方案（端到端）

### 11.1 单元/形状测试

```bash
pytest tests/ -q
```

覆盖（当前已实现 128 个测试）：

- `WanVaeAdapter`：合法 `T=4k+1` shape、T=50 被拒绝、H/W 非 8 倍数被拒绝、decode clamp、真实权重 160×120/49 帧 round-trip；
- `ClipTextEncoder`：输出 `[N,77,512]` + mask、空串 2 tokens、长 prompt 截断、空列表/非 str 拒绝；
- `LatentCachePipeline`：latent/text/meta 输出 shape 与 dtype、与直接 VAE encode 数值一致、tail batch、缺文件/帧数不足报错；
- `MemmapArrayWriter`：fp16/uint8 round-trip、compact、错误 shape/dtype 拒绝；
- 配置：`proto/vg_config.proto` 生成 `vg/proto/vg_config_pb2.{py,pyi}`；`configs/*.json` 由 `scripts/gen_configs.py` 生成并与 proto builder 一致；JSON ↔ proto 互转 round-trip；未知字段/重复 key/非法枚举被拒绝；
- 待补：patchify / unpatchify round-trip、flow matching 边界（`t=0` / `t=1`）、Euler sampler shape、memmap dataset batch。

### 11.2 Smoke test

1. 下载 1 个 parquet shard，解码 10 个 clip，跑通 preprocess；检查 50 帧、160×120、10 Hz 的时间戳（已通过全量预处理验证）。
2. 用 `WanVaeAdapter` 在真实 clip 上 encode→decode，PSNR 34.9 dB（已通过）。
3. DiT 在 8 个 clip 的 latent 上过拟合 2k steps；采样应能大致重建这 8 个 clip（待做）。

### 11.3 完整验证

```bash
# 先 pip install -e .，或每条命令前加 PYTHONPATH=.
python scripts/download_dataset.py --config configs/data_ucf101_51va.json
python scripts/preprocess.py --config configs/data_ucf101_51va.json
python scripts/cache_latents.py --config configs/latent_cache.json
python scripts/bench.py --config configs/model_dit.json
python scripts/train_dit.py --config configs/train_dit.json
python scripts/sample.py --config configs/train_dit.json --prompt "a person playing the cello" --seed 0
python scripts/evaluate.py --config configs/train_dit.json
```

**预期输出：**

- `data/latents/ucf101_51va/`：`latents_{train,test}.npy` fp16 `[N,16,13,15,20]`、`text_embeds.npy` `[358,77,512]`、`text_mask.npy`、`text_index.json`、`cache_meta.json`（已生成并验证）；
- `outputs/dit_*/samples/step_*/prompt_*.mp4`：5 秒（49 帧）、160×120、10 Hz 的生成视频；
- `outputs/dit_*/metrics.csv`：loss、grad norm、step time；
- `docs/05-results.md`：训练曲线、样例、CLIPScore 表。

### 11.4 性能验证

- `bench.py` 输出每个配置的 peak VRAM 与 step time；
- 训练脚本启动时打印 batch、tokens、参数量、预计 step 时间；
- 若 OOM，按 6.3 的降级阶梯自动或手动调整，并记录在 `docs/04-training.md`。

---

## 12. 未来扩展（v2+，不在本次范围）

1. **10 秒生成**：用 temporal stride 4 的 VAE latent（50 帧→13 帧）或 factorized attention；或训练 5s 模型后做自回归续帧。
2. **更大数据**：完整 UCF101（13,320 clips）或 Kinetics 子集（10s clips）。
3. **更好的文本条件**：换 T5-small / T5-base，或用更多自然语言 caption；引入 caption augmentation。
4. **更好的 VAE**：增大 base channels、加 3D discriminator、用 LPIPS + GAN loss；或尝试 2D + temporal attention。
5. **更强的 DiT**：3D RoPE、MMDiT-style joint attention、更大宽度/深度。
6. **评估**：FVD（I3D）、temporal consistency 指标、用户研究。
7. **工程**：`torch.compile`、FlashAttention、bf16→fp8（如果 sm_120 支持稳定）。

---

## 13. 关键决策记录

| 决策 | 选择 | 理由 |
|---|---|---|
| 数据源 | `MTEB/UCF101-51VA` | 5.4 GB、6,837 clips、51 类、真实动作；比 39.5 GB 全量 UCF101 轻，比 33 MB demo 有训练价值 |
| 时长 | 5s（50 帧 @10 Hz，VAE 输入 49 帧） | latent `[16,13,15,20]`；2×2 patch 1,040 tokens，16 GB 可训；10s 留作扩展 |
| 架构 | frozen Wan2.1 VAE + latent DiT + rectified flow（2026-12-21 更新） | 16 GB 下唯一现实的多帧方案；VAE 直接复用预训练 Wan2.1 权重，省掉 VAE 训练；DiT 仍 from scratch |
| VAE | frozen Wan2.1 VAE（4×8×8，16ch，126.9M），`WanVaeAdapter` 加载 | 不改 `vae/wan2.1/`；`T = 4k+1` 硬约束；数据 50 帧 → 49 帧 → latent `[N,16,13,15,20]`；PSNR 34.9 dB |
| 缓存 | 离线 latent + CLIP text cache（fp16 memmap） | 训练循环不再跑 VAE/CLIP；4,497 clips ≈ 0.56 GB，358 prompts ≈ 28 MB |
| 条件 | Text-conditional，frozen CLIP ViT-B/32 text tower（63M，冻结） | 你的选择；CLIP 同时用于评估；UCF101 无 caption，因此用 class template 生成 |
| Latent channels | 16（Wan2.1 VAE 固定） | 由预训练 VAE 决定；已含 per-channel mean/std 标准化 |
| DiT 宽度/深度 | d=384，12 blocks，6 heads | ~30M 参数；16 GB 可训；patch 改为 1×2×2 → 1,040 tokens（H pad 15→16，待 bench 确认） |
| 时间压缩 | VAE temporal stride 4（Wan2.1 固定） | 49 帧→13 帧；Wan 原生设置，与预训练 VAE 一致 |
| 采样 | Euler + CFG，25–50 steps | 简单、快、与现代 flow matching 一致 |
| 评估 | PSNR/SSIM + CLIPScore + 人工 | 轻量、可复现；FVD 可选 |

---

## 14. 不确定性与待验证项

以下是我**不确定**、需要在实现阶段用实验确认的点（不要当成承诺）：

1. **UCF101-51VA 的时长分布**：到底有多少 clip ≥5s，目前未知；如果 <3,500 个 train clips，需要启用 pad 或升级完整 UCF101。
2. **parquet 的 `video` 字段编码**：HF `Video` feature 的 parquet 表示（struct bytes/path 或 binary）需要下载 1 个 shard 后用 `pyarrow` 检查。
3. **DiT 在 `[B,16,13,15,20]`（1,040 tokens）上的实际 peak VRAM**：必须用 `bench.py` 实测；VAE 已 frozen，缓存实测 bs=8 peak ≈ 2.9 GB、bs=16 ≈ 5.3 GB。
4. **DiT 的实际 step time**：130 W 功耗墙下可能比估算慢；batch 16 可能跑不到 0.2 s/step。
5. **模板 caption 能否让模型真正学会 text conditioning**：51 类、每类 5–8 句，可能只学到粗粒度类别；需要用换 prompt 测试和 CLIPScore 验证。
6. **ModelScope 下载速度**：5.4 GB 的下载时间取决于网络；10 个 shard 可并行/断点续传。
7. **torchvision / PyAV 在 sm_120 + CUDA 13 上的视频解码兼容性**：如果 `torchvision.io` 有问题，改用 `av` 直接解码。
8. **LPIPS/VGG 与 CLIP 权重下载**：如果 torchvision 或 HF 下载失败，按风险表的回退方案处理。

---

## 15. 一句话总结

用 **UCF101-51VA（5.4 GB，51 类）** 预处理成 **160×120 / 10 Hz / 50 帧**，用 **frozen Wan2.1 VAE** 把 49 帧视频压到 **16×13×15×20 latent** 并离线缓存（同时缓存 frozen CLIP ViT-B/32 的文本 embedding），再用 **DiT + rectified flow + frozen CLIP cross-attention** 在 latent space 上做 **text-conditional** 生成，最后用 **Euler + CFG** 采样并用 **Wan2.1 VAE decoder** 还原成 5 秒小视频。整个方案就是一条缩小版的现代 video diffusion 流水线：**数据 → 预训练 VAE 缓存 → latent DiT → flow matching → 采样 → 解码**，每一段都能在 16 GB 的 RTX 5080 Laptop 上跑通，也都能讲清楚其数学。
