# 从零训练小型 Text-to-Video 模型：技术方案

> 日期：2026-12-05
> 硬件：单张 RTX 5080 Laptop GPU（16 GB VRAM）
> 目标：在单卡 16 GB 上，从零训练一个 **128×128、10 Hz、5 秒（50 帧）** 的文本条件视频生成模型，用于学习 video generation 的完整链路。
> 状态：设计已确认，待实现
>
> **2026-12-06 数据策略变更（用户决定）**：预处理改为源视频 320×240 → **resize 160×120**；5 秒窗口（10 Hz，50 帧）；**短于 5 秒的 clip 直接丢弃，不再 last-frame pad**。下文 4.2 的 128×128 描述与第 5 节基于 128×128 的 latent/token 估算需据此重新评估；实际数据以 `configs/data_ucf101_51va.yaml` 和 `meta.json` 为准。

---

## 1. Context（为什么做这件事）

你想学习 video generation，并且希望**从头训练**，而不是微调现成大模型。本机只有一张 RTX 5080 **Laptop** GPU（16 GB VRAM，130 W 功耗墙），这决定了我们不能复现 Sora / Wan / CogVideoX 级别的模型，但完全可以训练一个**小而完整**的模型，把下面每一层都亲手搭一遍：

- 数据如何从原始视频变成 `128×128 @ 10 Hz` 的 tensor；
- 3D VAE 如何把视频压缩到 latent space；
- DiT（Diffusion Transformer）如何用 flow matching 学习 latent 的生成分布；
- text conditioning 如何通过 cross-attention 注入；
- classifier-free guidance 如何控制生成；
- 采样、评估、可视化如何闭环。

**你在本轮对话中已经做出的四个决定：**

| 决策项 | 选择 |
|---|---|
| 数据集 | `MTEB/UCF101-51VA`（ModelScope，5.4 GB，6,837 个真实动作片段，51 类） |
| 第一版时长 | 5 秒（50 帧 @ 10 Hz） |
| 模型架构 | Latent diffusion：tiny 3D VAE + DiT + rectified flow |
| 条件方式 | Text-conditional（frozen CLIP text encoder） |

**成功标准（v1）：** 一条可复现的命令链能从原始数据训练出模型；给定文本 prompt，采样出 5 秒、128×128、10 Hz 的小视频；生成结果能看出与 prompt 对应的大致动作（例如 `playing cello`、`basketball dunk`），画面偏软、细节有限，但运动与语义成立；整个过程有公式、shape 表和可视化文档。

---

## 2. 目标与非目标

### 2.1 Goals

1. 从 ModelScope 下载 `MTEB/UCF101-51VA`，预处理成统一的 `128×128 / 10 Hz / 50 帧` 数据集。
2. 从零训练一个 tiny 3D causal VAE，把 `50×128×128×3` 视频压缩到 `25×16×16×C` latent。
3. 从零训练一个 DiT，用 **rectified flow / flow matching** 在 latent space 上做生成。
4. 用 **frozen CLIP ViT-B/32** 的 text encoder 做 cross-attention conditioning。
5. 实现 Euler sampler + classifier-free guidance（CFG），输出可直接播放的 MP4。
6. 提供训练曲线、VAE reconstruction、采样样例和完整数学/可视化文档。
7. 所有关键 shape、显存、吞吐都有 benchmark 和记录，方便你在 16 GB 边界上继续实验。

### 2.2 Non-goals（v1 不做）

- 不追求 SOTA 画质；不追求 open-domain 文本理解。
- 不做音频生成、不做 >10 秒长视频、不做多卡/分布式。
- 不使用任何预训练的 video model 或 VAE 权重（from scratch 的核心约束）。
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

**核心约束：** 16 GB VRAM 下，128×128×50 帧**不能**用 pixel-space full-attention DiT 直接硬刚。必须先用 VAE 做空间/时间压缩，再在 latent space 上做 diffusion。这也是现代 video model 的标准做法（VAE + latent DiT），学习价值最高。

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
- 后续 VAE latent cache：按 spatial 8× 压缩为 `[N, 8, 25, 15, 20]` fp16 ≈ **0.29 GB**。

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
- 预先把所有 template 过 frozen CLIP text encoder，缓存 `[num_prompts, 77, 512]` 的 text embeddings；训练时只做索引，不重复编码。

**必须写清楚的能力边界：** 这不是 open-ended text-to-video。模型学到的是「51 类动作 ↔ 文本 embedding」的对应关系，prompt 换同义句可以，但不会理解任意复杂句子。这是本数据集的限制，也是 v1 的合理范围。若之后要提升语言能力，可以换带 caption 的数据集（如 WebVid 子集）或引入更强的 text encoder。

### 4.4 数据流图

```mermaid
flowchart LR
    A[UCF101-51VA parquet] --> B[Decode video bytes]
    B --> C[Resample to 10 Hz]
    C --> D[Resize + center crop 128x128]
    D --> E[50-frame clip = 5 s]
    E --> F[uint8 memmap N x 50 x 128 x 128 x 3]
    A --> G[Class labels]
    G --> H[Canonical description + templates]
    H --> I[Frozen CLIP text encoder]
    I --> J[Text embedding cache]
```

上图的含义：视频走左侧的像素预处理链路，label 走右侧的文本链路；两条链路在 DiT 训练时按 clip 对齐。

---

## 5. 模型架构

### 5.1 总览

```mermaid
flowchart LR
    V[Video clip 128x128x50] --> VE[3D causal VAE encoder]
    VE --> Z[Latent 8 x 25 x 16 x 16]
    Z --> DIT[DiT with rectified flow]
    T[Text prompt] --> TE[Frozen CLIP text encoder]
    TE --> DIT
    DIT --> S[Euler sampler + CFG]
    S --> Z2[Sampled latent]
    Z2 --> VD[3D causal VAE decoder]
    VD --> OUT[Generated video 128x128x50 at 10 Hz]
```

**两个阶段：**

1. **VAE 阶段**：学习 `video ↔ latent` 的可逆压缩，让 diffusion 在低维空间工作。
2. **DiT 阶段**：学习 latent 的生成分布，用 text 做条件。

### 5.2 Tiny 3D Causal VAE

#### 5.2.1 结构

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

- 输入 latent（160×120 新规格）：`[B, 8, 25, 15, 20]`。
- Patch 方案 A：temporal `1`，spatial `2×2`，latent height pad 15→16 → token 网格 `25 × 8 × 10 = 2,000` tokens。
- Patch 方案 B：temporal `1`，spatial `1×1` → `25 × 15 × 20 = 7,500` tokens（显存代价大）。
- 下文保留 128×128 时期的 `[B, 8, 25, 16, 16]` → `1,600` tokens 作为对照。
- 线性投影：`32 → 384`；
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

- **Frozen CLIP ViT-B/32**（ModelScope `openai-mirror/clip-vit-base-patch32`）。
- Text hidden states：`[B, 77, 512]`；用 linear 投影到 `384`，作为 cross-attention 的 K/V。
- 保留 attention mask，屏蔽 padding tokens。
- Text dropout：训练时 10% 换成空字符串，得到 unconditional embedding，供 CFG 使用。
- 不训练 CLIP；训练结束后它也用于 CLIPScore 评估（image encoder）。

#### 5.3.5 Shape 流

| 阶段 | Shape |
|---|---|
| Latent | `[B, 8, 25, 16, 16]` |
| Patchify | `[B, 1,600, 32]` |
| Input projection | `[B, 1,600, 384]` |
| Text hidden（CLIP） | `[B, 77, 512]` |
| Text projection | `[B, 77, 384]` |
| DiT output | `[B, 1,600, 32]` |
| Unpatchify | `[B, 8, 25, 16, 16]` |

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
| $v$ | 真实视频 clip | `[B, 3, 50, 128, 128]` |
| $\mathcal{E}(v)$ | VAE encoder（+ latent normalization） | `[B, 8, 25, 16, 16]` |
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
| Tokens / sample | 1,600 |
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
    S1 --> S2[Stage 2: train 3D VAE]
    S2 --> S3[Stage 3: cache latents]
    S3 --> S4[Stage 4: DiT overfit test on 8 clips]
    S4 --> S5[Stage 5: full DiT training]
    S5 --> S6[Stage 6: sampling, evaluation, docs]
```

**每个阶段的 gate（不通过不进入下一阶段）：**

| Stage | 交付物 | 通过条件 |
|---|---|---|
| 0 | 项目骨架、依赖、`bench.py` | 能跑一个 VAE/DiT step，打印 peak VRAM 和 step time |
| 1 | `train.npy`、`test.npy`、captions、数据统计 | 样本可视化正常；≥3,500 个 train clips |
| 2 | VAE checkpoint + recon grid | test PSNR ≥ 24 dB；肉眼能认出动作 |
| 3 | latent cache + 统计 | latent 均值/方差接近归一化目标；无 NaN |
| 4 | overfit 8 clips 的 DiT | 训练 loss 明显下降；采样能重建这 8 个 clip 的大致运动 |
| 5 | 完整 DiT checkpoint + samples | 验证 loss 稳定；每类 prompt 能生成对应动作 |
| 6 | 评估报告、文档、样例 MP4 | 所有命令可复现 |

### 6.2 超参数（初始值，后续按 benchmark 调整）

| 超参数 | VAE | DiT |
|---|---|---|
| Optimizer | AdamW | AdamW |
| Learning rate | 1e-4 | 3e-4 |
| Betas | (0.9, 0.99) | (0.9, 0.95) |
| Weight decay | 0.01 | 0.01 |
| Batch size | 4（可从 8 试） | 16（可从 8 试） |
| Steps | 20k–30k | 60k–120k |
| Warmup | 1k | 2k |
| LR schedule | cosine | cosine |
| Grad clip | 1.0 | 1.0 |
| Precision | bf16 autocast | bf16 autocast |
| EMA | 不需要 | decay 0.9999 |
| Checkpoint | 每 2k steps | 每 5k steps |
| Sample grid | 每 1k steps | 每 5k steps |

**VAE 训练输入：** 随机 32 帧窗口，batch 4–8。
**DiT 训练输入：** 缓存的标准化 latent `[B, 8, 25, 16, 16]` + 随机 caption template embedding。

### 6.3 显存降级阶梯（按顺序尝试）

1. 降 batch size：16 → 8 → 4 → 2。
2. 打开 gradient checkpointing（逐 ResBlock / 逐 DiT block）。
3. VAE base channels：64 → 48 → 32。
4. VAE 训练窗口：32 帧 → 24 帧。
5. DiT 宽度：384 → 320；block 数 12 → 10。
6. 打开/关闭 `torch.compile`（编译时间换运行速度，先 benchmark 再决定）。
7. 若 3D VAE 仍然 OOM：回退到 **2D frame-wise VAE**（空间 8×，无时间压缩）；DiT token 数从 1,600 变为 3,200（5s），仍可行，但训练成本约翻倍。

> 建议把「3D VAE → 2D VAE」的回退写成配置项，而不是重写代码。

### 6.4 时间预算（粗略）

| 阶段 | GPU 时间 |
|---|---|
| 下载 + 预处理 | 1–3 小时（取决于网络和磁盘） |
| VAE 训练 + recon 评估 | 4–12 小时 |
| Latent cache | < 30 分钟 |
| DiT overfit test | < 1 小时 |
| DiT 完整训练 | 6–15 小时 |
| 采样 + 评估 + 文档 | 1–2 小时 |
| **合计** | **约 1.5–3 天 GPU 时间；按每天 6–8 小时算，日历时间约 4–7 天** |

### 6.5 监控与早停信号

- 记录：total loss、reconstruction loss、KL、grad norm、LR、step time、peak VRAM。
- VAE：recon grid 每 1k steps；若 recon 长期模糊/发灰，检查 LPIPS 权重、latent 通道数、KL 是否过大。
- DiT：每 5k steps 用固定 prompt 采样 4 个视频；若 loss 正常但样本全是噪声，检查 latent normalization、timestep 编码、CFG。
- 文本条件失效的信号：换 prompt 后样本几乎不变，或 CFG 增大后只变清晰不变语义。此时先确认 caption 缓存对齐，再考虑增大 text dropout / 调整 CFG。

### 6.6 可复现性

- 所有随机源固定 seed（Python / NumPy / PyTorch / CUDA）。
- 每次 run 保存 `config.yaml`、`git` 状态（若启用了 git）、数据统计 JSON。
- 训练日志写 `outputs/{run_name}/`，包含 `metrics.csv`、`samples/`、`checkpoints/`。
- **不主动 commit / push**；除非你明确要求。

---

## 7. 评估与可视化

### 7.1 VAE

- **定量：** frame-wise PSNR、SSIM（在 test split 上）。
- **定性：** reconstruction grid（原视频 vs 重建视频逐帧对比），以及 MP4 并排播放。
- **通过线：** PSNR ≥ 24 dB（128×128、8× 压缩下是合理目标），肉眼能认出动作。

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
│   ├── 02-vae.md                   # VAE 结构、loss、公式、recon 示例
│   ├── 03-diffusion.md             # flow matching、DiT、CFG、采样
│   ├── 04-training.md              # 超参、显存、日志、故障排查
│   └── 05-results.md               # 训练曲线、样例、评估
├── configs/
│   ├── data_ucf101_51va.yaml
│   ├── vae3d_128.yaml
│   └── dit_flow_128x50.yaml
├── scripts/                        # thin CLI: parse -> build -> run
│   ├── download_dataset.py
│   ├── preprocess.py
│   ├── bench.py
│   ├── train_vae.py
│   ├── cache_latents.py
│   ├── train_dit.py
│   ├── sample.py
│   └── evaluate.py
├── src/vidgen/
│   ├── interfaces/                 # Protocol / ABC only, zero implementation
│   │   ├── data.py                 # ClipDataset / LatentDataset
│   │   ├── logger.py               # MetricsLogger
│   │   ├── checkpoint.py           # CheckpointStore
│   │   ├── sampler.py              # Sampler
│   │   └── text_encoder.py         # TextEncoder
│   ├── models/                     # implementations
│   │   ├── vae3d.py
│   │   ├── dit.py
│   │   ├── clip_text_encoder.py
│   │   └── flow.py                 # flow matching loss / sampler
│   ├── data/
│   │   ├── dataset.py              # memmap dataset、caption 采样
│   │   ├── preprocess.py           # 解码、10 Hz 采样、resize/crop
│   │   └── captions.py             # 51 类描述 + templates
│   ├── training/
│   │   ├── trainer.py              # BaseTrainer (template method)
│   │   ├── vae_trainer.py
│   │   ├── dit_trainer.py
│   │   └── ema.py
│   ├── sampling/
│   │   ├── euler.py                # Euler ODE
│   │   └── cfg.py                  # classifier-free guidance
│   ├── config.py                   # dataclass configs
│   ├── factory.py                  # build_* from config
│   └── utils/
│       ├── video_io.py             # 读写 MP4 / 网格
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
- `PyYAML`（配置）
- CLIP 权重：`modelscope.hub.snapshot_download("openai-mirror/clip-vit-base-patch32")`
- LPIPS：优先用 torchvision VGG16 特征自实现；若需标准 LPIPS，再装 `lpips`

---

## 9. 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| **文本条件太弱**：51 类模板句信息量低，模型可能忽略 prompt | 生成不可控，CFG 无效 | 每类 5–8 个模板；10% prompt dropout；用 CLIPScore 和换 prompt 测试监控；必要时改为 class embedding + text embedding 混合 |
| **VAE reconstruction 模糊** | 生成上限被 VAE 锁死 | LPIPS + L1；latent channels 8；先跑 recon gate 再训 DiT；必要时增大 base channels 或训练步数 |
| **VAE 在 16 GB 上 OOM** | 无法训练 | batch 4→2；gradient checkpointing；base 64→48→32；32 帧窗口；最终回退 2D VAE |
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
| M0 | 项目骨架、依赖安装、`bench.py` | 可运行的 VAE/DiT 单步 benchmark 报告 |
| M1 | 数据下载 + 预处理 + 统计 | `train.npy`、`test.npy`、`captions.json`、数据报告 |
| M2 | VAE 训练 + recon 评估 | VAE checkpoint、recon grid、PSNR 报告 |
| M3 | Latent cache + 统计 | `latents_train.npy`、`latents_test.npy` |
| M4 | DiT overfit 8 clips | overfit 曲线、8 个重建样本 |
| M5 | DiT 完整训练 | 最终 checkpoint、每类样例 MP4 |
| M6 | 评估、文档、README | `docs/04-training.md`、`docs/05-results.md`、可复现命令 |

---

## 11. 验证方案（端到端）

### 11.1 单元/形状测试

```bash
pytest tests/ -q
```

覆盖：

- VAE encoder/decoder 在 `T=50` 和 `T=100` 下的输出 shape；
- patchify / unpatchify 的 round-trip；
- flow matching 在 `t=0` 时 `x_t == x0`、`t=1` 时 `x_t == x1`；
- Euler sampler 的 shape 与 `t` 调度；
- memmap dataset 的 batch shape、label 范围、caption 覆盖。

### 11.2 Smoke test

1. 下载 1 个 parquet shard，解码 10 个 clip，跑通 preprocess；检查 50 帧、128×128、10 Hz 的时间戳。
2. VAE 在 8 个 clip 上过拟合 1k steps；检查 recon loss 明显下降。
3. DiT 在 8 个 clip 的 latent 上过拟合 2k steps；采样应能大致重建这 8 个 clip。

### 11.3 完整验证

```bash
python scripts/download_dataset.py --config configs/data_ucf101_51va.yaml
python scripts/preprocess.py --config configs/data_ucf101_51va.yaml
python scripts/bench.py --config configs/vae3d_128.yaml
python scripts/train_vae.py --config configs/vae3d_128.yaml
python scripts/cache_latents.py --config configs/vae3d_128.yaml
python scripts/train_dit.py --config configs/dit_flow_128x50.yaml
python scripts/sample.py --config configs/dit_flow_128x50.yaml --prompt "a person playing the cello" --seed 0
python scripts/evaluate.py --config configs/dit_flow_128x50.yaml
```

**预期输出：**

- `outputs/vae_*/recon/step_*.png`：原视频/重建视频帧网格；
- `outputs/dit_*/samples/step_*/prompt_*.mp4`：5 秒、128×128、10 Hz 的生成视频；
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
| 时长 | 5s（50 帧 @10 Hz） | latent tokens 1,600，16 GB 可训；10s 留作扩展 |
| 架构 | 3D VAE + latent DiT + rectified flow | 16 GB 下唯一现实的 128×128 多帧方案；与现代 video model 架构谱系一致 |
| 条件 | Text-conditional，frozen CLIP ViT-B/32 | 你的选择；CLIP 同时用于评估；UCF101 无 caption，因此用 class template 生成 |
| Latent channels | 8 | 质量/压缩折中；4 也可，8 给 DiT 更多信息 |
| DiT 宽度/深度 | d=384，12 blocks，6 heads | ~30M 参数；16 GB 可训；先保证能跑通再考虑放大 |
| 时间压缩 | VAE temporal stride 2 | 50 帧→25 帧，保留 5 Hz 运动信息；10s 时可改 stride 4 |
| 采样 | Euler + CFG，25–50 steps | 简单、快、与现代 flow matching 一致 |
| 评估 | PSNR/SSIM + CLIPScore + 人工 | 轻量、可复现；FVD 可选 |

---

## 14. 不确定性与待验证项

以下是我**不确定**、需要在实现阶段用实验确认的点（不要当成承诺）：

1. **UCF101-51VA 的时长分布**：到底有多少 clip ≥5s，目前未知；如果 <3,500 个 train clips，需要启用 pad 或升级完整 UCF101。
2. **parquet 的 `video` 字段编码**：HF `Video` feature 的 parquet 表示（struct bytes/path 或 binary）需要下载 1 个 shard 后用 `pyarrow` 检查。
3. **VAE 在 128×128×50 上的实际 peak VRAM**：上面的估算基于经验；必须用 `bench.py` 实测，可能需要降 batch/base channels。
4. **DiT 的实际 step time**：130 W 功耗墙下可能比估算慢；batch 16 可能跑不到 0.2 s/step。
5. **模板 caption 能否让模型真正学会 text conditioning**：51 类、每类 5–8 句，可能只学到粗粒度类别；需要用换 prompt 测试和 CLIPScore 验证。
6. **ModelScope 下载速度**：5.4 GB 的下载时间取决于网络；10 个 shard 可并行/断点续传。
7. **torchvision / PyAV 在 sm_120 + CUDA 13 上的视频解码兼容性**：如果 `torchvision.io` 有问题，改用 `av` 直接解码。
8. **LPIPS/VGG 与 CLIP 权重下载**：如果 torchvision 或 HF 下载失败，按风险表的回退方案处理。

---

## 15. 一句话总结

用 **UCF101-51VA（5.4 GB，51 类）** 预处理成 **128×128 / 10 Hz / 50 帧**，先训练 **tiny 3D VAE** 把视频压到 **25×16×16×8 latent**，再用 **DiT + rectified flow + frozen CLIP cross-attention** 在 latent space 上做 **text-conditional** 生成，最后用 **Euler + CFG** 采样并用 **VAE decoder** 还原成 5 秒小视频。整个方案就是一条缩小版的现代 video diffusion 流水线：**数据 → VAE → latent DiT → flow matching → 采样 → 解码**，每一段都能在 16 GB 的 RTX 5080 Laptop 上跑通，也都能讲清楚其数学。
