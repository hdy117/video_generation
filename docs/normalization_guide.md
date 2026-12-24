# BatchNorm LayerNorm RMSNorm 和 adaLN

这四个名字都和“归一化”有关，但它们解决问题的方式并不相同：**BatchNorm 把一个 batch 看成统计总体，LayerNorm 把一个样本内部的特征看成统计总体，RMSNorm 只控制能量而不强制去均值，adaLN 则让归一化的参数随条件变化。**

本文面向正在实现 Transformer、DiT 和视频生成模型的读者，统一说明四者的世界观、公式、训练行为、应用场景和最小 PyTorch 示例。除非特别说明，向量和均值都沿最后一个特征维度计算，`eps > 0` 用来避免除零。

## 1. 先建立统一坐标系

归一化通常包含三步：

1. 在指定的轴上计算统计量；
2. 把激活缩放到比较稳定的数值范围；
3. 用可学习或条件生成的参数恢复模型需要的表达能力。

设输入为 `x`，被归一化的特征维度为 `D`。最常见的中心化、标准化形式是：

\[
\operatorname{Norm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}},
\]

然后再做仿射变换：

\[
y = \gamma \odot \operatorname{Norm}(x) + \beta.
\]

四种方法最关键的区别可以压缩成下面这张表。

| 方法 | 统计量在哪些元素上算 | 是否减均值 | 参数是否依赖条件 | 训练/推理是否依赖 batch | 常见位置 |
|---|---|---:|---:|---:|---|
| BatchNorm | batch 以及空间/时间位置；每个 channel 独立 | 是 | 否 | 是 | CNN、视觉 backbone |
| LayerNorm | 单个样本的特征维度 | 是 | 否 | 否 | Transformer、RNN、MLP |
| RMSNorm | 单个样本的特征维度 | 否 | 否 | 否 | 大语言模型、Transformer |
| adaLN | 先按 LayerNorm 的方式统计 | 通常是 | 是 | 否 | DiT、条件生成模型 |

“统计范围”比名字更重要。看到一个新 norm 时，先问两个问题：**它把哪些元素放进同一个统计总体？它的缩放/平移参数是固定的，还是由条件生成的？**

## 2. BatchNorm：把 batch 当作统计总体

### 2.1 世界观

BatchNorm（BN）的核心假设是：同一个 batch 中、同一个 channel 的激活可以共享一组统计量。它用 batch 的均值和方差把这个 channel 拉回稳定范围，再用 `gamma` 和 `beta` 恢复可学习的尺度与偏移。

对 CNN 输入 `x \in R^{N \times C \times H \times W}`，BN2d 对每个 channel `c` 计算：

\[
\mu_c = \frac{1}{NHW}\sum_{n,h,w} x_{n,c,h,w},
\qquad
\sigma_c^2 = \frac{1}{NHW}\sum_{n,h,w}(x_{n,c,h,w}-\mu_c)^2.
\]

归一化和仿射变换为：

\[
\hat{x}_{n,c,h,w} = \frac{x_{n,c,h,w}-\mu_c}{\sqrt{\sigma_c^2+\varepsilon}},
\qquad
y_{n,c,h,w} = \gamma_c\hat{x}_{n,c,h,w}+\beta_c.
\]

BN 的“batch”不是只在 `N` 维上统计。对 `BatchNorm2d` 来说，`N、H、W` 都参与同一 channel 的统计；对 `BatchNorm1d`，具体统计轴取决于输入是 `[N, C]` 还是 `[N, C, L]`。

### 2.2 训练和推理

- **训练时**：使用当前 batch 的均值和方差，并更新 `running_mean`、`running_var`。
- **推理时**：不再使用当前输入 batch 的统计量，而使用训练期间累积的 running statistics。
- 因此 BN 的输出不仅取决于当前样本，也取决于它和谁被放在同一个 batch 里。

这也是 BN 在大 batch CNN 中表现很好的原因，同时也是它在小 batch、变长序列和生成任务中容易变得棘手的原因。

### 2.3 适用场景

BN 适合：

- 图像分类、检测、分割等 CNN backbone；
- batch 足够大且样本分布相对稳定的监督学习；
- 同一 channel 在空间位置之间共享统计量是合理的场景。

BN 需要谨慎使用：

- batch 很小、每卡只有 1～2 个样本；
- 多卡训练但没有同步统计量（可能需要 `SyncBatchNorm`）；
- 自回归生成、扩散采样、变长序列；
- 训练和部署的 batch 分布差别很大。

### 2.4 最小示例

```python
import torch
from torch import nn

# x: [N, C, H, W]
bn = nn.BatchNorm2d(num_features=64, eps=1e-5, momentum=0.1)
x = torch.randn(8, 64, 32, 32)

bn.train()
y_train = bn(x)          # 使用当前 batch 的统计量

bn.eval()
y_eval = bn(x)           # 使用 running_mean / running_var
```

### 2.5 一个常见误解

BN 不是“对整个张量做一次标准化”。它是**每个 channel 一套统计量**，并且统计量来自 batch 和空间位置。把 `BatchNorm2d(C)` 误换成 `LayerNorm(C)` 会改变统计范围，也会改变模型的归纳偏置。

## 3. LayerNorm：每个样本自己整理自己的特征

### 3.1 世界观

LayerNorm（LN）认为，一个 token 或一个样本的 feature vector 内部就足够提供稳定的统计量，不需要观察 batch 中的其他样本。

对 Transformer 中的单个 token `x \in R^D`：

\[
\mu = \frac{1}{D}\sum_{i=1}^{D}x_i,
\qquad
\sigma^2 = \frac{1}{D}\sum_{i=1}^{D}(x_i-\mu)^2.
\]

\[
\operatorname{LN}(x)_i = \gamma_i
\frac{x_i-\mu}{\sqrt{\sigma^2+\varepsilon}} + \beta_i.
\]

如果输入是 `[B, L, D]`，`nn.LayerNorm(D)` 会对每个 `[b, l, :]` 独立计算均值和方差。不同样本、不同 token 互不影响。

### 3.2 为什么 Transformer 偏爱 LN

- 不依赖 batch，batch size 可以变，甚至可以为 1；
- 适合 token 序列，序列长度变化不改变参数形状；
- 在分布式训练中不需要跨卡同步 batch statistics；
- pre-norm 结构可以把梯度更直接地传过深层网络。

Transformer 中常见两种位置：

```text
Post-LN: x -> Attention -> Add -> LayerNorm
Pre-LN : x -> LayerNorm -> Attention -> Add
```

现在的大型 Transformer 往往偏向 pre-norm，因为深层训练更稳定。归一化位置和归一化种类是两个独立选择，不能混为一谈。

### 3.3 适用场景

- Transformer 的 token 表示；
- RNN、序列模型和变长输入；
- 小 batch 或单样本推理；
- 需要训练行为和推理行为一致的模型。

### 3.4 最小示例

```python
import torch
from torch import nn

# x: [B, L, D]
ln = nn.LayerNorm(normalized_shape=512, eps=1e-5)
x = torch.randn(4, 77, 512)
y = ln(x)                # 每个 token 的最后一维独立归一化

assert y.shape == x.shape
```

如果需要无仿射的 LayerNorm（让外部模块提供 `gamma/beta`），可以写成：

```python
norm = nn.LayerNorm(512, elementwise_affine=False)
```

这正是 adaLN 的基础：先做无仿射 LN，再把 `shift` 和 `scale` 交给条件向量生成。

## 4. RMSNorm：只关心向量能量

### 4.1 世界观

RMSNorm（Root Mean Square Normalization）接受一个更弱的假设：很多 Transformer 只需要控制激活的整体尺度，不一定需要把均值强制移到 0。因此它去掉了 LayerNorm 的中心化步骤，只除以均方根（RMS）。

对 `x \in R^D`：

\[
\operatorname{rms}(x) = \sqrt{\frac{1}{D}\sum_{i=1}^{D}x_i^2 + \varepsilon},
\]

\[
\operatorname{RMSNorm}(x)_i = \gamma_i\frac{x_i}{\operatorname{rms}(x)}.
\]

标准 RMSNorm 通常只有可学习的 `gamma`，没有 `beta`。这是因为它不把均值当作需要消除的因素，也就没有必要用平移参数把均值恢复回来。具体实现可能提供 `elementwise_affine` 或额外 bias，使用时要看实现定义。

### 4.2 LN 和 RMSNorm 的区别

假设 `x = [1, 2, 3]`：

- LN 先减去均值 `2`，所以中心化后的方向是 `[-1, 0, 1]`，再按标准差缩放；
- RMSNorm 不减均值，只按 `sqrt((1^2 + 2^2 + 3^2)/3)` 缩放，向量整体方向更接近原向量。

因此：

- LN 对“偏移”不敏感，输出均值约为 0；
- RMSNorm 保留均值相关信息，只约束向量的二阶能量；
- RMSNorm 少了均值计算和 `beta`，实现略简单，某些大模型中吞吐和稳定性更好。

### 4.3 适用场景

- 大语言模型和深层 Transformer 的 pre-norm；
- 需要减少归一化开销、保留均值信息的场景；
- 已经验证 LN 不是必要归纳偏置的模型。

不要把 RMSNorm 当成 LayerNorm 的无条件替代：如果任务依赖显式中心化，或者已有结构是按 LN 调参的，替换后需要重新验证学习率、初始化和残差尺度。

### 4.4 最小实现

```python
import torch
from torch import nn

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., D]
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight

x = torch.randn(4, 77, 512)
y = RMSNorm(512)(x)
```

## 5. adaLN：让归一化认识条件

### 5.1 世界观

adaLN（Adaptive LayerNorm）不是另一种统计量，而是一种**条件化 LayerNorm 的接口**。

普通 LN 的 `gamma` 和 `beta` 是全局固定参数：所有时间步、所有类别、所有 prompt 共享同一套仿射变换。条件生成模型需要更强的控制能力，例如扩散模型在不同噪声时间步应该执行不同的去噪策略。adaLN 把固定的 `gamma/beta` 换成由条件向量 `c` 生成的 `scale/shift`：

\[
s, b = f_\theta(c),
\qquad
\operatorname{adaLN}(x,c) = \operatorname{LN}_{\text{no affine}}(x)\odot(1+s)+b.
\]

这里写成 `1 + s`，是为了让 `s = 0` 时退化成普通的无仿射 LN。

条件向量 `c` 可以是：

- diffusion timestep embedding；
- class embedding；
- pooled text embedding；
- 多个条件 embedding 的和或拼接后的投影。

### 5.2 adaLN-Zero：把残差支路从零开始打开

DiT 常用 adaLN-Zero。除了 `shift`、`scale`，它还为每个子层生成残差门控 `gate`：

\[
h = \operatorname{LN}(x)\odot(1+s)+b,
\qquad
y = x + g\odot F(h).
\]

最后一个调制层初始化为 0，于是训练开始时：

\[
s=0,\quad b=0,\quad g=0 \quad\Rightarrow\quad y=x.
\]

这意味着每个 DiT block 初始是恒等映射，模型可以从稳定的 residual stream 开始学习。`Zero` 只表示初始化为零，不表示 gate 在训练过程中永远为零。

一个包含 self-attention、cross-attention 和 FFN 的 block 可以生成 9 个向量：

```text
self-attn:  shift_1, scale_1, gate_1
cross-attn: shift_2, scale_2, gate_2
FFN:        shift_3, scale_3, gate_3
```

每个向量形状为 `[B, 1, D]`，沿 token 维广播到 `[B, L, D]`。

### 5.3 适用场景

adaLN 适合：

- DiT 和 diffusion Transformer；
- 类别、时间步等全局条件需要注入每一个 block；
- 条件会改变网络行为，而不只是改变输入 token 的场景；
- 希望通过 residual gate 控制深层 block 初始行为的模型。

adaLN 不等于 cross-attention：

- adaLN 适合**全局条件**，用一个向量调制整个 token 序列；
- cross-attention 适合**序列条件**，让每个视频 token 选择不同的文本 token。

DiT 可以同时使用二者：时间步通过 adaLN 注入，文本通过 cross-attention 注入。

### 5.4 最小 PyTorch 示例

```python
import torch
from torch import nn

class AdaLN(nn.Module):
    def __init__(self, dim: int, cond_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.to_shift_scale = nn.Linear(cond_dim, 2 * dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D], cond: [B, cond_dim]
        shift, scale = self.to_shift_scale(cond).chunk(2, dim=-1)
        shift = shift.unsqueeze(1)  # [B, 1, D]
        scale = scale.unsqueeze(1)  # [B, 1, D]
        return self.norm(x) * (1.0 + scale) + shift

x = torch.randn(2, 1040, 384)
t = torch.randn(2, 384)          # 例如 timestep embedding
y = AdaLN(384, 384)(x, t)
assert y.shape == x.shape
```

对应的 adaLN-Zero 残差写法是：

```python
class AdaLNZeroBlock(nn.Module):
    def __init__(self, dim: int, cond_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.mod = nn.Linear(cond_dim, 3 * dim)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.mod(cond).chunk(3, dim=-1)
        shift = shift[:, None, :]
        scale = scale[:, None, :]
        gate = gate[:, None, :]
        h = self.norm(x) * (1.0 + scale) + shift
        return x + gate * self.proj(h)
```

## 6. 四者放在一起比较

| 维度 | BatchNorm | LayerNorm | RMSNorm | adaLN / adaLN-Zero |
|---|---|---|---|---|
| 核心问题 | batch/channel 激活统计不稳定 | token 内特征尺度不稳定 | 只控制 token 能量 | 条件改变每层的处理方式 |
| 统计依赖 | 依赖 batch | 不依赖 batch | 不依赖 batch | 不依赖 batch |
| 是否中心化 | 是 | 是 | 否 | 通常继承 LN，先中心化 |
| 固定参数 | 每 channel 的 `gamma/beta` | 每 feature 的 `gamma/beta` | 每 feature 的 `gamma` | 条件生成 `shift/scale`，可加 `gate` |
| 推理行为 | 使用 running statistics | 与训练同一公式 | 与训练同一公式 | 与训练同一公式，只是条件不同 |
| 典型模型 | ResNet、CNN | BERT、ViT、DiT | LLaMA 类模型 | DiT、扩散 Transformer |
| 主要风险 | 小 batch、跨卡、分布漂移 | 可能过度抹去均值信息 | 需要重新调参 | 条件投影/初始化错误会让 block 失控 |

一个实用决策顺序是：

1. 输入是 CNN feature map，batch 足够大：先考虑 BN；
2. 输入是 token 序列：先考虑 LN 或 RMSNorm；
3. 模型是条件扩散 Transformer：用 LN 作为底座，再考虑 adaLN；
4. 想减少开销并验证“去均值是否必要”：尝试 RMSNorm，并重新做稳定性实验。

## 7. 放回本项目的 DiT

本项目的 latent DiT 输入 token 形状为 `[B, N, d_model]`，当前配置中 `N = 1040`、`d_model = 384`。代码中的归一化关系如下：

```text
latent tokens [B, N, D]
        │
        ├── timestep / condition embedding [B, D]
        │          │
        │          └── AdaLNModulation -> shift / scale / gate
        │
        ├── no-affine LayerNorm -> adaLN -> self-attention -> residual gate
        ├── no-affine LayerNorm -> adaLN -> cross-attention -> residual gate
        └── no-affine LayerNorm -> adaLN -> FFN -> residual gate
```

对应实现可以在这些位置找到：

- `vg/models/adaln.py`：`modulate`、`AdaLNModulation`、带调制的 attention/FFN；
- `vg/models/dit_block.py`：三个子层组合成 `DiTBlock`；
- `tests/test_adaln.py`：调制公式、零初始化、gate 和 shape 测试；
- `docs/adaln_guide.html`：adaLN 的交互式教学页。

这里没有使用 BatchNorm，原因不是 BN “不好”，而是视频 latent DiT 的 token 统计更适合按样本独立处理，并且生成/采样过程不希望依赖当前 batch。也没有直接用 RMSNorm 替代 LN，因为当前 adaLN 需要在 LayerNorm 的中心化输出上注入 `shift/scale`，这是现有 block 设计的一部分。

## 8. 常见坑

### 8.1 把 BatchNorm 的 train/eval 忘了

`model.train()` 和 `model.eval()` 会改变 BN 的计算路径。训练后直接拿处于 train mode 的 BN 做单样本推理，结果可能和部署结果明显不同。

### 8.2 把 LayerNorm 的 normalized shape 写错

对 `[B, L, D]` 的 token，通常是 `LayerNorm(D)`，不是 `LayerNorm(L)`，更不是 `LayerNorm([L, D])`。后两者会把不该共享统计量的轴放到了一起。

### 8.3 以为 RMSNorm 只是“更快的 LayerNorm”

RMSNorm 少了中心化，因此数学行为不同。它可能更稳，也可能改变任务所需的信息流；替换时要重新检查初始化、学习率、残差尺度和最终质量。

### 8.4 忘记 adaLN 的广播维度

`shift/scale/gate` 通常是 `[B, 1, D]`，而 token 是 `[B, L, D]`。少了中间的 `1`，或者错误地生成 `[B, L, D]`，都会让条件注入的语义和显存开销发生变化。

### 8.5 把 adaLN-Zero 的零初始化理解成“没有梯度”

初始时 gate 为 0，block 的输出是恒等映射；但 gate 参数本身仍然有梯度，可以从第一步开始学习何时打开该残差支路。

## 9. 一句话记忆

- **BatchNorm**：我和 batch 里的同 channel 元素一起统计。
- **LayerNorm**：我只整理当前 token 自己的 feature。
- **RMSNorm**：我只控制 feature vector 的能量，不强制减均值。
- **adaLN**：我先归一化，再让条件告诉我这一层该如何缩放、平移和打开残差。
