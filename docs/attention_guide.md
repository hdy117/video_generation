# Self-Attention 与 Cross-Attention 教学指南

> 配套代码：`vg/models/self_attention_fast.py`、`vg/models/cross_attention_fast.py`、
> `vg/models/attention_base.py`、`vg/models/rolling_cache.py`。
> 目标：用通俗的例子 + 线框图 + 多维度对比，把两种注意力的「是什么、用在哪、有什么区别、工程上怎么用」讲清楚。

---

## 0. 一句话先记住

| | Self-Attention（自注意力） | Cross-Attention（交叉注意力） |
|---|---|---|
| 一句话 | **同一段序列内部，每个 token 去看同一段序列的所有 token** | **一段序列（query）去看另一段序列（key/value）** |
| 谁查谁 | 自己查自己 | 甲方（x）查乙方（x_kv） |
| 典型用途 | 让 token 之间互相交换信息 | 把外部条件（文本、图像、音频）注入到主序列 |
| 有没有因果 | 可以有（GPT decoder）也可以没有（BERT/ViT/DiT） | 一般没有因果 |
| 需不需要 KV cache | 自回归逐 token 推理时**需要**（历史会增长） | 通常**不需要** rolling cache（条件是固定的） |

---

## 1. 直觉：注意力就是「带权检索」

想象你在图书馆查资料：

- **Query（查询）**：你心里想找什么（比如「猫的图片」）。
- **Key（索引标签）**：每本书的标签（「猫科动物」「量子力学」「菜谱」……）。
- **Value（书的内容）**：每本书实际的内容。

你拿自己的 Query 去和每一本书的 Key 算相似度（点积），相似度越高权重越大，最后把各本书的 Value 按权重加权求和 —— 这就是一次注意力：

```text
                 ┌── 相似度 ──┐
Query  ──dot──► Key₁ Key₂ Key₃ ...
                 │    │    │
              softmax 归一化
                 │    │    │
                 ▼    ▼    ▼
               Value₁ Value₂ Value₃ ──加权求和──► 输出
```

写成公式（Scaled Dot-Product Attention）：

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + \text{mask}\right) V
$$

| 符号 | 含义 | 形状 |
|---|---|---|
| $Q$ | 查询矩阵 | `[..., Lq, d_k]` |
| $K$ | 键矩阵 | `[..., Lkv, d_k]` |
| $V$ | 值矩阵 | `[..., Lkv, d_v]` |
| $\sqrt{d_k}$ | 缩放因子，防止点积过大导致 softmax 饱和 | 标量（代码里 `scale = 1/sqrt(d_h)`） |
| mask | 屏蔽某些位置（padding、未来 token） | 可广播到 `[..., Lq, Lkv]` |

**关键点**：注意力的本质是「**每个 query 位置对所有 key 位置做一次加权平均**」，所以：

- 输出序列长度 = query 的长度（`Lq`）；
- 每个输出位置都「看到了」所有未被 mask 的 key 位置；
- 复杂度 $O(L_q \cdot L_{kv} \cdot d)$，序列越长越贵。

---

## 2. 从「一个头」到「多头 + GQA」

### 2.1 多头注意力（Multi-Head Attention）

一个头只能学一种「相似度」。多头就是把 `d_model` 切成 `n_head` 份，每份 `d_h = d_model / n_head` 维，各自独立做注意力，最后拼回来：

```text
x [B, L, d_model]
   │
   ├─► q_proj ─► q [B, n_head, L, d_h] ─┐
   ├─► k_proj ─► k [B, n_head, L, d_h] ─┼─► SDPA（每个 head 独立）─► [B, n_head, L, d_h]
   └─► v_proj ─► v [B, n_head, L, d_h] ─┘
                                          │
                                   transpose + reshape
                                          ▼
                                   [B, L, d_model] ─► out_proj ─► + x
```

- 不同 head 可以关注不同的关系：有的 head 关注语法（谁修饰谁），有的关注位置相邻，有的关注长距离依赖。
- 每个 head 的 `scale = 1 / sqrt(d_h)`。

### 2.2 GQA（Grouped-Query Attention）

GQA 是「多个 q head 共享同一组 k/v head」，用来**省显存**（KV cache 变小）：

```text
MHA:  q heads: [h0 h1 h2 h3]        k/v heads: [h0 h1 h2 h3]   （一对一）
GQA:  q heads: [h0 h1 h2 h3]        k/v heads: [g0    g1   ]   （每 2 个 q 共享 1 组 kv）
MQA:  q heads: [h0 h1 h2 h3]        k/v heads: [g0        ]   （所有 q 共享 1 组 kv）
```

- `q_proj` 输出 `d_model`，`k_proj` / `v_proj` 输出 `n_kv_head * d_h`。
- 要求 `n_head % n_kv_head == 0`。
- PyTorch 的 `F.scaled_dot_product_attention(..., enable_gqa=True)` 会自动把 k/v 的 head 维广播到 `n_head`。
- 我们代码里 `AttentionBase` 同时支持 `n_head` 和 `n_kv_head`，`n_kv_head <= 0` 时自动回退为 `n_head`（即 MHA）。

---

## 3. Self-Attention（自注意力）

### 3.1 它是什么

输入只有一段序列 `x`，**Q、K、V 都从同一段 `x` 投影出来**：

```text
Self-Attention:
  x [..., L, d_model] ──► q,k,v 都来自 x ──► 每个 token 看全部 token（或按 mask/causal 看部分）
  输出 [..., L, d_model]
```

```text
  token:   t0   t1   t2   t3
          ┌─────────────────────┐
  t0 ───► │ 看 t0 t1 t2 t3      │  → 新 t0
  t1 ───► │ 看 t0 t1 t2 t3      │  → 新 t1      （非 causal：全看）
  t2 ───► │ 看 t0 t1 t2 t3      │  → 新 t2
  t3 ───► │ 看 t0 t1 t2 t3      │  → 新 t3
          └─────────────────────┘

  causal（GPT 类）：
  t0 ───► 看 t0
  t1 ───► 看 t0 t1
  t2 ───► 看 t0 t1 t2
  t3 ───► 看 t0 t1 t2 t3
```

### 3.2 通俗例子

**例子 1：读句子消歧（语言模型）**

> 「小明把苹果给了小红，**他**饿了。」

看到「他」时，模型需要知道「他」指的是小明还是小红。Self-attention 让「他」这个 token 去和整句每个 token 算相似度，发现和「小明」关联更强 → 更新「他」的表示。这就是**同一序列内部的信息交换**。

**例子 2：图像里的像素互相看（ViT / 图像 Transformer）**

把图片切成 16×16 的 patch，每个 patch 是一个 token。Self-attention 让「猫耳朵」的 patch 能注意到「猫脸」的 patch，从而知道这是一只猫，而不只是一块毛茸茸的纹理。

**例子 3：视频 latent token 互相看（我们项目的 DiT）**

我们的 DiT 把视频 latent `[B, 16, 13, 15, 20]` 切成 1,040 个 token。Self-attention 让「第 3 帧、左上角」的 token 能注意到「第 8 帧、右下角」的 token，从而学习动作的时空一致性（比如扣篮时球从下到上的轨迹）。

**例子 4：非因果自注意力 vs 因果自注意力**

| 类型 | 代表模型 | 特点 |
|---|---|---|
| 双向（非 causal） | BERT、ViT、DiT（扩散模型每步看全图） | 每个位置看全部位置；适合理解/生成全局一致的表示 |
| 因果（causal） | GPT、Llama、Whisper decoder | 第 i 个位置只能看 `<= i` 的位置；适合逐 token 自回归生成 |

### 3.3 自注意力的工程特点

- **序列长度平方复杂度**：$O(L^2)$。视频 token 数 1,040、文本 77，self-attn 是主要计算开销。
- **等价于全连接图上的信息传递**：每个 token 都是节点，注意力权重是边权。
- **置换等变性（Permutation Equivariance）**：没有位置编码时，打乱 token 顺序输出只是跟着打乱 → 所以需要位置编码（RoPE、learned positional embedding）。
- **自回归推理需要 KV cache**：
  - 训练时一次看整段（并行）。
  - 推理时逐 token 生成：第 t 步只需要新 token 的 q，但需要历史所有 token 的 k/v。
  - 每步重算历史 k/v 太慢 → 缓存历史 k/v（`RollingKVCache`：预分配固定大小环形 buffer，`index_copy_` 写入，`torch.roll` 读出时间序）。
  - 有了 cache 后，prefill（第一次喂整段）之后每步只需算 1 个新 token 的 q，复杂度从 $O(L^2)$ 降到 $O(L)$ 每步。

---

## 4. Cross-Attention（交叉注意力）

### 4.1 它是什么

输入有两段序列：`x`（query 序列）和 `x_kv`（条件序列）。

- **Q 来自 `x`**（比如视频 token / 输出序列）；
- **K、V 来自 `x_kv`**（比如文本 token / 源序列 / 图像特征）。

```text
Cross-Attention:
  x    [..., Lq,  d_model] ──x_norm──► q_proj ─► q [..., n_head,    Lq,  d_h] ─┐
  x_kv [..., Lkv, d_model] ──kv_norm─► k_proj ─► k [..., n_kv_head, Lkv, d_h] ─┼─ SDPA ─► [..., n_head, Lq, d_h]
                                     └► v_proj ─► v [..., n_kv_head, Lkv, d_h] ─┘
  输出 [..., Lq, d_model]（长度 = query 长度）
```

```text
  query 序列（视频 token）            key/value 序列（文本 token）
   t0   t1   t2   t3                   "a" "person" "playing" "cello" [pad] [pad]...
    │    │    │    │                         │        │        │       │
    └────┴────┴────┴──── 每个都去看 ─────────┴────────┴────────┴───────┘（被 mask 的 pad 不看）
    ▼    ▼    ▼    ▼
  新 t0 新 t1 新 t2 新 t3
```

### 4.2 通俗例子

**例子 1：机器翻译（T5 / BART / Transformer 原论文）**

- Encoder 用 self-attention 理解源句（如英文 "I love you"）。
- Decoder 每生成一个中文词（「我」「爱」「你」），用 cross-attention 去「查」源句的 encoder 输出。
- Decoder 自己还用 causal self-attention 看已生成的前文。
- 标准 Transformer decoder block：`causal self-attn → cross-attn → FFN`。

**例子 2：语音识别（Whisper decoder）**

- Encoder 把 30 秒音频压成声学特征序列。
- Decoder 逐 token 生成文字，每个文字 token 通过 cross-attention 去对齐音频的某一段。

**例子 3：文本生成图像 / 视频（Stable Diffusion、DiT）**

- 文本先过 CLIP / T5 编码成 `[77, 512]` 或 `[77, 4096]` 的 token 序列。
- 图像/视频 latent token 作为 query，cross-attention 去 attend 文本 token：
  - 「playing cello」这些 token 告诉视频里「手」「乐器」「拉弓」相关的 token 该长什么样。
- **我们项目**：`CrossAttentionFast(x=video tokens, x_kv=CLIP text tokens, attn_mask=text_mask)`，其中 `text_mask` 屏蔽 padding。
  - 实测缓存里 `text_mask.npy` 是 `[358, 77]`，每条 prompt 平均只有 **10.6 个有效 token**，**86.3% 是 padding** → 不传 mask 的话 66 个 padding 位置会被当成条件信息参与注意力。

**例子 4：目标检测（DETR）**

- 100 个可学习的 object query 作为 `x`，CNN 图像特征图 flatten 后作为 `x_kv`。
- 每个 object query 去「查」图像特征，输出「这里有没有物体、是什么、框在哪」。
- 输出长度固定 100（query 长度），与图像特征长度无关。

**例子 5：多模态大模型（Flamingo / Q-Former / LLaVA 类）**

- 视觉特征（图像 patch 或 Q-Former 输出的 32 个 query token）作为 cross-attention 的 K/V，文本 token 作为 Q，把图像信息注入语言模型。

**例子 6：音乐生成 / 序列到序列**

- 条件旋律 / 和弦作为 `x_kv`，生成的音符序列作为 `x`。

### 4.3 交叉注意力的工程特点

- **输出长度由 query 决定**：`Lq` 和 `Lkv` 可以完全不同（如 1,040 个视频 token 看 77 个文本 token）。
- **没有 causal 概念**：每个 query 位置都可以看所有有效的 key（padding 除外）。我们的 `CrossAttentionFast` 没有 `is_causal` 参数，内部 SDPA 恒 `is_causal=False`。
- **通常不需要 rolling KV cache**：
  - `x_kv` 在一条样本里是固定的（同一条文本 embedding）。
  - 如果真要做优化，是「**static condition KV cache**」：一次算好文本的 k/v，整个扩散采样过程（50 步 × 12 层）复用；但实测文本 k/v 投影只占 cross-attn 的 ~3%、整个 DiT block 的 ~1%，收益很小，且要处理 CFG 的 cond/uncond 两路和 batch 变化，一般不做。
  - 只有「条件序列本身会增长」（流式输入、memory tokens 追加）时才需要 rolling / growing cache。
- **mask 通常是 padding mask**：`[..., a, b, n_tokens_kv]`，屏蔽 key/value 序列里无效的 padding 位置。见第 6 节。

---

## 5. 多维度对比

### 5.1 数据流维度

| 维度 | Self-Attention | Cross-Attention |
|---|---|---|
| 输入 | 一段 `x` | 两段 `x`（query）和 `x_kv`（key/value） |
| Q 来源 | `x` | `x` |
| K/V 来源 | `x` | `x_kv` |
| 输出长度 | `Lq = Lx` | `Lq = Lx`（与 `Lkv` 无关） |
| 能否看未来 | 可 causal 可非 causal | 无因果概念 |
| 典型 mask | causal 三角 mask / padding mask | padding mask（屏蔽 `x_kv` 的 padding） |
| 位置编码 | 必须（同序列内需要知道相对/绝对位置） | Q 和 KV 来自不同模态时通常各自编码 |

### 5.2 计算/显存维度

| 维度 | Self-Attention | Cross-Attention |
|---|---|---|
| 计算量 | $O(L^2 d)$ | $O(L_q L_{kv} d)$ |
| 我们的 DiT 实测（B=16, Lq=1040, Lkv=77, d=384, bf16, RTX 5080） | ~1.5 ms/block | ~1.2 ms/block（其中文本 k/v 投影仅 0.039 ms） |
| 是否需 KV cache | 自回归推理需要（rolling） | 一般不需要（条件固定） |
| GQA 作用 | 大幅缩小 KV cache | 缩小 k/v 投影参数与计算 |

### 5.3 架构位置维度（以 Transformer 为例）

```text
Encoder-only（BERT / ViT / DiT）:
  x ─► [self-attn → FFN] × N ─► 输出
       （DiT 里再插入 cross-attn 读文本条件）

Encoder-Decoder（T5 / BART）:
  Encoder: 源序列 ─► [self-attn → FFN] × N ─► memory
  Decoder: 目标序列 ─► [causal self-attn → cross-attn(memory) → FFN] × N ─► 输出

Decoder-only（GPT / Llama）:
  x ─► [causal self-attn → FFN] × N ─► 输出（没有 cross-attn）

Diffusion DiT（我们）:
  video tokens ─► [self-attn → cross-attn(text) → FFN] × 12 ─► 预测 velocity
```

### 5.4 信息流维度

- **Self-attention**：序列内部信息充分混合。可以类比成「一次全体会议，每个人都能听到所有人的发言」。
- **Cross-attention**：信息单向流动 —— 条件序列（文本）的信息流向主序列（视频），**主序列的信息不会回流到文本**（文本是只读的）。类比「观众提问嘉宾」：观众（query）看嘉宾（kv），嘉宾不会被观众改变。

---

## 6. Mask 的形状与语义

### 6.1 为什么要 mask

1. **Padding mask**：一批样本里，文本长度不同，统一 pad 到 77。padding 位置没有语义，不能被 attend。
2. **Causal mask**：自回归模型里，位置 i 不能看到 i 之后的位置，否则训练时「偷看答案」。
3. **自定义 mask**：按 head、按 query 位置做不同屏蔽（例如不同 kv head 对应不同模态/位置）。

### 6.2 PyTorch SDPA 的 mask 规则

- bool mask：`True` = **保留**（参与注意力），`False` = 屏蔽；
- float mask：**additive**，加到 attention logits 上（0 保留，`-inf` 屏蔽）；
- 最后一维必须是 `Lkv`（key 的 token 数）；
- 维度必须能广播到 `[..., n_head, Lq, Lkv]`：head 维只接受 `1` 或 `n_head`（GQA 时 SDPA 已把 k/v 广播到 `n_head` 组），**不接受 `n_kv_head`**。

### 6.3 我们代码支持的通用 mask 形状 `[..., a, b, n_tokens_kv]`

`CrossAttentionFast._prepare_attn_mask` 把 mask 规范化成
`[*lead, head, query, n_tokens_kv]`，秩 = `x.ndim + 1`（`x` 是 `[*lead, Lq, d_model]`；
lead 维为 1 时交给 SDPA 广播）：

| 形状（`x` 的 lead 维个数 = L） | 含义 | 规范化后 |
|---|---|---|
| `[*lead, a, b, n_tokens_kv]` | 完整形式 | 原样（`n_kv_head` 时沿 head 维 `repeat_interleave` 到 `n_head`） |
| `[*lead, b, n_tokens_kv]` | 省略 head | 补 1：`[*lead, 1, b, n_tokens_kv]` |
| `[*lead, n_tokens_kv]` | 省略 head / query | 补 1：`[*lead, 1, 1, n_tokens_kv]` |
| `[Lq, n_tokens_kv]`（2D 且首维 ≠ batch） | 每个 query 位置不同 mask | `[1, ..., 1, Lq, n_tokens_kv]` |
| `[n_tokens_kv]`（1D） | 所有维都共用列 mask | `[1, ..., 1, n_tokens_kv]` |

其他规则：

- `a` = head 维：`1` / `n_kv_head` / `n_head`；`b` = query 维：`1` 或 `Lq`；
- `...`（lead dims）必须能广播到 `x` 的 lead dims（每维为 1 或相等，如 batch=1 可广播）；
- 整型 mask（如 `text_mask.npy` 的 `uint8`，1=有效、0=padding）自动转 `bool`；
- mask 自动迁移到与 `x` 相同的 device；
- `b` 不合法（既不是 1 也不是 Lq）、`a` 不合法（既不是 1 / n_kv_head / n_head）、最后一维 != `n_tokens_kv`、lead 维不匹配、0 维标量、秩高于 `L + 3` → 抛 `ValueError`。

示例（B=2, Lq=5, Lkv=9, n_head=4, n_kv_head=2）：

```text
  x [2, 5, 32]（L=1）
  mask [9]                     → [1, 1, 1, 9]         所有 query/head/batch 共用列 mask
  mask [2, 9]                  → [2, 1, 1, 9]         所有 query/head 共用列 mask
  mask [5, 9]                  → [1, 1, 5, 9]         每个 query 位置不同（省略 batch）
  mask [2, 5, 9]               → [2, 1, 5, 9]         每个 query 位置不同
  mask [2, 4, 5, 9]            → [2, 4, 5, 9]         per-head（n_head）
  mask [2, 2, 5, 9]            → [2, 4, 5, 9]         per-kv-head → 展开到 q heads
  x [2, 3, 5, 32]（L=2）
  mask [5, 9]                  → [1, 1, 1, 5, 9]      lead 维全部广播
  mask [2, 3, 1, 5, 9]         → [2, 3, 1, 5, 9]      lead dims 一致
  mask [2, 3, 1, 1, 9]         → [2, 3, 1, 1, 9]
```

---

## 7. 我们代码里的实现对照

### 7.1 `AttentionBase`（`vg/models/attention_base.py`）

两种注意力共享的底座：

```text
x ─► x_norm (LayerNorm) ─► q_proj / k_proj / v_proj ─► q,k,v
                                                       │
                                    SDPA(scale=1/sqrt(d_h)) ─► [..., n_head, Lq, d_h]
                                                       │
                                    transpose + reshape ─► [..., Lq, d_model]
                                                       │
                                    atten_out_proj ─► + x（残差）
                                                       │
                                    attn_out_norm (LayerNorm) ─► ffn (Linear→GELU→Linear) ─► + attn_output
```

- 参数校验：`d_model > 0`、`n_head > 0`、`n_head % n_kv_head == 0`、`d_model % n_head == 0`、`0 <= drop_out < 1`、`ffn_factor` 为正整数。
- `pre_check_input_`：输入至少 3 维，最后一维 = `d_model`。
- `forward` 基类抛 `NotImplementedError`。

### 7.2 `SelfAttentionFast`（`vg/models/self_attention_fast.py`）

- `forward(x)`：训练用。`is_causal` 由构造参数决定，dropout 仅在 `training` 时生效。
- `inference(x)`：推理用，`@torch.no_grad()`，无 dropout。
  - `max_kv_cache <= 0`：不启用 cache，等价 `forward`。
  - `max_kv_cache > 0`：`k/v` 写入 `RollingKVCache`（`[..., n_kv_head, capacity, d_h]` 预分配环形 buffer），支持 prefill + 逐 token / 多 token decode：
    - 非 causal：`is_causal=False`，无 mask，每个 query 看全部 cache；
    - causal prefill（cache 原本为空）：`is_causal=True`（q_len == kv_len）；
    - causal 单 token decode：`is_causal=False`（SDPA 的 causal 是左上角对齐的，q_len=1 时会只看 kv[0]）；
    - causal 多 token decode：显式 `_decode_causal_mask`（q 位置 i 看 kv 的 `0..(kv_len - n_tokens + i)`）。
  - `reset_cache()`：开始新序列前清空。
  - `_ensure_cache`：`lead_dims` / `n_kv_head` / `head_dim` / `dtype` / `device` / `capacity` 变化时自动重建 cache。

### 7.3 `CrossAttentionFast`（`vg/models/cross_attention_fast.py`）

- `qkv_proj_(x, x_kv)`：`x` 过 `x_norm → q_proj`；`x_kv` 过 `kv_norm → k_proj / v_proj`。
- `forward(x, x_kv, attn_mask=None)`：训练用。
- `inference(x, x_kv, attn_mask=None)`：推理用（`@torch.no_grad()`，dropout=0）。
- `_attn_block_`：不接收 `is_causal`（cross-attention 没有因果概念，SDPA 恒 `is_causal=False`）。
- `_prepare_attn_mask`：见第 6.3 节。
- 不支持也不暴露 `is_causal`（构造参数里没有；`AttentionBase` 的 `self.is_causal` 恒为 `False` 且本类不再读取）。

### 7.4 `RollingKVCache`（`vg/models/rolling_cache.py`）

```text
  预分配 buffer：k, v 形状 [*lead_dims, n_head, capacity, head_dim]（non-persistent register_buffer）
  append(k, v):   写指针 write_pos 处 index_copy_ 写入；写满回绕覆盖最旧；n_tokens >= capacity 时只留最后 capacity 个
  get() -> (k, v): 未满切片 [0, length)；写满后 torch.roll(-write_pos) 得到时间升序
  reset():         write_pos = 0, length = 0（不重新分配）
```

---

## 8. 常见误区 & FAQ

**Q1：Cross-attention 为什么一般不加 rolling cache？**
因为 rolling cache 的前提是「k/v 序列随步增长」（自回归生成）。Cross-attention 的 `x_kv`（文本/图像特征）在一条样本里是固定的一整段，没有增长的历史；如果要优化，应该是「静态缓存文本 k/v 投影」，而不是环形覆盖。实测文本 k/v 投影只占 DiT block 的 ~1%，所以当前不做。

**Q2：Self-attention 的 causal mask 在 decode 时直接传 `is_causal=True` 行不行？**
不行。SDPA 的 `is_causal=True` 生成的是 `[q_len, kv_len]` 左上角对齐的三角 mask：q 位置 i 只能看 kv 的 `0..i`。decode 时 q_len=1、kv_len=历史+1，按左上角对齐只看到 kv[0]，会把历史全部丢掉。单 token decode 必须 `is_causal=False`（q 看全部 cache）；多 token decode 必须用显式 mask `kv_pos <= (kv_len - n_tokens) + i`。

**Q3：为什么要除以 $\sqrt{d_k}$？**
点积的方差随维度 $d_k$ 增大而增大，logits 太大会让 softmax 饱和（梯度接近 0）。除以 $\sqrt{d_k}$ 把方差拉回 1 附近。注意 PyTorch SDPA 的 `scale` 参数是**乘数**，所以 `scale = 1 / sqrt(d_h)`（`math.sqrt(1.0 / d_h_model)`）。

**Q4：为什么文本 padding 必须 mask？**
padding 位置的 embedding 不是「空」，而是模型对 pad token 的隐式表示，且对所有样本都一样。不 mask 的话，每个视频 token 都会 attend 大量相同的 padding 位置，模型会学到一个无意义的常量特征，浪费容量并削弱 CFG 的区分度。我们缓存里 86.3% 的文本位置是 padding。

**Q5：GQA 的 mask 为什么不能直接用 `n_kv_head` 维？**
`enable_gqa=True` 时 SDPA 内部把 k/v 的 `n_kv_head` 组广播到 `n_head` 组 q，mask 的 head 维只接受 `1` 或 `n_head`。要 per-kv-head mask，需要在传入前 `repeat_interleave(n_head // n_kv_head, dim=head_dim)` 展开到 `n_head`（`_prepare_attn_mask` 已自动做）。

**Q6：Self-attention 和 Cross-attention 的 dropout 有什么区别？**
两者都只在 `training` 模式对 SDPA 的 attention 权重做 dropout；`eval` 时传 `dropout_p=0.0`。注意 `F.scaled_dot_product_attention` 的 `dropout_p` 不会自动感知 `module.training`，必须在调用处判断（`self.dropout_prob if self.training else 0.0`）。

**Q7：Cross-attention 的 `x` 和 `x_kv` 长度必须一样吗？**
不需要。`q` 的长度是 `Lq`，`k/v` 的长度是 `Lkv`，输出长度等于 `Lq`。我们实测 `x: [2, 5, 32]`、`x_kv: [2, 77, 32]` 正常工作。

**Q8：为什么 CrossAttentionFast 要单独有一个 `kv_norm`？**
`x`（视频 token）和 `x_kv`（文本 embedding）分布不同、语义不同，各自用独立的 LayerNorm 做 pre-norm 更稳定；`q_proj` 和 `k/v_proj` 本身也是共享参数但输入 norm 不同。

---

## 9. 一张图总结

```text
                       ┌───────────────────────────────┐
                       │        Attention Block        │
                       └───────────────────────────────┘

  SELF-ATTENTION                                 CROSS-ATTENTION
  x ─┬─► x_norm ─► q_proj ─► q ─┐                 x    ─► x_norm  ─► q_proj ─► q ─┐
     ├─► x_norm ─► k_proj ─► k ─┼─ SDPA ─► out    x_kv ─► kv_norm ─► k_proj ─► k ─┼─ SDPA ─► out
     └─► x_norm ─► v_proj ─► v ─┘   │                        └──────► v_proj ─► v ─┘   │
        （同一段序列）                │                        （另一段条件序列）        │
                                    ▼                                                   ▼
                     + atten_out_proj + 残差                               + atten_out_proj + 残差
                     + attn_out_norm + FFN + 残差                           + attn_out_norm + FFN + 残差
                     out: [..., L, d_model]                                 out: [..., Lq, d_model]

  用途：序列内部信息交换 / 自回归生成（需 KV cache）        用途：条件注入（文本→图像/视频、源句→译句）
  因果：可 causal / 非 causal                              因果：一般非 causal
  mask：causal mask / padding mask                         mask：padding mask（屏蔽 x_kv 的 pad）
```

---

## 10. 延伸阅读（与本项目相关）

- `docs/design.md` §5.3：DiT 中 self-attention 与 cross-attention 的规格（1,040 tokens、d=384、6 heads、text `[77, 512]`）。
- `docs/02-latent-cache.md`：文本 embedding 缓存与 `text_mask.npy` 的行序（第 357 行为空 prompt）。
- `tests/test_transformer_fast.py`：以上所有行为的测试用例（shape、causal、GQA、mask、KV cache decode 等）。
- `tests/test_rolling_cache.py`：环形 KV cache 的测试。
