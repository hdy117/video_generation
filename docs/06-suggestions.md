# 06 — 生成质量诊断与改进建议

> 日期：2026-12-27
> 范围：exp_001–exp_006 的定量/人工检查结果，以及后续实验建议。

## 1. 现状一览

| 实验 | 模型 / 数据 | 配置 | 最好结果（step） |
|---|---|---|---|
| exp_001 | DiTCustom d384，8 clips | bs8，2k 步 | overfit gate：loss 末段 0.165，重建 PSNR 13.2 / SSIM 0.387 |
| exp_002 | DiTCustom d384，全量 train 3,275 clips | bs48，10k 步（原定 20k 停止） | test loss 0.3023 / CLIP 0.2453 / FVD_r3d 195.65 / KID 0.2911 |
| **exp_003** | DiTCustom d768 h12 kv6 12 层（92.7M），全量 | bs64，8k 步，T_total=25，grad_ckpt | **test loss 0.2892 / CLIP 0.2502 / FVD_r3d 182.41 / KID 0.1790（step 8k）** |
| exp_004 | DiTCustom d768 h12 kv6（92.8M），全量 | bs128，6k 步，T_total=50，grad_ckpt | test loss 0.2896 / CLIP 0.2484 / FVD_r3d 183.44 / KID 0.1968（step 6k） |
| exp_005 | smoke：5 类×10 clips=50 clips；模型同 exp_004 | bs16，2.5k 步 | 2k: loss 0.5650 / CLIP 0.2160 / FVD 217.48 / KID 0.7191（明显过拟合 50 clips） |
| exp_006 | smoke：同 exp_005，patch 1×1×1（tokens 3900） | bs16，4k 步 | 2k: loss 0.4887 / CLIP 0.2194 / FVD 216.39 / KID 0.7053；4k 过拟合更重 0.6455 |

> FVD_r3d / KID 说明：`cd-fvd` 的 `FeatureStats + compute_fvd_from_stats`，特征用 torchvision
> 预训练 R3D-18（Kinetics-400，512 维，16 帧、112×112）。由于 `cd-fvd` 默认 I3D/VideoMAE
> 权重链接不可达，**绝对值不能与论文 I3D-FVD 直接比较**，只用于同一真实集下的相对比较。
> 参考：UCF101-51VA test（1,222 条）上随机抽 51 条真实视频 vs 全量真实集的噪声底：
> **FVD = 125.12 / KID = 0.0108**。
> 结果文件：`outputs/fvd_r3d_report.json`。

## 2. 质量诊断

### 2.1 画面与统计证据（exp_003 step 8000）

- 人工抽帧：`cello` 能辨认出大提琴/人物轮廓；`surfing` 只有海面纹理、没有人物/浪花结构；
  `eye makeup` 是暗色模糊团块；`dunk` 只有橙/绿色块的运动。总体：**类别级色块 + 模糊结构**。
- 统计（12 个生成 vs 12 个真实）：

| 指标 | 生成 | 真实 | 解读 |
|---|---|---|---|
| RGB 均值 / 标准差 | 77.6 / 57.7 | 81.2 / 72.1 | 生成对比度明显偏低、发灰 |
| 相邻帧 L1 差分 | 8.14 | 5.72 | 帧间变化更大，多为纹理/噪声抖动，不是连贯动作 |
| Laplacian 方差（清晰度/高频） | 908 | 621 | 高频更强是噪声/闪烁，不是细节更清晰 |

这是欠训练 flow/diffusion 模型的典型“**条件均值塌缩 + 采样高频噪声**”表现：结构被平均化
→ 模糊；细节靠采样噪声补 → 闪烁。

### 2.2 根因分析

1. **数据量与文本条件信息严重不足**
   - train 只有 **3,275 clips / 50 类**（约 64 clips/类，class 14 无训练样本），160×120、49 帧、
     10 fps；相对从零训练视频扩散模型（通常百万级 clips、100k–1M 优化步）非常小。
   - 文本只有 **class-level 句式**（每类 7 个同义改写，如 "a person applying eye makeup"），
     没有人物、背景、场景、镜头信息。真实视频里这些细节差异极大，模型无法从文本预测，
     **最优输出就是该类别的平均外观**（模糊的类别原型）。
   - Wan2.1 VAE 把 49×120×160 压到 **13×15×20 = 3,900 个 latent 数值**（时间 4×、空间 8×
     压缩），latent 分辨率低是硬瓶颈（VAE 重建约 34.9 dB）。
2. **训练预算/模型容量不足（underfit）**
   - flow loss：零速度基线约 `2*var+1 ≈ 2.48`（latent var=0.742）；exp_003 训到 8k 步降到
     0.289（降 88%），说明确实学到东西。但 class-level 条件模糊，剩余 loss 很大一部分是
     **不可约的条件不确定性**；曲线已趋平（exp_003 每 2k 步降幅 0.0216 → 0.0106 → 0.0038）。
   - 8k 个优化步对 flow matching 很少；92.7M 参数在视频扩散里也偏小。
   - 模型设计上可能拖后腿的点：
     - 时间条件是 **离散 `nn.Embedding(T_total=25/50)`**（t 量化到 25/50 个桶），不是连续
       sinusoidal/Fourier embedding；rectified flow 对 t 精度敏感；
     - 没有 adaLN/FiLM 调制，t 只作为 4 个 token 走 cross-attention，条件注入较弱；
     - 3 个注意力分支共享 1 个 FFN、输出求和，属于自创结构，尚未和标准 DiT/MMDiT 同预算对照；
     - patchify Conv3d `kernel_t=1`，没有时间维卷积；时间建模全靠全局 self-attention；
     - rectified flow 的 t 采样是 uniform，未使用 logit-normal / 高 t 加权等常用策略；
     - 评估采样使用 **online model 权重**（不是 EMA）；EMA decay=0.9999，8k 步时半衰期
       ~6931 步，EMA 本身也几乎没收敛（若要用 EMA 需调 decay 如 0.999 或 warmup）。
     - 采样固定 25 步 Euler + CFG 4.0，未扫 guidance/步数。
3. **评估口径放大了“差”**
   - **FVD 小样本偏差**：每个 checkpoint 只生成 51 个视频（每类 1 个）；从真实 test 集随机抽
     51 条与全量真实集算 FVD 就有 **125.12** 的噪声底，exp_003 的 182.4 只是噪声底的 1.46×。
   - **KID 更稳**：真实 51 vs 全量真实 KID=0.0108；exp_003 8k=0.179（约 16×），说明分布/多样性
     确实差距明显，但没有 FVD 显示的那么夸张。
   - FVD/KID 衡量**整体分布与多样性**，不衡量文本对齐；生成集是每类严格 1 条、类别均匀，
     真实 test 集类别频率与外观多样性不同，天然被 FVD/KID 惩罚。
   - CLIPScore 0.25（原始 cosine，CLIP ViT-B/32 常见范围 0.2–0.3；标准化 ≈ 0.63）不算极低，
     且只取 4 帧、class-level prompt 区分度有限。
   - 使用 R3D-18 而非标准 I3D 特征，绝对值不可与论文对比。

### 2.3 结论

**训练没有发散、loss 曲线正常，模型确实在学；当前瓶颈是数据+文本信息、训练步数/模型设计，
以及评估口径。** exp_003（d768 bs64 8k）目前最好，但离清晰、连贯、多样的文本条件视频仍有
很大差距；FVD 小样本噪声让数字看起来更夸张。

## 3. 改进建议（按优先级）

### P0 — 低成本、先验证（不改训练或改动很小）

1. **EMA / 权重对比**：检查 exp_003 best checkpoint 的 `ema` 权重采样质量（`evaluate_checkpoint`
   目前固定用 `model`）；对比 model vs EMA 的 KID/CLIP/画面。若要用 EMA，把 `ema_decay`
   从 0.9999 调到 0.999 左右（8k–20k 步尺度）。
2. **采样超参扫描**（exp_003 step 8000，不训练）：guidance scale ∈ {1, 2, 3, 4, 6}、
   Euler 步数 ∈ {25, 50, 100}；用固定多 seed 评估 KID / CLIP / 人工画面。CLI 参数已支持
   `--guidance-scale`、`--steps`。
3. **多 seed 评估 + 更稳的指标**：每类采 5–10 个 seed（255–510 个视频）再算 KID/FVD（方差
   大幅下降）；加 **51 类 zero-shot CLIP top-1/top-5/MRR**（用现有 `ClipImageEncoder`，
   几乎零成本）；加时序指标：相邻帧 CLIP cosine、Farneback 光流幅值、光流 warp MSE。
4. **连续时间 embedding**：把 `DiTCustom.step_embedding_fn` 从离散 `Embedding(T_total)`
   换成 sinusoidal/Fourier 连续 embedding（`T: [B] float` 直接用），预计对 flow 质量影响大。
5. **t 采样策略**：`RectifiedFlow.sample_timesteps` 增加 logit-normal / 高 t 加权选项
   （flow matching 文献常用，可改善样本质量）。
6. **修评估脚本兼容**：`cd-fvd` 与 scipy 1.18 的 `sqrtm(..., disp=False)` 不兼容，已在
   临时脚本里 wrap；后续可把 FVD 脚本整理进 `scripts/`。

### P1 — 训练 / 数据

7. **拉长训练**：exp_003 配置（d768/h12/kv6/bs64/lr3e-4/warmup300/cosine）从 8k 提到
   20k–32k 步（约 10–16 h），配合每步 `test/loss` 和每 2k eval 找最优；注意之前 DiT 基线在
   41k 步发散，需要监控 grad_norm（DiTCustom 目前稳定 ~0.1–0.2）。
8. **文本条件增强**：用 VLM（如 Qwen-VL / LLaVA）给每个 train clip 生成具体 caption
   （人物/动作/背景/镜头），重建 text cache；或至少给每类补充更细的 prompt 模板。
   class-level 文本 -> clip-level 文本可能是提升最明显的数据侧改动。
9. **数据扩充**：使用完整 UCF101（更多类/clip）或更多数据源；评估时用类匹配参考集
   （避免均匀 1 条/类 vs 真实类别频率不一致的偏差）。
10. **模型结构对照**：
    - 用 adaLN-Zero / FiLM 调制替代 t-token cross-attention（参考已有 `DiTBlock`）；
    - MMDiT 式 text/vision 统一序列注意力；
    - 时间维 patch/conv（patch_t>1）或加时序注意力先验；
    - 同预算（步数/样本量）下与标准 DiT 做严格对照实验。
11. **容量/显存**：d768 bs64 4.06 h/8k 步；可尝试 d1024 或更深层但需 grad_checkpoint + 显存
    预算；先做 P0 的连续 embedding/训练更久再看是否需要加宽。

### P2 — 评估规范

12. 固定报告组合：**KID（主，小样本稳）+ FVD（参考，注明特征提取器/样本量）+ CLIPScore +
    51 类 zero-shot 分类准确率 + 时序/运动指标 + 人工抽帧检查**；每项标注 n、seed、特征模型。
13. 如需标准 I3D-FVD：需要本地 `i3d_pretrained_400.pt`（50.9MB）或允许从 TATS 仓库下载。

## 4. 推荐实验路线

| 编号 | 内容 | 成本 | 目的 |
|---|---|---|---|
| exp_007 | 对 exp_003 best ckpt 做采样扫描：EMA vs model、guidance、steps、多 seed | ~1–2 h，无需训练 | 低成本确认采样/inference 还有多少提升空间；补齐评估指标 |
| exp_008 | 连续时间 embedding（d768 bs64 8k，其余同 exp_003） | ~4 h | 验证离散 t embedding 是否是主要瓶颈 |
| exp_009 | exp_003 配置延长到 20k–32k 步 | ~10–16 h | 验证训练步数/收敛收益 |
| exp_010 | clip-level caption 增强（VLM 标注）后重训 | 标注 + 4–8 h | 验证文本条件信息量是否是最大瓶颈 |
| exp_011 | 结构改进（adaLN/FiLM、时序 patch、MMDiT）短跑对照 | 4–8 h | 架构收益对照 |

## 5. 相关产物与命令

- 实验汇总：`outputs/exp_001_*`–`outputs/exp_006_*/`（`evals/history.json`、`test_loss_history.json`、
  `eval_best/`、`eval_final/`、`best.json`、`checkpoints/`、`tensorboard/`）
- FVD/KID 报告：`outputs/fvd_r3d_report.json`（评估脚本参考 `/tmp/eval_fvd_past.py`，可整理入
  `scripts/`；特征提取用 torchvision `r3d_18` Kinetics-400 权重）
- TensorBoard：`scripts/tensorboard.sh <exp_name>`（`loss` / `grad_norm` / `lr` / `eval/loss` /
  `eval/clip_score` / `test/loss`）
- 训练入口：`PYTHONPATH=. python experiments/exp_<NNN>_<name>.py`（遵循 README §6 实验规范：
  每 2k 步 eval/ckpt、过半步判 best、best/final 单独 eval、`test_loss_every=1`）
