# External review archive and response matrix

An external reviewer (ChatGPT-style code review, pasted in by the maintainer on
2026-12-07) audited the repository at commit `1602b6d`: README, model code,
flow-matching training code, data generation code and part of the test suite.

Scores given: engineering quality **8/10**, method fidelity **6/10**,
experimental credibility **6/10**.

The full review text is reproduced at the bottom of this file with all
substantive content unedited (LaTeX and markdown kept; the chat-export favicon
links and "GitHub+N" trace markers were dropped as export noise). The response
matrix below maps every actionable point to what was done in the fix round, or
to an explicit disclosure.

## Response matrix

### P0 - implementation correctness (all fixed)

| # | Review point | Response in fix round |
|---|---|---|
| P0-1 | XSA projection space: per-head vs concatenated hidden are "mathematically different operations"; asked for an independent math unit test plus a line-by-line cross-check against the paper formula and the official code | Fixed. `exclusive_self_attention` now operates on heads-first `(B, heads, T, head_dim)` tensors, applied to the joint attention output immediately after SDPA - the official call order (`model.py`). New tests: `test_xsa_matches_official_formula` (bit-equal against the verbatim official one-liner), `test_xsa_per_head_differs_from_concatenated` (pins that the two spaces give different numbers and that only the per-head variant is orthogonal to each head's own `v`), `test_xsa_joint_application_equals_split`, `test_xsa_idempotent` |
| P0-2 | `_decode` (post-loop stage C) received no padding mask while stages A/B did; asked for a padding-length invariance test on one caption | Fixed. `TextPreambleBlock.forward` and `_decode` take `attn_mask`; the forward pass builds a joint text+image mask before the preamble and passes it to every stage including all three `_decode` call sites. New test `test_padding_invariance`: same caption at three different padding lengths / pad-id fills gives identical image predictions (atol 1e-5). Note: the official T5 pipeline never pads, so masking is our addition for a fixed-length vocab, disclosed in `model.py` |
| P0-3 | Validation resampled `(t, eps)` each call so `L_val` mixes model change with sampling noise; asked for a fixed `D_val = {x_i, t_i, eps_i}` | Fixed. `evaluate_val` pins `(t, eps)` with `VAL_GEN_SEED = 999_002` via an explicit `torch.Generator`. New test `test_validate_is_strictly_fixed`: two `evaluate_val` calls on the same model give bit-identical losses |
| extra | Gate input space | Also cross-checked against official code: the gate is a sigmoid on the **normed block input** (per-head view), not on the pre-norm stream. Implemented accordingly in `_stream_attn` (`g_i = sigmoid(img_gate(ni))`), pinned by `test_xsa_and_gate_only_on_loop_blocks` and the gate-init tests |
| extra | PatchEmbed | Cross-checked against official `PatchEmbed`: `proj2(proj1(x))` with **no GELU** between the convs and `conv1(bias=False)`; our version had an extra GELU. Removed; disclosed in `model.py` docstring |

### P1 - experimental credibility (partially done; remainder needs authorized re-run)

| # | Review point | Status |
|---|---|---|
| P1-1 | Publish raw JSONs, configs, full logs | Done this round: `evidence/` contains every `summary.json`, `log.jsonl`, `metrics.json`, `captions.jsonl`, probe JSON, sweep metrics, all job logs and `summary_all.json`, plus the five regenerated figures and the six contact sheets. Checkpoints (~1.6 GB) excluded on purpose, disclosed in `evidence/README.md` |
| P1-2 | >= 3 seeds, same data/seeds across variants | Not done. All committed numbers come from a single seed per variant (paired by construction: same data order, same init seed rule). Requires an authorized 4090 re-run |
| P1-3 | Latency / peak VRAM / FLOPs | Not done in the committed round; `summary.json` carries wall-clock seconds per variant. To be added in the re-run |
| P1-4 | Re-run everything on fixed code | Pending user authorization (4090 training requires explicit approval). Until then `evidence/README.md` and the README state that all numbers predate the fix round |

### P2 - loop-state dynamics (not done; next research step)

The review's `r_k = ||dh_k|| / (||h_{k-1}|| + eps)` and
`c_k = cos(dh_k, dh_{k-1})` diagnostics are accepted as the correct next step.
The current probe (`probe.py`: position-probe R^2 + attention write ratio) is a
coarser version of the same idea; the `r_k/c_k` pair will be added in the
re-run round. Not claimed anywhere in this repo yet.

### Scope / positioning points (accepted)

| Point | Response |
|---|---|
| "Adaptive Loop not implemented" | Correct, out of scope for a mechanism-level repro; disclosed in README limitations |
| Task is too simple; this validates that the mechanisms *run* and show analogous behavior, not paper-level T2I performance | Accepted verbatim; the README frames the repo as a **mechanism-level** reproduction, and this archive repeats it |
| "Cannot conclude XSA is universally better than Gated" | Accepted; README wording corrected accordingly (the previous "gated stays flat and low" phrasing is gone; `evidence` shows gated total-match *rises* with loops 0.023 -> 0.117) |
| Keep failed experiments visible (naive loop, gated degeneration) | Kept; this is the point of `evidence/` |

## Verbatim review (unedited)

```text
我看完了这个仓库的 README、核心模型代码、Flow Matching 训练代码、数据生成代码和部分测试。

**结论：这是一个质量不错的、具有研究意识的 Looped-DiT 小规模独立复现，但还不能称为论文完整复现。**

它最值得肯定的地方不是跑出了多高的生成指标，而是做了比较完整的实验拆解：共享权重、循环深度监督、XSA、Gated Attention、参数量对照、表示探针，而且主动披露了实验失败。

不过，代码中也有值得优先修正的问题。

## **1. 整体评分**

**工程实现质量**

# **8/10**

**论文方法复现忠实度**

# **6/10**

**实验结论可信度**

# **6/10**

这是基于当前公开代码和实验记录的代码审查评分，不是运行代码后的独立复测成绩。

| 维度               | 评价            |
| ---------------- | ------------- |
| 论文理解             | 较好            |
| 架构实现             | 基本正确          |
| Deep Supervision | 实现了核心机制       |
| XSA              | 有实现，但需要核对数学定义 |
| Flow Matching    | 基本正确          |
| 实验设计             | 比较完整          |
| 测试体系             | 有基础覆盖         |
| 结果可审计性           | 不足            |

## **2. 实现了论文的哪些核心机制？**

原论文是 [Looped Diffusion Transformer](https://arxiv.org/abs/2609.40305?utm_source=chatgpt.com)，官方实现为 [OpenSenseNova/Looped-DiT](https://github.com/OpenSenseNova/Looped-DiT?utm_source=chatgpt.com)。

核心思想是：

\\[ h^{(0)}=A(h\_{\mathrm{in}}) \\]

\\[ h^{(r)}=B\_\theta(h^{(r-1)}) \\]

\\[ \hat{x}\_0=C(h^{(N)}) \\]

其中 B 使用共享参数，反复计算。

你的实现对应关系：

| 论文机制             | 仓库实现                       | 评价                 |
| ---------------- | -------------------------- | ------------------ |
| MMDiT            | `model.py`                 | 有双流结构、联合 Attention |
| Shared Loop      | `loop_blocks`              | 正确实现权重共享           |
| Deep Supervision | `deep_supervision_loss`    | 实现 final+mean      |
| XSA              | `exclusive_self_attention` | 需要进一步核对            |
| Gated Attention  | `img_gate/txt_gate`        | 有实现                |
| Flow Matching    | `diffusion.py`             | 基本正确               |
| Euler Sampling   | `euler_sample`             | 有实现                |
| Adaptive Loop    | 未实现                        | 缺失                 |

共享循环部分的代码结构比较清晰：

```
for r in range(1, n_loops + 1):    if self.cfg.share_loop_weights:        blocks = self.loop_blocks    for blk in blocks:        img, txt = _forward_block(            blk, img, txt, ...        )
```

这正确表达了参数共享：

\\[ \theta_1=\theta_2=\cdots=\theta_N \\]

但注意，**参数共享不意味着计算量不增加**。循环次数增加，前向计算量也随之增加。

## **3. 我发现的三个重要问题**

### **问题一：XSA 的投影维度可能与论文定义不一致**

这是我最希望优先核查的地方。

当前实现：

```
a_i = a_i.transpose(1, 2).reshape(b, si, self.hidden)a_i = exclusive_self_attention(    a_i,    vi.reshape(b, si, self.hidden))
```

也就是先把多个 Attention Head 拼接成一个 hidden 向量，再做投影。

对应数学形式：

\\[ G=I-\hat v\hat v^\top \\]

\\[ a'=Ga \\]

但论文中的 XSA 是对 Attention 更新进行调制。需要核对其定义究竟是在每个 head 的特征空间分别执行投影，还是在拼接后的 hidden 空间执行。

如果是逐 head：

\\[ a'\_h= a_h- \frac{a_h^\top v_h}{\\|v_h\\|^2}v_h \\]

那么当前实现：

\\[ a'= a- \frac{a^\top v}{\\|v\\|^2}v \\]

与它并不等价。

这不是简单的代码风格差异，而是数学运算空间不同。

建议做一个独立的数学单元测试，同时与论文公式和官方代码逐项对照。

### **问题二：Post-loop 解码没有传入 Padding Mask**

我发现一个值得优先修复的地方。

当前 `_decode()`：

```
mask = Noneimg, txt = self._run_stage(    self.post_blocks,    img, txt,    img_cos, img_sin,    txt_cos, txt_sin,    mask, None, "c")
```

但前面 A 和 B 阶段已经构造了文本 Padding Mask。

这意味着：

- 前面的阶段会屏蔽 PAD Token。
- Post-loop 阶段却允许图像 Token 读取所有文本 Token。
- 填充位置的文本表示也可能参与图像特征更新。

尤其是你的文本长度固定为 12，而实际句子长度不固定。

例如：

```
a picture of two red circles
```

剩余位置都是 PAD。

如果 Post-loop 阶段不屏蔽 PAD，模型就可能从填充位置读取无意义的表示。

建议改为：

```
def _decode(..., attn_mask=None):    ...
```

在每次解码时传入对应的 Mask。

还要增加一个测试：同一条 Caption，分别采用不同 Padding 长度，图像预测应当保持一致（在合理数值误差内）。

这个问题值得优先处理。

### **问题三：验证集不是严格固定的**

当前：

```
t = sample_t(x.shape[0], device)x_t, _ = make_noisy(x, t)
```

每次验证都会重新采样：

- 时间步 \\(t\\)
- 高斯噪声 \\(\epsilon\\)

因此：

\\[ L\_{\mathrm{val}}^{(1)} \neq L\_{\mathrm{val}}^{(2)} \\]

其中既有模型变化，也有采样随机性。

这会影响不同实验组的公平比较。

建议固定验证集：

\\[ \mathcal D\_{\mathrm{val}} = \\{x_i,t_i,\epsilon_i\\}\_{i=1}^{N} \\]

所有模型、所有 checkpoint 使用相同的验证噪声和时间步。

这样才能更可靠地判断：

\\[ \Delta L\_{\mathrm{val}} = L\_{\mathrm{val}}^{\mathrm{baseline}} - L\_{\mathrm{val}}^{\mathrm{looped}} \\]

## **4. 实验结果到底说明了什么？**

你的 README 公布了以下结果：

RTX 4090 · 11.2M 参数 · 4000 Steps · Batch 64

| 实验               | Validation Loss | Total Match |
| ---------------- | --------------- | ----------- |
| Single           | 0.1725          | 0.141       |
| Deeper           | 0.1452          | 0.266       |
| Naive Loop       | 0.1808          | 0.099       |
| Deep Supervision | 0.1594          | 0.203       |
| Full（DS+XSA）     | 0.1689          | 0.297       |
| Gated            | 0.1497          | 0.057       |

我认为这组实验有三个值得研究的现象。

**现象 A：Naive Loop 比 Single 差。**

\\[ 0.1725\rightarrow0.1808 \\]

这与原论文的核心观察一致：单纯重复共享 Transformer Block 不一定改善生成效果。

**现象 B：Deep Supervision 改善了生成任务表现。**

Total Match：

\\[ 0.099\rightarrow0.203 \\]

这是一个有价值的实验结果。

**现象 C：Gated Attention 出现了退化。**

Total Match 只有：

\\[ 0.057 \\]

README 还报告 Gated 的更新门接近关闭。

这恰好说明：Attention 更新幅度小，不代表模型效果好。

不过，不能据此得出 XSA 一定优于 Gated 的普遍结论。因为这是一个很小的模型、很小的数据集和有限训练预算下的观察。

## **5. 最大的问题：当前任务过于简单**

原论文：

- 512×512 图像
- T5-XXL 文本编码器
- 260M 参数
- 17 个独立 MMDiT Block
- 6/5/6 结构
- 4 次循环
- 多个真实文生图 Benchmark

你的实现：

- 64×64 图像
- 18 个词的固定词表
- 手工模板 Caption
- 11.2M 参数
- 2/2/2 结构
- 4 次循环
- 程序生成的圆形、方形和颜色组合

这些偏差在 README 中已经主动披露。

这意味着你验证的是：

> 在一个可控的合成图像任务中，Looped DiT 的核心机制是否能够运行，以及能否观察到类似的行为。

而不是：

> Looped DiT 能否在真实文生图任务中复现论文的性能优势。

这两个研究目标必须严格区分。

## **6. 下一步应该怎么改？**

我建议按照以下优先级推进。

## **P0：实现正确性**

1. 核对 XSA 的逐 Head 数学实现。
2. 修复 Post-loop Padding Mask。
3. 固定验证噪声和时间步。
4. 增加独立的 XSA 数学性质测试、Mask 不变性测试。

## **P1：实验可信度**

1. 至少 3 个随机种子。
2. 所有变体使用相同训练数据和随机种子。
3. 公开原始 JSON、Checkpoint、配置和完整日志。
4. 报告实际推理延迟、峰值显存和 FLOPs。

## **P2：数学研究**

1. 分析不同循环深度下的状态变化。
2. 分析 XSA 对状态更新范数的影响。
3. 分析循环深度与外部 Denoising Steps 的计算分配。
4. 研究 Adaptive Loop 和动态循环步长。

## **7. 我认为最值得补充的实验**

你现在有一个很好的基础，可以继续研究一个更深入的问题：

**循环计算究竟是在不断提取新信息，还是在重复变换已有表示？**

定义相邻循环的状态变化：

\\[ \Delta h_k=h_k-h\_{k-1} \\]

计算：

\\[ r_k= \frac{\\|\Delta h_k\\|\_2} {\\|h\_{k-1}\\|\_2+\epsilon} \\]

以及：

\\[ c_k= \frac{ \langle \Delta h_k,\Delta h\_{k-1}\rangle }{ \\|\Delta h_k\\|\_2 \\|\Delta h\_{k-1}\\|\_2+\epsilon } \\]

分别表示：

- \\(r_k\\)：每轮更新的相对幅度。
- \\(c_k\\)：连续两轮更新方向的一致性。

然后研究：

| 现象                    | 可能解释             |
| --------------------- | ---------------- |
| \\(r_k\\) 逐渐下降        | 状态趋于稳定           |
| \\(c_k\\) 接近 1        | 更新方向持续一致         |
| \\(c_k\\) 接近 -1       | 更新方向反复振荡         |
| Loss 下降但 Grounding 不变 | 数值拟合改善，不代表语义能力改善 |
| \\(r_k\\) 很小但质量下降     | 可能出现过度平滑或表示退化    |

注意：这些指标只能帮助诊断，不能单独证明收敛或语义推理。

## **最终判断**

这个仓库有一个很好的特点：**它没有为了证明论文正确而隐藏失败实验。**

尤其是：

- Naive Loop 失败；
- Gated Attention 退化；
- 推理深度增加没有稳定收益；
- 生成质量仍然较低。

这些结果都保留了。

但当前最大的研究短板是：数学实现还需要逐项核对，实验规模还不足以支撑论文级结论，原始日志也没有全部进入仓库。

**我建议把它定位为 Looped-DiT 的机制级复现，而不是性能级复现。**

如果要进一步提高研究价值，下一步不要急着扩大模型，而是先把 XSA、Mask、固定验证集三个问题修好，再做循环状态动力学分析。

论文和代码：

- [Looped-DiT 原论文](https://arxiv.org/abs/2609.40305?utm_source=chatgpt.com)
- [官方实现](https://github.com/OpenSenseNova/Looped-DiT?utm_source=chatgpt.com)
- [你的 looped-dit-repro 仓库](https://github.com/zhangjianbang-nb/looped-dit-repro?utm_source=chatgpt.com)

这次审查也延续了你之前提出的 Paper Bench 标准：论文理解、公式正确性、代码位置、实验结果必须形成可追溯链条。
```