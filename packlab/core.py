"""NumPy 实跑的单头因果注意力实验核心（分块流式训练版）。

模型（小而真实，便于核对）：

.. math::
    x_t &= E[token_t] + PE_{pos(t)} \\\\
    Q,K,V &= xW_q, xW_k, xW_v \\\\
    A &= \\operatorname{softmax}(QK^T/\\sqrt d + M) \\\\
    h_t &= (A V)_t W_o \\\\
    z_t &= h_t W_{out} + b_{out}

只有词元预测层 ``W_out (d×V)`` 与 ``b_out (V)`` 参与训练；嵌入、位置编码与
``Wq/Wk/Wv/Wo`` 全部冻结。三条跑法共享同一初始权重，对整组所有有效下一词元
位置取全局平均交叉熵，只做一次 SGD。

本版新增**分块流式注意力**：整行的 ``R×R`` 注意力矩阵不再一次性驻留内存，
而是按训练员设置的**暂存上限**切成 ``br×bc`` 的分数块 + 权重块。单行注意力
分两遍计算（pass 1 求每行的 softmax 归一化常数；pass 2 重算分数块得到注意力
权重并累加输出），因此每块 QK 分数被实算两次——**重算也计入**实算量，并受
本次训练的**总 QK 实算上限**约束。下一次分块计算若会突破上限，立即抛出
:class:`ComputeLimitError` 停止训练，不产生部分更新。

三条执行路径数学等价、执行结构不同：

* ``per_doc`` 逐篇独立计算（参照基准）：每篇一个 L×L 因果注意力；
* ``packed``  拼接组批：多篇拼进同一行，用“同篇 + 局部因果”块掩码做 R×R
  注意力（跨篇块照常算出后掩码为零），位置按篇从 0 重新计数；
* ``padded`` 补齐基线：每篇独立成行并在右侧补齐到微批上限 cap，用 padding
  掩码屏蔽补位键，用来量化“短文补齐”多算的注意力分数。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from . import config
from .packing import PackingPlan, pack_documents
from .tokens import (
    ComputeLimitError,
    ExperimentConfig,
    LabError,
    ScratchLimitError,
)


NEG_INF = -np.inf

#: 一块布尔分块掩码：给定行的 [i0,i1) 与列的 [j0,j1) 返回 (i1-i0, j1-j0) 掩码。
BlockMask = Callable[[int, int, int, int], np.ndarray]


# --------------------------------------------------------------------------- #
# 基础数值工具
# --------------------------------------------------------------------------- #
def softmax_rows(scores: np.ndarray) -> np.ndarray:
    """按行稳定 softmax；调用方保证每行至少有一个有限（未掩码）元素。"""
    m = np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores - m)
    return exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)


def sinusoidal_positions(max_len: int, d: int) -> np.ndarray:
    """标准正弦位置编码 ``PE[pos, 2i]=sin(pos/10000^{2i/d})``。"""
    pe = np.zeros((max_len, d), dtype=np.float64)
    if max_len <= 0 or d <= 0:
        return pe
    half = (d + 1) // 2
    pos = np.arange(max_len, dtype=np.float64)[:, None]
    div_term = np.exp(
        -math.log(10000.0) * np.arange(half, dtype=np.float64) / d
    )
    angles = pos * div_term[None, :]
    pe[:, 0::2] = np.sin(angles)
    if d >= 2:
        pe[:, 1::2] = np.cos(angles[:, : d // 2])
    return pe


# --------------------------------------------------------------------------- #
# 权重：同一初始权重被三条路径共享
# --------------------------------------------------------------------------- #
@dataclass
class ModelWeights:
    vocab_size: int
    d: int
    seed: int
    max_pos: int
    embed: np.ndarray          # (V, d) 冻结词嵌入
    pos: np.ndarray            # (max_pos, d) 固定正弦位置编码
    wq: np.ndarray             # (d, d) 冻结
    wk: np.ndarray             # (d, d) 冻结
    wv: np.ndarray             # (d, d) 冻结
    wo: np.ndarray             # (d, d) 冻结注意力输出投影
    w_out0: np.ndarray         # (d, V) 词元预测层初始权重（训练对象）
    b_out0: np.ndarray         # (V,)   词元预测层初始偏置（训练对象）
    attn_scale: float

    @classmethod
    def create(cls, cfg: ExperimentConfig, max_pos: int) -> "ModelWeights":
        rng = np.random.default_rng(cfg.seed)
        d = cfg.d_model
        embed = rng.normal(0.0, 0.1, size=(cfg.vocab_size, d))
        pos = sinusoidal_positions(max_pos, d)
        qkv_scale = 1.0 / math.sqrt(d)
        wq = rng.normal(0.0, qkv_scale, size=(d, d))
        wk = rng.normal(0.0, qkv_scale, size=(d, d))
        wv = rng.normal(0.0, qkv_scale, size=(d, d))
        wo = rng.normal(0.0, 0.1, size=(d, d))
        # 预测层小初始值 + 零偏置，让第一步 softmax 接近均匀，梯度尺度稳定。
        w_out0 = rng.normal(0.0, 0.05, size=(d, cfg.vocab_size))
        b_out0 = np.zeros(cfg.vocab_size, dtype=np.float64)
        return cls(
            vocab_size=cfg.vocab_size,
            d=d,
            seed=cfg.seed,
            max_pos=max_pos,
            embed=embed,
            pos=pos,
            wq=wq,
            wk=wk,
            wv=wv,
            wo=wo,
            w_out0=w_out0,
            b_out0=b_out0,
            attn_scale=1.0 / math.sqrt(d),
        )


def attention_forward(
    x: np.ndarray, w: ModelWeights, blocked: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """未分块的单头因果注意力前向（仅供小规模核对 / 自测使用）。

    主训练路径使用 :func:`chunked_attention_row`；本函数保留为数值参照。

    参数
    ----
    x : (L, d) 已加位置编码的输入。
    blocked : (L, L) 布尔矩阵，``True`` 的 QK 分数在 softmax 前屏蔽。

    返回
    ----
    h : (L, d) 注意力输出（经冻结的 ``Wo``）。
    attn : (L, L) softmax 注意力权重（被屏蔽位置恰为 0）。
    """
    q = x @ w.wq
    k = x @ w.wk
    v = x @ w.wv
    scores = (q @ k.T) * w.attn_scale  # (L, L)，QK^T 实算分数
    scores[blocked] = NEG_INF
    attn = softmax_rows(scores)
    ctx = attn @ v
    h = ctx @ w.wo
    return h, attn


def prediction_loss_grad(
    hidden: np.ndarray,
    targets: np.ndarray,
    w_head: np.ndarray,
    b_head: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """词元预测层的全局平均交叉熵与解析梯度。

    ``hidden`` 的每一行对应一个“参与预测”的位置（位置 t 预测词元 t+1），
    ``targets`` 是对应的下一词元 id。损失对全部预测位置取算术平均，因此
    尾批更短只会减少参与平均的词元数，不会被补齐位置稀释或重复计数。
    """
    m = hidden.shape[0]
    if m == 0:
        raise LabError("没有任何参与下一词元预测的位置：至少需要一篇长度 >= 2 的序列。")
    logits = hidden @ w_head + b_head  # (M, V)

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_norm = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_probs = shifted - log_norm
    row_idx = np.arange(m)
    ce = -log_probs[row_idx, targets]
    loss = float(ce.mean())  # 实际参与预测的词元取平均

    probs = np.exp(log_probs)
    d_logits = probs
    d_logits[row_idx, targets] -= 1.0
    d_logits /= m  # 均值损失 -> 梯度同样除以 M
    grad_w = hidden.T @ d_logits
    grad_b = d_logits.sum(axis=0)
    return loss, grad_w, grad_b, logits


def sgd_step(
    w0: np.ndarray, b0: np.ndarray, grad_w: np.ndarray, grad_b: np.ndarray, lr: float
) -> tuple[np.ndarray, np.ndarray]:
    """整组唯一的一次参数更新（返回新数组，不改动初始权重）。"""
    return w0 - lr * grad_w, b0 - lr * grad_b


# --------------------------------------------------------------------------- #
# 暂存与实算预算
# --------------------------------------------------------------------------- #
def choose_block_shape(row_len: int, budget: int) -> tuple[int, int]:
    """在暂存上限内选一个尽量方正的分块 ``(br, bc)``。

    暂存口径：一个分块里**同时**存放的注意力分数块与注意力权重块，共
    ``2 * br * bc`` 个 float64 元素。先按正方形（``br = bc``）求出最大边长，
    再用剩余预算把列方向补齐（行方向优先小一些，便于列覆盖整行）。
    """
    if row_len <= 0:
        return 1, 1
    if budget < 2:
        raise ScratchLimitError(
            f"暂存上限 {budget} 个元素不足以同时存放 1 个注意力分数和 1 个权重元素"
            f"（每块至少需要 2 个）；请把暂存上限调到至少 2。",
            scratch_budget=budget,
        )
    side = max(1, int(math.floor(math.sqrt(budget / 2.0))))
    br = min(row_len, side)
    bc = min(row_len, max(1, budget // (2 * br)))
    return br, bc


@dataclass
class ComputeTracker:
    """本次训练的 QK 实算账本：跨方法累计，**重算也计入**。"""

    limit: int
    used: int = 0
    per_method: dict[str, int] = field(default_factory=dict)
    completed_methods: list[str] = field(default_factory=list)

    def charge(self, elements: int, method: str, *, block: str = "") -> None:
        if self.used + elements > self.limit:
            raise ComputeLimitError(
                (
                    f"下一次分块计算将新增 {elements:,} 个 QK 元素，累计达到 "
                    f"{self.used + elements:,}，超过本次训练的总 QK 实算上限 "
                    f"{self.limit:,}（含重算）；已停止本次训练，不会产生新的更新。"
                    f"请调大“QK 实算总上限”或减小 cap / 篇数 / 序列长度后重试。"
                ),
                method=method,
                used_entries=int(self.used),
                next_entries=int(elements),
                would_be_total=int(self.used + elements),
                qk_budget=int(self.limit),
                block=block,
                completed_methods=list(self.completed_methods),
            )
        self.used += int(elements)
        self.per_method[method] = self.per_method.get(method, 0) + int(elements)

    def mark_completed(self, method: str) -> None:
        self.completed_methods.append(method)


@dataclass
class ScratchStats:
    """单个跑法实际达到的暂存峰值（分数 + 权重块元素数）。"""

    budget: int
    peak_elements: int = 0
    block_rows: int = 0
    block_cols: int = 0

    def note_block(self, rows: int, cols: int) -> None:
        elements = 2 * int(rows) * int(cols)  # 分数块 + 权重块同时驻留
        if elements > self.budget:
            raise ScratchLimitError(
                (
                    f"分块需要同时存放 {elements:,} 个注意力分数/权重元素，"
                    f"超过暂存上限 {self.budget:,}；请调大暂存上限。"
                ),
                scratch_budget=int(self.budget),
                block_elements=int(elements),
            )
        if elements > self.peak_elements:
            self.peak_elements = elements
            self.block_rows = int(rows)
            self.block_cols = int(cols)


# --------------------------------------------------------------------------- #
# 分块流式单行注意力
# --------------------------------------------------------------------------- #
def chunked_attention_row(
    x: np.ndarray,
    w: ModelWeights,
    row_len: int,
    mask_for_block: BlockMask,
    tracker: ComputeTracker,
    scratch: ScratchStats,
    method: str,
    *,
    cross_mask_for_block: BlockMask | None = None,
) -> dict[str, Any]:
    """按暂存上限分块计算一行的注意力输出（两遍：归一化常数 + 重算取权重）。

    返回 ``h``（row_len×d）以及实算 / 边界统计。整行的 Q,K,V 向量张量仍
    按行驻留（不属于“分数/权重”暂存口径），``R×R`` 分数/权重矩阵则从不
    整体驻留。

    每一块在 pass 1 求 max/sum，在 pass 2 重算同一批 QK 分数以得到权重并
    累加 ``attn @ V``；因此每块 QK 元素实算两次，两遍都计入账本。
    """
    q = x @ w.wq  # (row_len, d)
    k = x @ w.wk
    v = x @ w.wv
    br, bc = choose_block_shape(row_len, scratch.budget)
    scale = w.attn_scale

    # ---------------- pass 1：流式求每行的 softmax 归一化常数 ------------- #
    row_max = np.full(row_len, NEG_INF, dtype=np.float64)
    row_sum = np.zeros(row_len, dtype=np.float64)
    first_pass_entries = 0

    for i0 in range(0, row_len, br):
        i1 = min(i0 + br, row_len)
        m = np.full(i1 - i0, NEG_INF, dtype=np.float64)
        lsum = np.zeros(i1 - i0, dtype=np.float64)
        block = f"Q[{i0}:{i1}]"
        for j0 in range(0, row_len, bc):
            j1 = min(j0 + bc, row_len)
            rows, cols = i1 - i0, j1 - j0
            tracker.charge(rows * cols, method, block=f"{block}×K[{j0}:{j1}]")
            scratch.note_block(rows, cols)
            first_pass_entries += rows * cols

            scores = (q[i0:i1] @ k[j0:j1].T) * scale
            allowed = mask_for_block(i0, i1, j0, j1)
            scores = np.where(allowed, scores, NEG_INF)

            block_max = np.max(scores, axis=1)  # 无允许列时仍为 -inf
            new_m = np.maximum(m, block_max)
            valid = new_m > NEG_INF  # 已见过至少一个允许位置的行
            fac = np.zeros_like(new_m)
            fac[valid] = np.exp(m[valid] - new_m[valid])
            with np.errstate(invalid="ignore"):
                block_exp = np.exp(scores - new_m[:, None])
            block_exp[~allowed] = 0.0
            block_exp[~valid, :] = 0.0
            lsum = lsum * fac + block_exp.sum(axis=1)
            m = np.where(valid, new_m, NEG_INF)
        row_max[i0:i1] = m
        row_sum[i0:i1] = lsum

    # ---------------- pass 2：重算分数块 -> 权重 -> 累加输出 ------------- #
    ctx = np.zeros((row_len, w.d), dtype=np.float64)
    cross_max = 0.0
    cross_sum = 0.0
    cross_entries = 0
    recompute_entries = 0
    allowed_total = 0

    for i0 in range(0, row_len, br):
        i1 = min(i0 + br, row_len)
        mm = row_max[i0:i1][:, None]
        ll = row_sum[i0:i1][:, None]
        for j0 in range(0, row_len, bc):
            j1 = min(j0 + bc, row_len)
            rows, cols = i1 - i0, j1 - j0
            tracker.charge(rows * cols, method, block=f"{i0}:{i1}×{j0}:{j1} (recompute)")
            scratch.note_block(rows, cols)
            recompute_entries += rows * cols

            scores = (q[i0:i1] @ k[j0:j1].T) * scale
            allowed = mask_for_block(i0, i1, j0, j1)
            scores = np.where(allowed, scores, NEG_INF)
            with np.errstate(invalid="ignore"):
                weights = np.exp(scores - mm) / ll
            weights[~allowed] = 0.0
            allowed_total += int(allowed.sum())
            ctx[i0:i1] += weights @ v[j0:j1]

            if cross_mask_for_block is not None:
                cross = cross_mask_for_block(i0, i1, j0, j1)
                n_cross = int(cross.sum())
                if n_cross:
                    cross_entries += n_cross
                    vals = weights[cross]
                    cross_max = max(cross_max, float(vals.max()))
                    cross_sum += float(vals.sum())

    h = ctx @ w.wo  # (row_len, d)
    return {
        "h": h,
        "first_pass_entries": first_pass_entries,
        "recompute_entries": recompute_entries,
        "surviving_pairs": allowed_total,
        "cross_max_attn": cross_max,
        "cross_entries": cross_entries,
        "cross_attn_sum": cross_sum,
        "block_rows": br,
        "block_cols": bc,
        "scratch_peak": scratch.peak_elements,
    }


# --------------------------------------------------------------------------- #
# 单条跑法结果
# --------------------------------------------------------------------------- #
@dataclass
class MethodResult:
    method: str
    label: str
    loss: float
    n_predict: int
    first_pass_entries: int       # 第一遍实际算过的 QK 元素
    recompute_entries: int        # 第二遍重算的 QK 元素（同样计入实算）
    surviving_pairs: int          # 掩码后保留（softmax 实际加权）的分数对数
    dense_entries: int            # 若不考虑分块、整行稠密矩阵的 R² 总量
    scratch_peak: int             # 实际暂存峰值（分数 + 权重元素）
    scratch_budget: int
    block_rows: int
    block_cols: int
    w_new: np.ndarray
    b_new: np.ndarray
    grad_w: np.ndarray
    grad_b: np.ndarray
    pred_targets: np.ndarray
    pred_hidden: np.ndarray
    pred_logits: np.ndarray
    boundary_max_cross_attn: float = 0.0
    artifacts: dict[str, Any] = field(default_factory=dict)

    @property
    def computed_qk_entries(self) -> int:
        """本次训练该跑法实际执行的 QK 元素数（两遍都算，重算计入）。"""
        return int(self.first_pass_entries + self.recompute_entries)

    @property
    def masked_entries(self) -> int:
        """第一遍算出但被掩码掉的元素（不在 softmax 中加权）。"""
        return int(self.first_pass_entries - self.surviving_pairs)

    def score_counts(self) -> dict[str, int]:
        return {
            "computed_qk_entries": self.computed_qk_entries,
            "first_pass_entries": int(self.first_pass_entries),
            "recompute_entries": int(self.recompute_entries),
            "surviving_pairs": int(self.surviving_pairs),
            "masked_entries": self.masked_entries,
        }


def _finalise(
    method: str,
    label: str,
    hidden: np.ndarray,
    targets: np.ndarray,
    w: ModelWeights,
    lr: float,
    *,
    first_pass: int,
    recompute: int,
    surviving: int,
    dense: int,
    scratch: ScratchStats,
    boundary_max: float = 0.0,
    artifacts: dict[str, Any] | None = None,
) -> MethodResult:
    loss, grad_w, grad_b, logits_parts = _build_prediction(
        hidden, targets, w.w_out0, w.b_out0,
        # 预测张量不属于“分数 + 权重”暂存口径，用固定的小分块避免 M×V 峰值。
        max(config.DEFAULT_SCRATCH_BUDGET, 4_096),
    )
    w_new, b_new = sgd_step(w.w_out0, w.b_out0, grad_w, grad_b, lr)
    return MethodResult(
        method=method,
        label=label,
        loss=loss,
        n_predict=int(targets.shape[0]),
        first_pass_entries=int(first_pass),
        recompute_entries=int(recompute),
        surviving_pairs=int(surviving),
        dense_entries=int(dense),
        scratch_peak=int(scratch.peak_elements),
        scratch_budget=int(scratch.budget),
        block_rows=int(scratch.block_rows),
        block_cols=int(scratch.block_cols),
        w_new=w_new,
        b_new=b_new,
        grad_w=grad_w,
        grad_b=grad_b,
        pred_targets=targets,
        pred_hidden=hidden,
        # logits 按行块保存，拼接后与一次性计算的 (M, V) 相同。
        pred_logits=np.concatenate(logits_parts, axis=0),
        boundary_max_cross_attn=float(boundary_max),
        artifacts=artifacts or {},
    )


def _causal_mask(i0: int, i1: int, j0: int, j1: int) -> np.ndarray:
    return i0 + np.arange(i1 - i0)[:, None] >= j0 + np.arange(j1 - j0)[None, :]


def _build_prediction(
    hidden: np.ndarray,
    targets: np.ndarray,
    w_head: np.ndarray,
    b_head: np.ndarray,
    chunk_budget: int,
) -> tuple[float, np.ndarray, np.ndarray]:
    """按行块计算预测层损失与梯度，控制 logits/probs 等中间张量的峰值。

    ``hidden`` 为 (M, d)、``targets`` 为 (M,)。梯度是**精确**的全局平均
    （每个分块按全局 M 归一化后累加），与一次性矩阵乘法的数学结果一致；
    只有 BLAS 分块顺序带来的末位浮点舍入不同，远小于 1e-8 容差。
    """
    m = hidden.shape[0]
    if m == 0:
        raise LabError("没有任何参与下一词元预测的位置：至少需要一篇长度 >= 2 的序列。")
    v = w_head.shape[1]
    max_rows = max(1, (max(2, chunk_budget) // 2) // max(v, 1))
    grad_w = np.zeros_like(w_head)
    grad_b = np.zeros_like(b_head)
    total_ce = 0.0
    logits_parts: list[np.ndarray] = []

    for r0 in range(0, m, max_rows):
        r1 = min(r0 + max_rows, m)
        hb = hidden[r0:r1]
        tb = targets[r0:r1]
        logits = hb @ w_head + b_head  # (rows, V)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        log_norm = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        log_probs = shifted - log_norm
        row_idx = np.arange(r1 - r0)
        total_ce += float((-log_probs[row_idx, tb]).sum())

        probs = np.exp(log_probs)
        probs[row_idx, tb] -= 1.0
        probs /= m  # 均值损失 -> 梯度除以全局 M
        grad_w += hb.T @ probs
        grad_b += probs.sum(axis=0)
        logits_parts.append(logits)

    loss = total_ce / float(m)  # 实际参与预测的词元取全局平均
    return loss, grad_w, grad_b, logits_parts


# --------------------------------------------------------------------------- #
# 跑法一：逐篇计算（参照基准）
# --------------------------------------------------------------------------- #
def run_per_document(
    docs: list[np.ndarray],
    w: ModelWeights,
    lr: float,
    tracker: ComputeTracker,
    scratch: ScratchStats,
) -> MethodResult:
    """每篇单独跑 L×L 因果注意力（分块流式），再合并预测位置做一次更新。"""
    hidden_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    first_pass = recompute = surviving = dense = 0

    for tokens in docs:
        length = int(tokens.shape[0])
        x = w.embed[tokens] + w.pos[:length]  # 每篇位置都从 0 起算
        art = chunked_attention_row(
            x, w, length, _causal_mask, tracker, scratch, "per_doc"
        )
        first_pass += art["first_pass_entries"]
        recompute += art["recompute_entries"]
        surviving += art["surviving_pairs"]
        dense += length * length
        if length >= 2:
            # 位置 0..L-2 的输出预测 tokens[1..L-1]；末位没有篇内下一词元。
            hidden_parts.append(art["h"][: length - 1])
            target_parts.append(tokens[1:])

    hidden = np.concatenate(hidden_parts, axis=0)
    targets = np.concatenate(target_parts).astype(np.int64)
    tracker.mark_completed("per_doc")
    return _finalise(
        "per_doc", "逐篇计算（参照）", hidden, targets, w, lr,
        first_pass=first_pass, recompute=recompute, surviving=surviving,
        dense=dense, scratch=scratch,
    )


# --------------------------------------------------------------------------- #
# 跑法二：多篇拼接进同一输入行 + 块因果掩码
# --------------------------------------------------------------------------- #
def packed_row_masks(seg_id: np.ndarray, local_pos: np.ndarray) -> tuple[BlockMask, BlockMask]:
    """返回拼接行的 ``(允许块掩码, 跨篇块掩码)``。"""

    def allowed(i0: int, i1: int, j0: int, j1: int) -> np.ndarray:
        si = seg_id[i0:i1][:, None]
        sj = seg_id[None, j0:j1]
        li = local_pos[i0:i1][:, None]
        lj = local_pos[None, j0:j1]
        return (si == sj) & (li >= lj)

    def cross(i0: int, i1: int, j0: int, j1: int) -> np.ndarray:
        return seg_id[i0:i1][:, None] != seg_id[None, j0:j1]

    return allowed, cross


def packed_row_forward(
    docs: list[np.ndarray],
    row,  # PackedRow
    w: ModelWeights,
    tracker: ComputeTracker,
    scratch: ScratchStats,
) -> dict[str, Any]:
    """对一个拼接行做分块流式注意力，返回预测位置原料与边界核对量。"""
    segment_tokens = [docs[seg.doc_index] for seg in row.segments]
    row_tokens = np.concatenate(segment_tokens).astype(np.int64)
    r = int(row_tokens.shape[0])

    seg_id = np.empty(r, dtype=np.int64)
    local_pos = np.empty(r, dtype=np.int64)
    for s, seg in enumerate(row.segments):
        seg_id[seg.start:seg.end] = s
        local_pos[seg.start:seg.end] = np.arange(seg.length, dtype=np.int64)

    # 关键：位置编码使用“篇内局部位置”，每篇都从位置零重新起算。
    x = w.embed[row_tokens] + w.pos[local_pos]
    allowed_mask, cross_mask = packed_row_masks(seg_id, local_pos)
    art = chunked_attention_row(
        x, w, r, allowed_mask, tracker, scratch, "packed",
        cross_mask_for_block=cross_mask,
    )
    h = art["h"]

    hidden_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    for seg in row.segments:
        if seg.length >= 2:
            hidden_parts.append(h[seg.start: seg.end - 1])
            # 只取本篇内部的下一词元：slice 终点为 seg.end，绝不会读到下一篇首词。
            target_parts.append(row_tokens[seg.start + 1: seg.end])

    return {
        "row_index": row.row_index,
        "length": r,
        "row_tokens": row_tokens,
        "hidden_parts": hidden_parts,
        "target_parts": target_parts,
        "raw": r * r,
        **art,
    }


def run_packed(
    docs: list[np.ndarray],
    plan: PackingPlan,
    w: ModelWeights,
    lr: float,
    tracker: ComputeTracker,
    scratch: ScratchStats,
) -> MethodResult:
    hidden_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    first_pass = recompute = surviving = dense = 0
    boundary_rows: list[dict[str, Any]] = []
    max_cross = 0.0

    for row in plan.rows:
        art = packed_row_forward(docs, row, w, tracker, scratch)
        hidden_parts.extend(art["hidden_parts"])
        target_parts.extend(art["target_parts"])
        first_pass += art["first_pass_entries"]
        recompute += art["recompute_entries"]
        surviving += art["surviving_pairs"]
        dense += art["raw"]
        max_cross = max(max_cross, art["cross_max_attn"])
        boundary_rows.append(
            {
                "row_index": art["row_index"],
                "length": art["length"],
                "cross_segment_entries": art["cross_entries"],
                "max_cross_segment_attention": art["cross_max_attn"],
                "cross_segment_attention_sum": art["cross_attn_sum"],
                "block_rows": art["block_rows"],
                "block_cols": art["block_cols"],
                "scratch_peak_elements": art["scratch_peak"],
            }
        )

    hidden = np.concatenate(hidden_parts, axis=0)
    targets = np.concatenate(target_parts).astype(np.int64)
    tracker.mark_completed("packed")
    return _finalise(
        "packed", "拼接组批（本试验）", hidden, targets, w, lr,
        first_pass=first_pass, recompute=recompute, surviving=surviving,
        dense=dense, scratch=scratch, boundary_max=max_cross,
        artifacts={"rows": boundary_rows},
    )


# --------------------------------------------------------------------------- #
# 跑法三：短文补齐到微批上限（量化浪费的对照基线）
# --------------------------------------------------------------------------- #
def run_padded(
    docs: list[np.ndarray],
    cap: int,
    w: ModelWeights,
    lr: float,
    tracker: ComputeTracker,
    scratch: ScratchStats,
) -> MethodResult:
    """每篇独立成行、右侧补 0 到长度 cap，掩码补位键后做 T×T 因果注意力。"""
    t_len = cap
    pad_id = 0
    hidden_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    first_pass = recompute = surviving = 0

    for tokens in docs:
        length = int(tokens.shape[0])
        row_tokens = np.full(t_len, pad_id, dtype=np.int64)
        row_tokens[:length] = tokens

        x = w.embed[row_tokens] + w.pos[np.arange(t_len)]

        def mask_for_block(i0: int, i1: int, j0: int, j1: int, _length=length):
            causal = _causal_mask(i0, i1, j0, j1)
            real_key = j0 + np.arange(j1 - j0)[None, :] < _length
            return causal & real_key

        art = chunked_attention_row(
            x, w, t_len, mask_for_block, tracker, scratch, "padded"
        )
        first_pass += art["first_pass_entries"]
        recompute += art["recompute_entries"]
        surviving += art["surviving_pairs"]
        if length >= 2:
            hidden_parts.append(art["h"][: length - 1])
            target_parts.append(tokens[1:])

    hidden = np.concatenate(hidden_parts, axis=0)
    targets = np.concatenate(target_parts).astype(np.int64)
    tracker.mark_completed("padded")
    return _finalise(
        "padded", "补齐组批（浪费基线）", hidden, targets, w, lr,
        first_pass=first_pass, recompute=recompute, surviving=surviving,
        dense=len(docs) * t_len * t_len, scratch=scratch,
    )


# --------------------------------------------------------------------------- #
# 整组对照：同一初始权重跑三条路径，只做一次更新并核对
# --------------------------------------------------------------------------- #
@dataclass
class ExperimentOutcome:
    cfg: ExperimentConfig
    docs: list[np.ndarray]
    plan: PackingPlan
    weights: ModelWeights
    per_doc: MethodResult
    packed: MethodResult
    padded: MethodResult
    diff_packed_vs_doc: dict[str, float]
    diff_padded_vs_doc: dict[str, float]
    within_tolerance: bool
    compute_used: int
    compute_budget: int
    per_method_compute: dict[str, int]


def _diff_against_reference(candidate: MethodResult, ref: MethodResult) -> dict[str, float]:
    return {
        "max_abs_diff_w": float(np.max(np.abs(candidate.w_new - ref.w_new))),
        "max_abs_diff_b": float(np.max(np.abs(candidate.b_new - ref.b_new))),
        "max_abs_diff_params": float(
            max(
                np.max(np.abs(candidate.w_new - ref.w_new)),
                np.max(np.abs(candidate.b_new - ref.b_new)),
            )
        ),
        "max_abs_grad_w": float(np.max(np.abs(candidate.grad_w - ref.grad_w))),
        "max_abs_grad_b": float(np.max(np.abs(candidate.grad_b - ref.grad_b))),
        "max_abs_hidden": float(np.max(np.abs(candidate.pred_hidden - ref.pred_hidden))),
        "max_abs_logits": float(np.max(np.abs(candidate.pred_logits - ref.pred_logits))),
        "loss_abs_diff": float(abs(candidate.loss - ref.loss)),
    }


def run_experiment(docs: list[np.ndarray], cfg: ExperimentConfig) -> ExperimentOutcome:
    """执行完整对照实验。``docs`` 已通过解析与词表校验。

    训练按 ``逐篇 -> 拼接 -> 补齐`` 顺序进行，共享一个累计 QK 实算账本。
    任一分块计算会突破 ``cfg.qk_budget`` 时抛出 :class:`ComputeLimitError`；
    此时三条跑法都不会返回更新结果（网页保留上一次成功结果）。
    """
    if not docs:
        raise LabError("至少需要一篇序列。")
    total_predict = sum(max(int(d.shape[0]) - 1, 0) for d in docs)
    if total_predict <= 0:
        raise LabError(
            "所有序列都只有 1 个词元，没有可预测的下一词元；请至少提供一篇长度 >= 2 的序列。"
        )

    lengths = [int(d.shape[0]) for d in docs]
    plan = pack_documents(lengths, cfg.cap)  # 单篇超限在此抛出带提示的 PackingError

    max_pos = max(cfg.cap, max(lengths), 16) + 1
    weights = ModelWeights.create(cfg, max_pos=max_pos)

    tracker = ComputeTracker(limit=cfg.qk_budget)
    # 三条路径共享同一暂存上限，各自记录自己的实际峰值。
    scratch_ref = ScratchStats(budget=cfg.scratch_budget)
    scratch_pk = ScratchStats(budget=cfg.scratch_budget)
    scratch_pad = ScratchStats(budget=cfg.scratch_budget)

    per_doc = run_per_document(docs, weights, cfg.lr, tracker, scratch_ref)
    packed = run_packed(docs, plan, weights, cfg.lr, tracker, scratch_pk)
    padded = run_padded(docs, cfg.cap, weights, cfg.lr, tracker, scratch_pad)

    diff_pd = _diff_against_reference(packed, per_doc)
    diff_pad = _diff_against_reference(padded, per_doc)
    within = diff_pd["max_abs_diff_params"] < config.UPDATE_TOL

    return ExperimentOutcome(
        cfg=cfg,
        docs=docs,
        plan=plan,
        weights=weights,
        per_doc=per_doc,
        packed=packed,
        padded=padded,
        diff_packed_vs_doc=diff_pd,
        diff_padded_vs_doc=diff_pad,
        within_tolerance=bool(within),
        compute_used=int(tracker.used),
        compute_budget=int(cfg.qk_budget),
        per_method_compute=dict(tracker.per_method),
    )


# --------------------------------------------------------------------------- #
# JSON 序列化（供 Flask API 与 demo 使用）
# --------------------------------------------------------------------------- #
def _method_to_dict(m: MethodResult, *, include_params: bool = True) -> dict[str, Any]:
    d: dict[str, Any] = {
        "method": m.method,
        "label": m.label,
        "loss": m.loss,
        "n_predict": m.n_predict,
        "score_counts": m.score_counts(),
        "dense_entries_if_unchunked": int(m.dense_entries),
        "scratch": {
            "budget_elements": int(m.scratch_budget),
            "peak_elements": int(m.scratch_peak),
            "block_rows": int(m.block_rows),
            "block_cols": int(m.block_cols),
        },
        "boundary_max_cross_attn": m.boundary_max_cross_attn,
        "grad_norm_w": float(np.linalg.norm(m.grad_w)),
        "grad_norm_b": float(np.linalg.norm(m.grad_b)),
        "updated_head": {
            "shape_w_out": list(m.w_new.shape),
            "shape_b_out": list(m.b_new.shape),
            **({"w_out": m.w_new.tolist(), "b_out": m.b_new.tolist()} if include_params else {}),
        },
    }
    return d


def outcome_to_dict(outcome: ExperimentOutcome) -> dict[str, Any]:
    cfg = outcome.cfg
    docs = outcome.docs
    pk, pd_, pad = outcome.packed, outcome.per_doc, outcome.padded

    counts = {
        "padded": pad.score_counts(),
        "packed": pk.score_counts(),
        "per_doc": pd_.score_counts(),
    }
    padded_first = pad.first_pass_entries
    packed_first = pk.first_pass_entries
    saved_abs = padded_first - packed_first
    saved_pct = (saved_abs / padded_first * 100.0) if padded_first else 0.0

    boundary_rows = [
        {
            "row_index": row["row_index"],
            "length": row["length"],
            "cross_segment_entries": row["cross_segment_entries"],
            "max_cross_segment_attention": row["max_cross_segment_attention"],
            "cross_segment_attention_sum": row["cross_segment_attention_sum"],
            "block_rows": row["block_rows"],
            "block_cols": row["block_cols"],
            "scratch_peak_elements": row["scratch_peak_elements"],
        }
        for row in pk.artifacts.get("rows", [])
    ]

    return {
        "ok": True,
        "tolerance": config.UPDATE_TOL,
        "config": cfg.to_dict(),
        "architecture": {
            "model": "single-head causal attention (NumPy float64, chunked streaming)",
            "d_model": cfg.d_model,
            "vocab_size": cfg.vocab_size,
            "trained_parameters": ["w_out: d_model x vocab_size", "b_out: vocab_size"],
            "frozen_parameters": [
                "token embedding E (vocab_size x d, seeded)",
                "sinusoidal positional encoding (positions reset per document)",
                "Wq/Wk/Wv/Wo (d x d, seeded)",
            ],
            "optimizer": f"plain SGD, lr={cfg.lr}, exactly one update for the whole group",
            "loss": "mean cross-entropy over all valid next-token prediction positions",
            "attention_scale": 1.0 / math.sqrt(cfg.d_model),
            "attention_schedule": (
                "分块流式：按暂存上限选 br×bc 分数/权重块；pass 1 求每行 softmax "
                "max/sum，pass 2 重算同一批分数得到权重并累加输出。两遍 QK 都计入实算。"
            ),
        },
        "documents": [
            {
                "index": i,
                "length": int(t.shape[0]),
                "tokens": [int(x) for x in t.tolist()],
                "predict_positions": max(int(t.shape[0]) - 1, 0),
            }
            for i, t in enumerate(docs)
        ],
        "packing": outcome.plan.to_dict(),
        "compute": {
            "qk_budget_entries": int(outcome.compute_budget),
            "total_computed_entries": int(outcome.compute_used),
            "per_method_entries": dict(outcome.per_method_compute),
            "recompute_included": True,
            "note": (
                "实算量按分块 QK 元素累计：pass 1 + pass 2 重算，都计入；"
                "配额外加“若整行不切块”的稠密 R² 参考量。"
            ),
        },
        "scratch": {
            "budget_elements": int(cfg.scratch_budget),
            "per_method_peak": {
                "padded": int(pad.scratch_peak),
                "packed": int(pk.scratch_peak),
                "per_doc": int(pd_.scratch_peak),
            },
            "definition": (
                "同一分块内同时存放的注意力分数块 + 注意力权重块元素数（2*br*bc）；"
                "整行 Q/K/V 向量张量不计入该口径。"
            ),
        },
        "methods": {
            "padded": _method_to_dict(pad),
            "packed": _method_to_dict(pk),
            "per_doc": _method_to_dict(pd_),
        },
        "comparison": {
            "packed_vs_per_doc": outcome.diff_packed_vs_doc,
            "padded_vs_per_doc": outcome.diff_padded_vs_doc,
            "headline_max_abs_diff": outcome.diff_packed_vs_doc["max_abs_diff_params"],
            "within_tolerance": outcome.within_tolerance,
            "score_counts": counts,
            "packed_vs_padded_first_pass_saved": {
                "absolute_entries": int(saved_abs),
                "percent": float(saved_pct),
            },
            "score_count_equality_note": (
                "拼接与逐篇的“掩码后保留分数对”完全相同（都是各篇 L(L+1)/2 之和）；"
                "稠密拼接行会把跨篇 QK 元素也先算出来再用块掩码置零，故第一遍实算量 "
                "介于逐篇与补齐之间。"
            ),
        },
        "boundary_checks": {
            "packed_max_cross_segment_attention": pk.boundary_max_cross_attn,
            "all_cross_attention_exactly_zero": bool(pk.boundary_max_cross_attn == 0.0),
            "per_row": boundary_rows,
            "target_order_matches_within_doc_next_tokens": bool(
                np.array_equal(
                    pk.pred_targets,
                    np.concatenate([t[1:] for t in docs if t.shape[0] >= 2]).astype(np.int64),
                )
            ),
        },
    }
