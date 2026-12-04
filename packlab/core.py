"""NumPy 实跑的单头因果注意力实验核心。

模型（小而真实，便于核对）：

.. math::
    x_t &= E[token_t] + PE_{pos(t)} \\\\
    Q,K,V &= xW_q, xW_k, xW_v \\\\
    A &= \\operatorname{softmax}(QK^T/\\sqrt d + M) \\\\
    h_t &= (A V)_t W_o \\\\
    z_t &= h_t W_{out} + b_{out}

其中只有词元预测层 ``W_out (d×V)`` 与 ``b_out (V)`` 参与训练；词嵌入、
正弦位置编码、``Wq/Wk/Wv/Wo`` 全部由固定种子初始化并冻结。每个跑法都从
同一份初始预测层权重出发，对“整组所有有效下一词元位置”的交叉熵取全局平均，
然后只做一次 SGD 更新。

三条执行路径数学等价、执行结构不同：

* ``per_doc`` 逐篇独立计算（参照基准）：每篇一个 L×L 因果注意力；
* ``packed``  拼接组批：多篇拼进同一行，用“同篇 + 局部因果”块掩码做稠密
  R×R 注意力，位置按篇从 0 重新计数，跨篇块被掩码；
* ``padded`` 补齐基线：每篇独立成行并在右侧补齐到微批上限 cap，用 padding
  掩码屏蔽补位键，用来量化“短文补齐”多算的注意力分数。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import config
from .packing import PackingPlan, pack_documents
from .tokens import ExperimentConfig, InputTooLarge, LabError


NEG_INF = -np.inf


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
    b_out0: np.ndarray        # (V,)   词元预测层初始偏置（训练对象）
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
    """单头因果注意力前向。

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
# 单条跑法结果
# --------------------------------------------------------------------------- #
@dataclass
class MethodResult:
    method: str
    label: str
    loss: float
    n_predict: int
    raw_score_elements: int       # QK^T 实际产出的标量数
    surviving_pairs: int          # 掩码后保留（softmax 实际加权）的分数对数
    masked_score_elements: int    # 被掩码屏蔽的分数元素数
    w_new: np.ndarray
    b_new: np.ndarray
    grad_w: np.ndarray
    grad_b: np.ndarray
    pred_targets: np.ndarray
    pred_hidden: np.ndarray
    pred_logits: np.ndarray
    boundary_max_cross_attn: float = 0.0
    artifacts: dict[str, Any] = field(default_factory=dict)

    def score_counts(self) -> dict[str, int]:
        return {
            "computed_qk_entries": int(self.raw_score_elements),
            "surviving_pairs": int(self.surviving_pairs),
            "masked_entries": int(self.masked_score_elements),
        }


# --------------------------------------------------------------------------- #
# 跑法一：逐篇计算（参照基准）
# --------------------------------------------------------------------------- #
def run_per_document(
    docs: list[np.ndarray], w: ModelWeights, lr: float
) -> MethodResult:
    """每篇单独跑 L×L 因果注意力，再把所有预测位置拼成同一组做一次更新。"""
    hidden_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    raw_total = 0
    surviving_total = 0

    for tokens in docs:
        length = int(tokens.shape[0])
        x = w.embed[tokens] + w.pos[:length]  # 每篇位置都从 0 起算
        blocked = np.triu(np.ones((length, length), dtype=bool), k=1)  # 屏蔽未来
        h, _attn = attention_forward(x, w, blocked)

        raw_total += length * length
        surviving_total += int((~blocked).sum())  # L(L+1)/2
        if length >= 2:
            # 位置 0..L-2 的输出预测 tokens[1..L-1]；末位没有篇内下一词元。
            hidden_parts.append(h[: length - 1])
            target_parts.append(tokens[1:])

    hidden = np.concatenate(hidden_parts, axis=0)
    targets = np.concatenate(target_parts).astype(np.int64)
    loss, grad_w, grad_b, logits = prediction_loss_grad(
        hidden, targets, w.w_out0, w.b_out0
    )
    w_new, b_new = sgd_step(w.w_out0, w.b_out0, grad_w, grad_b, lr)

    return MethodResult(
        method="per_doc",
        label="逐篇计算（参照）",
        loss=loss,
        n_predict=int(targets.shape[0]),
        raw_score_elements=raw_total,
        surviving_pairs=surviving_total,
        masked_score_elements=raw_total - surviving_total,
        w_new=w_new,
        b_new=b_new,
        grad_w=grad_w,
        grad_b=grad_b,
        pred_targets=targets,
        pred_hidden=hidden,
        pred_logits=logits,
    )


# --------------------------------------------------------------------------- #
# 跑法二：多篇拼接进同一输入行 + 块因果掩码
# --------------------------------------------------------------------------- #
def packed_row_forward(
    docs: list[np.ndarray],
    row,  # PackedRow
    w: ModelWeights,
) -> dict[str, Any]:
    """对一个拼接行做实跑注意力，返回预测位置原料与可用于边界核对的中间量。"""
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

    q = x @ w.wq
    k = x @ w.wk
    v = x @ w.wv
    scores = (q @ k.T) * w.attn_scale

    same_segment = seg_id[:, None] == seg_id[None, :]
    local_causal = local_pos[:, None] >= local_pos[None, :]
    allowed = same_segment & local_causal  # 同篇且不看未来
    blocked = ~allowed

    scores[blocked] = NEG_INF
    attn = softmax_rows(scores)
    h = (attn @ v) @ w.wo

    cross_mask = ~same_segment
    cross_max = float(attn[cross_mask].max()) if np.any(cross_mask) else 0.0
    cross_entries = int(cross_mask.sum())
    cross_weight_sum = float(attn[cross_mask].sum()) if cross_entries else 0.0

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
        "seg_id": seg_id,
        "local_pos": local_pos,
        "allowed": allowed,
        "attn": attn,
        "hidden": h,
        "hidden_parts": hidden_parts,
        "target_parts": target_parts,
        "raw": r * r,
        "surviving": int(allowed.sum()),
        "masked": int(blocked.sum()),
        "cross_max_attn": cross_max,
        "cross_entries": cross_entries,
        "cross_attn_sum": cross_weight_sum,
    }


def run_packed(
    docs: list[np.ndarray], plan: PackingPlan, w: ModelWeights, lr: float
) -> MethodResult:
    hidden_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    raw_total = surviving_total = masked_total = 0
    boundary_rows: list[dict[str, Any]] = []
    max_cross = 0.0

    for row in plan.rows:
        art = packed_row_forward(docs, row, w)
        hidden_parts.extend(art["hidden_parts"])
        target_parts.extend(art["target_parts"])
        raw_total += art["raw"]
        surviving_total += art["surviving"]
        masked_total += art["masked"]
        max_cross = max(max_cross, art["cross_max_attn"])
        boundary_rows.append(
            {
                "row_index": art["row_index"],
                "length": art["length"],
                "cross_segment_entries": art["cross_entries"],
                "max_cross_segment_attention": art["cross_max_attn"],
                "cross_segment_attention_sum": art["cross_attn_sum"],
                "attn": art["attn"],  # 供自测直接断言边界权重为 0
                "allowed": art["allowed"],
            }
        )

    hidden = np.concatenate(hidden_parts, axis=0)
    targets = np.concatenate(target_parts).astype(np.int64)
    loss, grad_w, grad_b, logits = prediction_loss_grad(
        hidden, targets, w.w_out0, w.b_out0
    )
    w_new, b_new = sgd_step(w.w_out0, w.b_out0, grad_w, grad_b, lr)

    return MethodResult(
        method="packed",
        label="拼接组批（本试验）",
        loss=loss,
        n_predict=int(targets.shape[0]),
        raw_score_elements=raw_total,
        surviving_pairs=surviving_total,
        masked_score_elements=masked_total,
        w_new=w_new,
        b_new=b_new,
        grad_w=grad_w,
        grad_b=grad_b,
        pred_targets=targets,
        pred_hidden=hidden,
        pred_logits=logits,
        boundary_max_cross_attn=max_cross,
        artifacts={"rows": boundary_rows},
    )


# --------------------------------------------------------------------------- #
# 跑法三：短文补齐到微批上限（量化浪费的对照基线）
# --------------------------------------------------------------------------- #
def run_padded(
    docs: list[np.ndarray], cap: int, w: ModelWeights, lr: float
) -> MethodResult:
    """每篇独立成行、右侧补 0 到长度 cap，掩码补位键后做 T×T 因果注意力。"""
    t_len = cap
    pad_id = 0
    hidden_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    raw_total = surviving_total = 0

    q_pos = np.arange(t_len)[:, None]
    k_pos = np.arange(t_len)[None, :]
    causal = q_pos >= k_pos  # 下三角（含对角）

    for tokens in docs:
        length = int(tokens.shape[0])
        row_tokens = np.full(t_len, pad_id, dtype=np.int64)
        row_tokens[:length] = tokens

        x = w.embed[row_tokens] + w.pos[np.arange(t_len)]
        # 只有真实词元位置可作为键；补位键一律屏蔽，因果掩码照常。
        real_key = k_pos < length
        blocked = ~(causal & real_key)

        h, _attn = attention_forward(x, w, blocked)
        raw_total += t_len * t_len
        surviving_total += int((~blocked).sum())
        if length >= 2:
            hidden_parts.append(h[: length - 1])
            target_parts.append(tokens[1:])

    hidden = np.concatenate(hidden_parts, axis=0)
    targets = np.concatenate(target_parts).astype(np.int64)
    loss, grad_w, grad_b, logits = prediction_loss_grad(
        hidden, targets, w.w_out0, w.b_out0
    )
    w_new, b_new = sgd_step(w.w_out0, w.b_out0, grad_w, grad_b, lr)

    return MethodResult(
        method="padded",
        label="补齐组批（浪费基线）",
        loss=loss,
        n_predict=int(targets.shape[0]),
        raw_score_elements=raw_total,
        surviving_pairs=surviving_total,
        masked_score_elements=raw_total - surviving_total,
        w_new=w_new,
        b_new=b_new,
        grad_w=grad_w,
        grad_b=grad_b,
        pred_targets=targets,
        pred_hidden=hidden,
        pred_logits=logits,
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
    """执行完整对照实验。``docs`` 已通过解析与词表校验。"""
    if not docs:
        raise LabError("至少需要一篇序列。")
    total_predict = sum(max(int(d.shape[0]) - 1, 0) for d in docs)
    if total_predict <= 0:
        raise LabError(
            "所有序列都只有 1 个词元，没有可预测的下一词元；请至少提供一篇长度 >= 2 的序列。"
        )

    lengths = [int(d.shape[0]) for d in docs]
    plan = pack_documents(lengths, cfg.cap)  # 单篇超限在此抛出带提示的 PackingError

    # 规模保护：按三种跑法中最重的 QK^T 实算量估算。
    ref_raw = sum(n * n for n in lengths)
    packed_raw = sum(row.length * row.length for row in plan.rows)
    padded_raw = len(docs) * cfg.cap * cfg.cap
    budget = config.MAX_RAW_SCORE_ELEMENTS_PER_METHOD
    for name, value in (("逐篇", ref_raw), ("拼接", packed_raw), ("补齐", padded_raw)):
        if value > budget:
            raise InputTooLarge(
                f"输入规模过大：{name}跑法将实算 {value:,} 个注意力分数元素，"
                f"超过单方法保护上限 {budget:,}。请减少篇数 / 缩短序列 / 调小 cap 后重试。"
            )

    max_pos = max(cfg.cap, max(lengths), 16) + 1
    weights = ModelWeights.create(cfg, max_pos=max_pos)

    # 同一初始权重、同一学习率；三条路径各自只产生一次 SGD 更新。
    per_doc = run_per_document(docs, weights, cfg.lr)
    packed = run_packed(docs, plan, weights, cfg.lr)
    padded = run_padded(docs, cfg.cap, weights, cfg.lr)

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
    padded_raw = pad.raw_score_elements
    packed_raw = pk.raw_score_elements
    saved_abs = padded_raw - packed_raw
    saved_pct = (saved_abs / padded_raw * 100.0) if padded_raw else 0.0

    boundary_rows = [
        {
            "row_index": row["row_index"],
            "length": row["length"],
            "cross_segment_entries": row["cross_segment_entries"],
            "max_cross_segment_attention": row["max_cross_segment_attention"],
            "cross_segment_attention_sum": row["cross_segment_attention_sum"],
        }
        for row in pk.artifacts.get("rows", [])
    ]

    return {
        "ok": True,
        "tolerance": config.UPDATE_TOL,
        "config": cfg.to_dict(),
        "architecture": {
            "model": "single-head causal attention (NumPy float64)",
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
            "packed_vs_padded_raw_saved": {
                "absolute_entries": int(saved_abs),
                "percent": float(saved_pct),
            },
            "score_count_equality_note": (
                "拼接与逐篇的“掩码后保留分数对”完全相同（都是各篇 L(L+1)/2 之和）；"
                "稠密拼接行会额外实算跨篇 QK 元素，它们在 softmax 前被块掩码置零。"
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
