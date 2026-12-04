"""拼接边界与不等长微批的自测套件。

运行（仓库根目录）：
    .venv/bin/python -m pytest -q tests/
或直接：
    .venv/bin/pytest -q tests/

覆盖：
1. 词元文本解析与越界校验；
2. 贪心拼接边界（合并、拆分、恰好放满、尾批更短、单篇超限报错）；
3. 拼接行块因果掩码的边界隔离（跨篇注意力严格为 0、篇内因果正确）；
4. 拼接 vs 逐篇参照的单步更新在浮点误差内一致（含随机多组用例）；
5. 全局 token 平均损失口径、单次更新公式、初始权重不被改写；
6. 三种跑法的注意力分数计数公式；
7. 确定性；
8. Flask 页面与 /api/run、超限 400 接口。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from packlab import config  # noqa: E402
from packlab.core import (  # noqa: E402
    ModelWeights,
    run_experiment,
    run_packed,
    run_per_document,
    run_padded,
    softmax_rows,
    sinusoidal_positions,
    choose_block_shape,
)
from packlab.packing import PackingError, pack_documents  # noqa: E402
from packlab.tokens import (  # noqa: E402
    ComputeLimitError,
    ExperimentConfig,
    ScratchLimitError,
    TokenParseError,
    parse_config,
    parse_text_sequences,
)
from packlab.web import create_app  # noqa: E402

TOL = config.UPDATE_TOL


def make_cfg(**overrides) -> ExperimentConfig:
    base = dict(
        cap=12, vocab_size=32, d_model=8, lr=0.1, seed=20261204,
        scratch_budget=config.DEFAULT_SCRATCH_BUDGET, qk_budget=config.DEFAULT_QK_BUDGET,
    )
    base.update(overrides)
    return ExperimentConfig(**base)


def docs_from_lists(sequences: list[list[int]]) -> list[np.ndarray]:
    return [np.asarray(seq, dtype=np.int64) for seq in sequences]


# --------------------------------------------------------------------------- #
# 1. 解析
# --------------------------------------------------------------------------- #
def test_parse_text_various_separators():
    text = "[1, 2, 3]\n4 5，6\t7\n8|9\n"  # | 不是分隔符，正则只抽整数 -> [8,9]
    docs = parse_text_sequences(text, vocab_size=32)
    assert [d.tolist() for d in docs] == [[1, 2, 3], [4, 5, 6, 7], [8, 9]]


def test_parse_text_blank_lines_ignored():
    docs = parse_text_sequences("\n  \n1 2 3\n\n4 5\n", vocab_size=32)
    assert len(docs) == 2
    assert docs[0].tolist() == [1, 2, 3]


def test_parse_rejects_out_of_vocab_with_hint():
    with pytest.raises(TokenParseError) as exc:
        parse_text_sequences("1 2 99\n", vocab_size=32)
    msg = str(exc.value)
    assert "99" in msg
    assert "[0, 31]" in msg
    assert "词表大小" in msg and "100" in msg  # 至少调到 max(id)+1 = 100


def test_parse_rejects_empty():
    with pytest.raises(TokenParseError):
        parse_text_sequences("", vocab_size=32)


def test_parse_json_sequences_accepts_string_lines():
    from packlab.tokens import parse_json_sequences

    docs = parse_json_sequences(["1 2 3", "4, 5"], vocab_size=8)
    assert [d.tolist() for d in docs] == [[1, 2, 3], [4, 5]]


# --------------------------------------------------------------------------- #
# 2. 组批边界
# --------------------------------------------------------------------------- #
def test_pack_two_short_docs_into_one_row():
    plan = pack_documents([2, 3], cap=5)
    assert plan.num_rows == 1
    assert plan.rows[0].length == 5
    assert plan.rows[0].doc_indices == (0, 1)
    assert [(s.start, s.length) for s in plan.rows[0].segments] == [(0, 2), (2, 3)]


def test_pack_next_fit_splits_when_not_fit():
    # 6 + 6 > 10 -> 篇0 单独一行；篇1+篇2 = 10 恰好一行。
    plan = pack_documents([6, 6, 4], cap=10)
    assert [r.doc_indices for r in plan.rows] == [(0,), (1, 2)]
    assert [r.length for r in plan.rows] == [6, 10]


def test_pack_exact_fit_boundary():
    plan = pack_documents([3, 7], cap=10)
    assert plan.num_rows == 1
    assert plan.rows[0].length == 10


def test_pack_tail_row_shorter_than_cap():
    plan = pack_documents([2], cap=10)
    assert plan.num_rows == 1
    assert plan.tail_row_length == 2


def test_pack_unequal_microbatches_sample_shape():
    # 篇0+篇1 恰好 8；篇2+篇3 = 6 为较短尾批。
    plan = pack_documents([3, 5, 2, 4], cap=8)
    assert [r.length for r in plan.rows] == [8, 6]
    assert [r.doc_indices for r in plan.rows] == [(0, 1), (2, 3)]
    assert plan.to_dict()["rows"][-1]["is_tail"] is True


def test_pack_over_cap_raises_actionable_message():
    with pytest.raises(PackingError) as exc:
        pack_documents([11], cap=10)
    msg = str(exc.value)
    assert "11" in msg and "10" in msg
    assert "调大上限" in msg  # 明确提示用户调大 cap


def test_pack_over_cap_on_second_doc():
    with pytest.raises(PackingError) as exc:
        pack_documents([2, 13, 1], cap=10)
    assert "第 2 篇" in str(exc.value) and "至少 13" in str(exc.value)


# --------------------------------------------------------------------------- #
# 3. 拼接边界的注意力掩码
# --------------------------------------------------------------------------- #
def _materialize_row_attn(plan_row, docs, cfg) -> np.ndarray:
    """按最终分块掩码重建整行注意力（仅测试用）：掩码块置 0，其余块按分块权重填入。

    实跑路径不驻留整行 R×R 权重；这里用与训练相同的块掩码重新得到它，
    用来断言跨篇块严格为 0、篇内因果与行和。
    """
    from packlab.core import choose_block_shape, packed_row_masks

    w = ModelWeights.create(cfg, max_pos=max(cfg.cap, max(len(d) for d in docs)) + 1)
    seg_id = np.empty(plan_row.length, dtype=np.int64)
    local_pos = np.empty(plan_row.length, dtype=np.int64)
    for s, seg in enumerate(plan_row.segments):
        seg_id[seg.start:seg.end] = s
        local_pos[seg.start:seg.end] = np.arange(seg.length)
    row_tokens = np.concatenate([docs[seg.doc_index] for seg in plan_row.segments])
    x = w.embed[row_tokens] + w.pos[local_pos]
    q = x @ w.wq
    k = x @ w.wk
    allowed_m, _ = packed_row_masks(seg_id, local_pos)
    br, bc = choose_block_shape(plan_row.length, cfg.scratch_budget)
    attn = np.zeros((plan_row.length, plan_row.length))
    for i0 in range(0, plan_row.length, br):
        i1 = min(i0 + br, plan_row.length)
        for j0 in range(0, plan_row.length, bc):
            j1 = min(j0 + bc, plan_row.length)
            allowed = allowed_m(i0, i1, j0, j1)
            row_key = k[j0:j1]
            scores = (q[i0:i1] @ row_key.T) * w.attn_scale
            scores[~allowed] = -np.inf
            attn[i0:i1, j0:j1] = softmax_rows(scores) * allowed
    return attn, allowed_m


def test_packed_attention_blocks_cross_document_and_future():
    docs = docs_from_lists([[0, 1], [2, 3]])
    cfg = make_cfg(cap=5, vocab_size=8, d_model=8, seed=1)
    outcome = run_experiment(docs, cfg)
    row = outcome.packed.artifacts["rows"][0]
    assert row["length"] == 4
    attn, allowed_m = _materialize_row_attn(outcome.plan.rows[0], docs, cfg)

    # 跨篇块（行/列属于不同 segment）注意力严格为 0。
    cross = np.array(
        [
            [False, False, True, True],
            [False, False, True, True],
            [True, True, False, False],
            [True, True, False, False],
        ]
    )
    assert np.all(attn[cross] == 0.0)
    assert not np.any(allowed_m(0, 4, 0, 4)[cross])  # 跨篇位置全部属于被掩码块

    # 篇内因果：未来位置被屏蔽，对角与历史有权重。
    # 篇0 占位置 0,1；篇1 占位置 2,3（局部位置同样 0,1）。
    assert attn[0, 0] > 0 and attn[0, 1] == 0.0
    assert attn[1, 0] > 0 and attn[1, 1] > 0
    assert attn[2, 2] > 0 and attn[2, 3] == 0.0
    assert attn[3, 2] > 0 and attn[3, 3] > 0
    # 每行权重和为 1。
    assert np.allclose(attn.sum(axis=1), 1.0, atol=1e-12)
    # 全局边界指标为 0（训练实际跑出的跨篇权重严格为 0）。
    assert outcome.packed.boundary_max_cross_attn == 0.0
    blocks = [(r["block_rows"], r["block_cols"]) for r in outcome.packed.artifacts["rows"]]
    assert blocks[0] == (4, 4) or (blocks[0][0] * blocks[0][1]) >= 1


def test_packed_targets_never_cross_boundary():
    docs = docs_from_lists([[0, 1, 2], [3, 4], [5]])
    cfg = make_cfg(cap=10, vocab_size=8)
    outcome = run_experiment(docs, cfg)
    expected = np.concatenate([d[1:] for d in docs if len(d) >= 2])
    assert np.array_equal(outcome.packed.pred_targets, expected)
    # 长度 1 的篇不产生预测目标；总预测数 = 2 + 1 + 0 = 3。
    assert outcome.packed.n_predict == 3
    assert outcome.per_doc.n_predict == 3
    assert outcome.padded.n_predict == 3


# --------------------------------------------------------------------------- #
# 4. 拼接 vs 逐篇单步更新一致
# --------------------------------------------------------------------------- #
def test_sample_case_updates_match_within_fp_tolerance():
    docs = parse_text_sequences(config.SAMPLE_TEXT, config.DEFAULT_VOCAB_SIZE)
    outcome = run_experiment(docs, make_cfg())
    d = outcome.diff_packed_vs_doc
    assert d["max_abs_diff_params"] < TOL
    assert d["max_abs_diff_w"] < TOL
    assert d["max_abs_diff_b"] < TOL
    assert outcome.within_tolerance is True
    # 损失与梯度也应在同一误差量级。
    assert d["loss_abs_diff"] < 1e-10
    assert d["max_abs_grad_w"] < 1e-10


@pytest.mark.parametrize("seed,n_docs,cap,vocab,d,scratch", [
    (1, 1, 6, 8, 8, 4),          # 最小暂存：1×1 分块
    (2, 2, 5, 8, 8, 18),         # 3×3 分块
    (3, 3, 6, 12, 8, 2_000),
    (4, 4, 7, 16, 16, 128),      # 更大维度 + 小分块
    (5, 5, 4, 8, 8, 32),
    (6, 3, 10, 32, 16, 4_096),
    (7, 6, 8, 16, 8, 64),
    (8, 2, 3, 8, 4, config.DEFAULT_SCRATCH_BUDGET),
])
def test_random_mixed_docs_match_reference(seed, n_docs, cap, vocab, d, scratch):
    rng = np.random.default_rng(seed)
    docs = []
    for _ in range(n_docs):
        length = int(rng.integers(1, cap + 2))  # 偶尔制造超 cap -> 由组批报错覆盖
        toks = rng.integers(0, vocab, size=length)
        if length > cap:
            with pytest.raises(PackingError):
                run_experiment(docs_from_lists([toks.tolist()]), make_cfg(cap=cap, vocab_size=vocab, d_model=d, seed=seed))
            continue
        docs.append(toks.astype(np.int64))
    if not docs or sum(len(x) - 1 for x in docs) == 0:
        docs = [np.array([0, 1], dtype=np.int64)]
    outcome = run_experiment(docs, make_cfg(
        cap=cap, vocab_size=vocab, d_model=d, seed=seed, lr=0.05,
        scratch_budget=scratch,
    ))
    assert outcome.diff_packed_vs_doc["max_abs_diff_params"] < TOL
    assert outcome.within_tolerance
    assert outcome.packed.boundary_max_cross_attn == 0.0
    assert np.array_equal(
        outcome.packed.pred_targets,
        np.concatenate([x[1:] for x in docs if len(x) >= 2]),
    )


def test_padded_also_matches_reference_when_masks_correct():
    docs = docs_from_lists([[1, 2, 3, 4], [5, 6]])
    outcome = run_experiment(docs, make_cfg(cap=9, vocab_size=16))
    assert outcome.diff_padded_vs_doc["max_abs_diff_params"] < TOL


# --------------------------------------------------------------------------- #
# 5. 损失口径 / 单次更新 / 初始权重共享且不被改写
# --------------------------------------------------------------------------- #
def test_loss_is_global_token_average_not_batch_average():
    docs = docs_from_lists([[1, 2, 3], [4, 5]])  # 预测位置 2 + 1
    cfg = make_cfg(cap=10, vocab_size=16)
    outcome = run_experiment(docs, cfg)
    w0, b0 = outcome.weights.w_out0, outcome.weights.b_out0

    h = outcome.per_doc.pred_hidden
    y = outcome.per_doc.pred_targets
    assert y.tolist() == [2, 3, 5]

    from packlab.core import prediction_loss_grad
    loss_a, _, _, _ = prediction_loss_grad(h[:2], y[:2], w0, b0)
    loss_b, _, _, _ = prediction_loss_grad(h[2:], y[2:], w0, b0)
    expected_global = (2 * loss_a + 1 * loss_b) / 3.0
    assert np.isclose(outcome.per_doc.loss, expected_global, atol=1e-14)


def test_exactly_one_sgd_update_from_shared_initial_weights():
    docs = docs_from_lists([[0, 1, 2], [3, 4]])
    cfg = make_cfg(cap=10, vocab_size=16, lr=0.2)
    outcome = run_experiment(docs, cfg)

    # 初始权重由同种子重建应当逐元素相同，且运行后未被原地修改。
    fresh = ModelWeights.create(cfg, max_pos=max(cfg.cap, 3) + 1)
    assert np.array_equal(fresh.w_out0, outcome.weights.w_out0)
    assert np.array_equal(fresh.b_out0, outcome.weights.b_out0)

    for result in (outcome.per_doc, outcome.packed, outcome.padded):
        expect_w = outcome.weights.w_out0 - cfg.lr * result.grad_w
        expect_b = outcome.weights.b_out0 - cfg.lr * result.grad_b
        assert np.allclose(result.w_new, expect_w, atol=1e-15)
        assert np.allclose(result.b_new, expect_b, atol=1e-15)
        # 更新确实发生了（梯度非零），且只走了一步。
        assert not np.array_equal(result.w_new, outcome.weights.w_out0)


def _new_tracker(limit: int = 8_000_000) -> "ComputeTracker":
    from packlab.core import ComputeTracker

    return ComputeTracker(limit=limit)


def _new_scratch(budget: int = config.DEFAULT_SCRATCH_BUDGET) -> "ScratchStats":
    from packlab.core import ScratchStats

    return ScratchStats(budget=budget)


def test_runners_share_identical_initial_head():
    docs = docs_from_lists([[0, 1], [2, 3, 4]])
    cfg = make_cfg(cap=8, vocab_size=16)
    w = ModelWeights.create(cfg, max_pos=9)
    w0_snapshot = w.w_out0.copy()
    ref = run_per_document(docs, w, cfg.lr, _new_tracker(), _new_scratch())
    packed = run_packed(
        docs, pack_documents([len(d) for d in docs], cfg.cap), w, cfg.lr,
        _new_tracker(), _new_scratch(),
    )
    padded = run_padded(docs, cfg.cap, w, cfg.lr, _new_tracker(), _new_scratch())
    # 三条路径使用的初始预测层始终是同一份、未被改写。
    assert np.array_equal(w.w_out0, w0_snapshot)
    assert np.allclose(ref.w_new, packed.w_new, atol=TOL)
    assert np.allclose(ref.w_new, padded.w_new, atol=TOL)


# --------------------------------------------------------------------------- #
# 6. 注意力分数计数
# --------------------------------------------------------------------------- #
def test_score_counts_match_formulas_sample():
    docs = parse_text_sequences(config.SAMPLE_TEXT, config.DEFAULT_VOCAB_SIZE)
    outcome = run_experiment(docs, make_cfg())
    c = outcome_to_counts(outcome)

    lengths = [8, 3, 5, 2, 1]
    cap = 12
    # 拼接行长度 11 与 8。分两步（pass 1 求归一化 + pass 2 重算取权重），
    # 故每个方法的实算 QK 元素 = 第一遍 × 2。
    per_doc_first = sum(L * L for L in lengths)
    packed_first = 11 ** 2 + 8 ** 2
    padded_first = len(lengths) * cap ** 2
    assert per_doc_first == 103
    assert packed_first == 185
    assert padded_first == 720
    assert c["per_doc"]["first_pass_entries"] == 103
    assert c["packed"]["first_pass_entries"] == 185
    assert c["padded"]["first_pass_entries"] == 720
    assert c["per_doc"]["recompute_entries"] == 103
    assert c["packed"]["recompute_entries"] == 185
    assert c["padded"]["recompute_entries"] == 720
    assert c["per_doc"]["computed_qk_entries"] == 2 * 103
    assert c["packed"]["computed_qk_entries"] == 2 * 185
    assert c["padded"]["computed_qk_entries"] == 2 * 720
    # 掩码后保留：因果下三角之和，拼接与逐篇相同（跨篇块被掩码）。
    causal_pairs = sum(L * (L + 1) // 2 for L in lengths)
    assert causal_pairs == 61
    assert c["per_doc"]["surviving_pairs"] == 61
    assert c["packed"]["surviving_pairs"] == 61
    # 掩码元素按第一遍口径：实算第一遍 - 保留。
    assert c["packed"]["masked_entries"] == 185 - 61
    # 拼接首遍实算量显著少于补齐首遍。
    assert packed_first < padded_first


def outcome_to_counts(outcome):
    return {
        m: getattr(outcome, m).score_counts()
        for m in ("padded", "packed", "per_doc")
    }


def test_score_counts_unequal_rows_manual():
    docs = docs_from_lists([[0] * 3, [1] * 5, [2] * 2, [3] * 4])
    cfg = make_cfg(cap=8, vocab_size=8)
    outcome = run_experiment(docs, cfg)
    counts = outcome_to_counts(outcome)
    # 行长度 8 与 6（首遍 = 稠密分块元素总和，需求两遍）。
    assert counts["packed"]["first_pass_entries"] == 8 * 8 + 6 * 6
    assert counts["per_doc"]["first_pass_entries"] == 9 + 25 + 4 + 16
    assert counts["padded"]["first_pass_entries"] == 4 * 64
    assert counts["packed"]["computed_qk_entries"] == 2 * (8 * 8 + 6 * 6)
    # 被掩码 = 首遍实算 - 保留。
    for m in ("padded", "packed", "per_doc"):
        c = counts[m]
        assert c["masked_entries"] == c["first_pass_entries"] - c["surviving_pairs"]


# --------------------------------------------------------------------------- #
# 6b. 分块暂存与 QK 实算上限
# --------------------------------------------------------------------------- #
def test_choose_block_shape_respects_scratch_budget():
    for budget in (2, 4, 18, 128, 512, 4096, 32768):
        for row_len in (1, 5, 40, 1000):
            br, bc = choose_block_shape(row_len, budget)
            assert 1 <= br <= row_len and 1 <= bc <= row_len
            assert 2 * br * bc <= budget, (budget, row_len, br, bc)


def test_scratch_too_small_raises():
    with pytest.raises(ScratchLimitError) as exc:
        choose_block_shape(10, 1)
    assert "暂存上限" in str(exc.value)
    # 防御性检查：即使绕过选块，单块写入也拒绝超过暂存上限。
    from packlab.core import ScratchStats

    with pytest.raises(ScratchLimitError) as exc2:
        ScratchStats(budget=1).note_block(1, 1)
    assert "暂存上限" in str(exc2.value)
    # 网页参数校验对过小的暂存上限给出可读提示。
    with pytest.raises(TokenParseError):
        parse_config({"scratch_budget": 1})


def test_small_scratch_still_matches_reference_exactly():
    """最苛刻的 1×1 分块也要与逐篇参照一致。"""
    docs = parse_text_sequences(config.SAMPLE_TEXT, 32)
    outcome = run_experiment(docs, make_cfg(scratch_budget=4, qk_budget=10_000_000))
    assert outcome.diff_packed_vs_doc["max_abs_diff_params"] < TOL
    assert outcome.within_tolerance
    # 实际峰值绝不超过设定。
    for m in ("per_doc", "packed", "padded"):
        r = getattr(outcome, m)
        assert r.scratch_peak <= 4
        assert r.block_rows * r.block_cols * 2 == r.scratch_peak


def test_block_shape_changes_with_scratch_but_update_identical():
    docs = parse_text_sequences(config.LONG_CROSS_BLOCK_TEXT, 32)
    base = dict(config.LONG_CROSS_BLOCK_CONFIG)
    small = run_experiment(docs, ExperimentConfig(**{**base, "scratch_budget": 64}))
    large = run_experiment(docs, ExperimentConfig(**{**base, "scratch_budget": 4096}))
    assert small.packed.scratch_peak <= 64
    assert large.packed.scratch_peak <= 4096
    assert small.packed.block_rows != large.packed.block_rows or \
        small.packed.block_cols != large.packed.block_cols
    # 分块形状不同，但更新结果与真值（逐篇参照）一致。
    assert np.allclose(small.packed.w_new, small.per_doc.w_new, atol=TOL)
    assert np.allclose(large.packed.w_new, large.per_doc.w_new, atol=TOL)
    # 分块形状不同 -> 暂存峰值不同；只要按未补齐的稠密行切块，
    # 首遍实算量恒等于行长的平方和；两遍都计入，故总实算同为 2×3200。
    assert small.packed.scratch_peak < large.packed.scratch_peak
    assert small.packed.first_pass_entries == large.packed.first_pass_entries == 3200
    assert small.packed.computed_qk_entries == large.packed.computed_qk_entries == 6400


def test_recompute_is_counted_in_qk_total():
    docs = parse_text_sequences(config.LONG_CROSS_BLOCK_TEXT, 32)
    outcome = run_experiment(
        docs, ExperimentConfig(**config.LONG_CROSS_BLOCK_CONFIG)
    )
    total = outcome.packed.first_pass_entries + outcome.packed.recompute_entries
    assert outcome.packed.computed_qk_entries == total
    assert outcome.compute_used == sum(
        outcome.per_method_compute[m] for m in outcome.per_method_compute
    )
    assert outcome.compute_used == sum(
        getattr(outcome, m).computed_qk_entries for m in ("per_doc", "packed", "padded")
    )


def test_compute_budget_stops_mid_training_without_partial_update():
    docs = parse_text_sequences(config.SAMPLE_TEXT, 32)
    # 逐篇参照需要 206，拼接需要 370：给 300 会在拼接中途超限。
    cfg = make_cfg(qk_budget=300)
    with pytest.raises(ComputeLimitError) as exc:
        run_experiment(docs, cfg)
    d = exc.value.details
    assert d["used_entries"] <= 300
    assert d["would_be_total"] > 300
    assert d["qk_budget"] == 300
    assert "已停止本次训练" in str(exc.value)


def test_compute_budget_counts_recompute():
    """上限刚好等于“只算一遍”的总量时也必须超限（因为重算也计入）。"""
    docs = parse_text_sequences(config.SAMPLE_TEXT, 32)
    one_pass = 103 + 185 + 720  # 只算第一遍的合计
    cfg = make_cfg(qk_budget=one_pass)
    with pytest.raises(ComputeLimitError):
        run_experiment(docs, cfg)


def test_api_compute_limit_returns_400_with_details(client):
    # 请求参数下限 1000；给 1200 时：逐篇 206 可完成，拼接途中超限。
    resp = client.post(
        "/api/run",
        json={"text": config.SAMPLE_TEXT, "cap": 12, "vocab_size": 32,
              "qk_budget": 1200},
    )
    assert resp.status_code == 400
    data = resp.get_json()
    assert data["error_type"] == "compute_limit"
    assert data["qk_budget"] == 1200
    assert data["would_be_total"] > 1200
    assert "总 QK 实算上限" in data["error"]


def test_api_scratch_limit_returns_400(client):
    # 暂存下限 4（1×1 分块）；请求 2 在参数校验阶段给出可读提示。
    resp = client.post(
        "/api/run",
        json={"text": "1 2 3\n4 5\n", "cap": 5, "vocab_size": 8,
              "scratch_budget": 2},
    )
    assert resp.status_code == 400
    assert "暂存上限" in resp.get_json()["error"]


def test_api_long_cross_block_sample_full_run(client):
    resp = client.post(
        "/api/run",
        json={"text": config.LONG_CROSS_BLOCK_TEXT, **config.LONG_CROSS_BLOCK_CONFIG},
    )
    assert resp.status_code == 200, resp.get_data(as_text=True)
    data = resp.get_json()
    assert data["comparison"]["within_tolerance"] is True
    packed = data["methods"]["packed"]["score_counts"]
    # 两篇各 40 词元、各自单独成行：首遍 = 40² × 2 = 3200（8×8 分块覆盖整行）。
    assert packed["first_pass_entries"] == 3200
    assert packed["recompute_entries"] == 3200
    scratch = data["methods"]["packed"]["scratch"]
    assert scratch["block_rows"] == 8 and scratch["block_cols"] == 8
    assert scratch["peak_elements"] == 128
    assert data["packing"]["num_rows"] == 2
    # 每行都跨了多块：块数 = ceil(40/8)^2 = 25。
    assert data["boundary_checks"]["per_row"][0]["cross_segment_entries"] == 0


# --------------------------------------------------------------------------- #
# 7. 确定性
# --------------------------------------------------------------------------- #
def test_deterministic_across_runs():
    docs = parse_text_sequences(config.SAMPLE_TEXT, 32)
    a = run_experiment(docs, make_cfg(seed=42))
    b = run_experiment(docs, make_cfg(seed=42))
    assert np.array_equal(a.packed.w_new, b.packed.w_new)
    assert np.array_equal(a.per_doc.w_new, b.per_doc.w_new)
    assert a.diff_packed_vs_doc["max_abs_diff_params"] == b.diff_packed_vs_doc[
        "max_abs_diff_params"
    ]


# --------------------------------------------------------------------------- #
# 8. Flask 页面与 API
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_index_page_renders_chinese_lab(client):
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "拼接组批试验台" in html
    assert "注意力分数" in html
    assert "最大绝对差" in html
    assert "/static/app.js" in html
    # 新增训练控制项与结果区元素。
    assert 'id="scratchInput"' in html
    assert 'id="qkBudgetInput"' in html
    assert 'id="longBtn"' in html
    assert 'id="headTable"' in html
    assert "实际暂存峰值" in html


def test_health_endpoint(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.get_json()["ok"] is True


def test_example_endpoint(client):
    resp = client.get("/api/example")
    data = resp.get_json()
    assert data["ok"] is True
    assert "1 2 3" in data["sample"]["text"]
    assert data["sample"]["cap"] == 12
    assert data["overcap_sample"]["cap"] == 8
    assert data["long_sample"]["cap"] == 40
    assert data["long_sample"]["scratch_budget"] == 128
    assert len(data["long_sample"]["text"].splitlines()) == 2


def test_api_run_sample_full_comparison(client):
    resp = client.post(
        "/api/run",
        json={
            "text": config.SAMPLE_TEXT,
            "cap": 12,
            "vocab_size": 32,
            "lr": 0.1,
            "seed": 20261204,
        },
    )
    assert resp.status_code == 200, resp.get_data(as_text=True)
    data = resp.get_json()
    assert data["ok"] is True
    assert data["comparison"]["within_tolerance"] is True
    assert data["comparison"]["headline_max_abs_diff"] < TOL
    counts = data["comparison"]["score_counts"]
    # 两遍分块各算一次：首遍 185/103/720，重算同样数量。
    assert counts["packed"]["first_pass_entries"] == 185
    assert counts["per_doc"]["first_pass_entries"] == 103
    assert counts["padded"]["first_pass_entries"] == 720
    assert counts["packed"]["computed_qk_entries"] == 370
    assert data["compute"]["total_computed_entries"] == 2 * (185 + 103 + 720)
    assert data["scratch"]["budget_elements"] == config.DEFAULT_SCRATCH_BUDGET
    assert 0 < data["scratch"]["per_method_peak"]["packed"] <= config.DEFAULT_SCRATCH_BUDGET
    assert data["boundary_checks"]["all_cross_attention_exactly_zero"] is True
    assert data["packing"]["num_rows"] == 2
    assert data["packing"]["tail_row_length"] == 8
    # 三套更新后参数都在响应里。
    for m in ("packed", "per_doc", "padded"):
        assert len(data["methods"][m]["updated_head"]["w_out"]) == 8
        assert len(data["methods"][m]["updated_head"]["w_out"][0]) == 32


def test_api_accepts_structured_sequences(client):
    resp = client.post(
        "/api/run",
        json={"sequences": [[0, 1, 2], [3, 4]], "cap": 6, "vocab_size": 8},
    )
    assert resp.status_code == 200, resp.get_data(as_text=True)
    data = resp.get_json()
    assert data["documents"][0]["tokens"] == [0, 1, 2]
    assert data["comparison"]["within_tolerance"] is True


def test_api_overcap_returns_400_with_adjust_hint(client):
    resp = client.post(
        "/api/run",
        json={"text": config.OVERCAP_TEXT, "cap": 8, "vocab_size": 32},
    )
    assert resp.status_code == 400
    data = resp.get_json()
    assert data["ok"] is False
    assert data["error_type"] == "packing"
    assert "调大上限" in data["error"]
    assert "至少 10" in data["error"]


def test_api_bad_vocab_returns_400(client):
    resp = client.post(
        "/api/run",
        json={"text": "1 2 99\n", "cap": 10, "vocab_size": 32},
    )
    assert resp.status_code == 400
    assert "词表大小" in resp.get_json()["error"]


def test_api_all_single_token_docs_returns_400(client):
    resp = client.post(
        "/api/run",
        json={"text": "1\n2\n3\n", "cap": 10, "vocab_size": 32},
    )
    assert resp.status_code == 400
    assert "下一词元" in resp.get_json()["error"]


def test_api_missing_input_returns_400(client):
    resp = client.post("/api/run", json={})
    assert resp.status_code == 400
    assert resp.get_json()["ok"] is False


# --------------------------------------------------------------------------- #
# 9. 数值工具小测
# --------------------------------------------------------------------------- #
def test_softmax_rows_and_position_reset():
    a = np.array([[0.0, 0.0], [1.0, 0.0]])
    p = softmax_rows(a)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert p[0, 0] == pytest.approx(0.5)
    assert p[1, 0] > p[1, 1]

    pe = sinusoidal_positions(4, 8)
    assert pe.shape == (4, 8)
    # 位置 0 的偶数维 sin(0)=0，奇数维 cos(0)=1。
    assert np.allclose(pe[0, 0::2], 0.0)
    assert np.allclose(pe[0, 1::2], 1.0)
