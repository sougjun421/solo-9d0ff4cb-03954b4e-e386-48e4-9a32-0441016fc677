#!/usr/bin/env python3
"""命令行复现实验：用内置混合长短示例跑三种跑法并打印核对报告。

用法（在仓库根目录）：
    .venv/bin/python scripts/demo.py
    python scripts/demo.py            # 系统 Python 需已安装 numpy / flask
"""
from __future__ import annotations

import os
import sys

# 允许直接从 scripts/ 目录运行时导入仓库根目录下的 packlab。
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from packlab import config  # noqa: E402
from packlab.core import outcome_to_dict, run_experiment  # noqa: E402
from packlab.tokens import ExperimentConfig, parse_text_sequences  # noqa: E402


def main() -> int:
    cfg = ExperimentConfig(
        cap=config.DEFAULT_CAP,
        vocab_size=config.DEFAULT_VOCAB_SIZE,
        d_model=config.DEFAULT_D_MODEL,
        lr=config.DEFAULT_LR,
        seed=config.DEFAULT_SEED,
        scratch_budget=config.DEFAULT_SCRATCH_BUDGET,
        qk_budget=config.DEFAULT_QK_BUDGET,
    )
    docs = parse_text_sequences(config.SAMPLE_TEXT, cfg.vocab_size)
    outcome = run_experiment(docs, cfg)
    data = outcome_to_dict(outcome)

    print("=" * 72)
    print("长短文档拼接组批对照实验（NumPy 单头因果注意力，仅训练词元预测层）")
    print("=" * 72)
    print(f"配置: cap={cfg.cap}, V={cfg.vocab_size}, d={cfg.d_model}, "
          f"lr={cfg.lr}, seed={cfg.seed}, 容差={config.UPDATE_TOL:.0e}")
    print("\n输入序列长度:", [len(d) for d in docs])
    print("组批计划:")
    for row in data["packing"]["rows"]:
        segs = ", ".join(f"篇{s['doc_index'] + 1}(L={s['length']})" for s in row["segments"])
        tail = " [尾批较短]" if row["is_tail"] else ""
        print(f"  微批 {row['row_index'] + 1}: 行长度 {row['length']}/{cfg.cap} "
              f"利用率 {row['utilization'] * 100:.0f}% -> {segs}{tail}")

    print("\n注意力分数计数（分块两遍，重算也计入）:")
    print(f"  {'跑法':<18}{'分块':>8}{'首遍':>10}{'重算':>10}{'实算合计':>12}"
          f"{'保留':>10}{'被掩码':>10}")
    for key in ("padded", "packed", "per_doc"):
        c = data["comparison"]["score_counts"][key]
        sc = data["methods"][key]["scratch"]
        label = data["methods"][key]["label"]
        blk = f"{sc['block_rows']}x{sc['block_cols']}"
        print(f"  {label:<18}{blk:>8}{c['first_pass_entries']:>10,}"
              f"{c['recompute_entries']:>10,}{c['computed_qk_entries']:>12,}"
              f"{c['surviving_pairs']:>10,}{c['masked_entries']:>10,}")
    print(f"  暂存上限 {data['scratch']['budget_elements']:,} 元素；"
          f"实际峰值 拼接={data['scratch']['per_method_peak']['packed']:,}，"
          f"逐篇={data['scratch']['per_method_peak']['per_doc']:,}，"
          f"补齐={data['scratch']['per_method_peak']['padded']:,}")
    saved = data["comparison"]["packed_vs_padded_first_pass_saved"]
    print(f"\n拼接相对补齐（首遍口径）: 少算 {saved['absolute_entries']:,} 个 QK 元素 "
          f"({saved['percent']:.2f}%)")
    comp = data["compute"]
    print(f"本次训练 QK 实算合计 {comp['total_computed_entries']:,} / 上限 "
          f"{comp['qk_budget_entries']:,}（重算计入: {comp['recompute_included']}）")

    pk = data["comparison"]["packed_vs_per_doc"]
    pad = data["comparison"]["padded_vs_per_doc"]
    print("\n单步更新一致性（同一初始权重，整组一次 SGD）:")
    print(f"  拼接 vs 逐篇: max|ΔW|={pk['max_abs_diff_w']:.3e}  "
          f"max|Δb|={pk['max_abs_diff_b']:.3e}  "
          f"max|Δ参数|={pk['max_abs_diff_params']:.3e}")
    print(f"                max|ΔH|={pk['max_abs_hidden']:.3e}  "
          f"max|Δlogits|={pk['max_abs_logits']:.3e}  loss差={pk['loss_abs_diff']:.3e}")
    print(f"  补齐 vs 逐篇: max|Δ参数|={pad['max_abs_diff_params']:.3e}")
    print(f"  损失: 拼接={outcome.packed.loss:.6f}  逐篇={outcome.per_doc.loss:.6f}  "
          f"补齐={outcome.padded.loss:.6f}  预测词元数={outcome.per_doc.n_predict}")

    b = data["boundary_checks"]
    print("\n拼接边界自测:")
    print(f"  跨篇注意力权重全局最大值 = {b['packed_max_cross_segment_attention']:.3e} "
          f"(严格为 0: {b['all_cross_attention_exactly_zero']})")
    print(f"  预测目标均为篇内下一词元 = {b['target_order_matches_within_doc_next_tokens']}")

    ok = outcome.within_tolerance and b["all_cross_attention_exactly_zero"] and \
        b["target_order_matches_within_doc_next_tokens"]
    print("\n" + ("✅ 核对通过：拼接与逐篇单步更新在浮点误差内一致，边界无泄漏。"
                  if ok else "❌ 核对失败！"))
    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
