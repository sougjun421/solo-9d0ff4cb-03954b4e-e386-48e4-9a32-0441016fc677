"""实验默认配置与输入保护常量。

所有数值计算均为 float64，随机权重由固定种子的 ``numpy.random.Generator``
生成，保证同一初始权重可被三种跑法共享、结果可复现。
"""
from __future__ import annotations

#: 词表大小（词元 id 合法范围 [0, vocab_size)）。网页可改。
DEFAULT_VOCAB_SIZE = 32

#: 注意力 / 嵌入维度。本试验固定为 8 维单头，便于在网页上快速实跑与核对。
DEFAULT_D_MODEL = 8

#: 每个微批（拼接输入行）的默认词元上限。
DEFAULT_CAP = 12

#: 词元预测层 SGD 学习率（整组只做一次更新）。
DEFAULT_LR = 0.1

#: 固定随机种子：初始权重在所有跑法之间完全相同。
DEFAULT_SEED = 20261204

#: 拼接跑法与逐篇参照的单步更新允许最大绝对差（float64 浮点误差口径）。
UPDATE_TOL = 1e-8

#: 网页允许的最多篇数 / 词表范围 / 上限范围，防止误输入拖垮进程。
MAX_DOCS = 64
MIN_VOCAB_SIZE = 4
MAX_VOCAB_SIZE = 256
MIN_CAP = 1
MAX_CAP = 100_000

# --------------------------------------------------------------------------- #
# 分块训练：暂存上限与 QK 实算上限（训练员可在网页上调整）
# --------------------------------------------------------------------------- #
#: 训练员默认的暂存上限（元素数）：一个分块里**同时**存放的注意力分数矩阵
#: 与注意力权重矩阵的标量元素总数（即 2 * block_rows * block_cols）。
#: 默认 32768 元素 = 128 行 x 128 列的分块（2 * 128 * 128 = 32768 ≈ 256 KiB），
#: 足以让内置小样例与常见中等规模输入分块跑完。
DEFAULT_SCRATCH_BUDGET = 32_768

#: 暂存上限允许范围。下限 4 元素 = 1×1 分块（分数 1 + 权重 1）。
MIN_SCRATCH_BUDGET = 4
MAX_SCRATCH_BUDGET = 50_000_000

#: 一次训练允许的 QK 实算元素总数上限（跨行累计，**重算也计入**）。
#: 默认 800 万，约等于一次 2800×2800 的稠密注意力。
DEFAULT_QK_BUDGET = 8_000_000

MIN_QK_BUDGET = 1_000
MAX_QK_BUDGET = 2_000_000_000

#: 网页请求体上限（2 MiB）。
MAX_CONTENT_LENGTH = 2 * 1024 * 1024

#: 内置示例：长度 [8, 3, 5, 2, 1]，cap=12。
#: 贪心拼接得到两行：[篇0+篇1] 长度 11；[篇2+篇3+篇4] 长度 8（不等长尾批）。
SAMPLE_TEXT = """\
1 2 3 4 5 6 7 8
10 11 12
20 21 22 23 24
28 29
31
"""

SAMPLE_CONFIG = {
    "cap": DEFAULT_CAP,
    "vocab_size": DEFAULT_VOCAB_SIZE,
    "d_model": DEFAULT_D_MODEL,
    "lr": DEFAULT_LR,
    "seed": DEFAULT_SEED,
    "scratch_budget": DEFAULT_SCRATCH_BUDGET,
    "qk_budget": DEFAULT_QK_BUDGET,
}

#: 长篇跨块示例：两篇各 40 词元、cap=40，每篇单独占一个拼接行。
#: 按暂存上限 128 元素（8×8 分块）计算，40 长的行跨 5×5 个分块、触发重算。
LONG_CROSS_BLOCK_TEXT = """\
0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 0 1 2 3 4 5 6 7
7 6 5 4 3 2 1 0 31 30 29 28 27 26 25 24 23 22 21 20 19 18 17 16 15 14 13 12 11 10 9 8 7 6 5 4 3 2 1 0
"""

LONG_CROSS_BLOCK_CONFIG = {
    "cap": 40,
    "vocab_size": DEFAULT_VOCAB_SIZE,
    "d_model": DEFAULT_D_MODEL,
    "lr": DEFAULT_LR,
    "seed": DEFAULT_SEED,
    # 8×8 分块 = 2*64 = 128 元素/块；40 长的行会跨 5×5 个分块。
    "scratch_budget": 128,
    "qk_budget": DEFAULT_QK_BUDGET,
}

#: 单篇超过上限的示例（10 个词元，cap=8），用于演示“请调大上限”提示。
OVERCAP_TEXT = "0 1 2 3 4 5 6 7 8 9\n"
OVERCAP_CONFIG = {
    "cap": 8,
    "vocab_size": DEFAULT_VOCAB_SIZE,
    "d_model": DEFAULT_D_MODEL,
    "lr": DEFAULT_LR,
    "seed": DEFAULT_SEED,
    "scratch_budget": DEFAULT_SCRATCH_BUDGET,
    "qk_budget": DEFAULT_QK_BUDGET,
}
