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

#: 每种跑法单次 QK^T 实算标量数的保护上限（约对应 5000x5000 矩阵）。
MAX_RAW_SCORE_ELEMENTS_PER_METHOD = 25_000_000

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
}

#: 单篇超过上限的示例（10 个词元，cap=8），用于演示“请调大上限”提示。
OVERCAP_TEXT = "0 1 2 3 4 5 6 7 8 9\n"
OVERCAP_CONFIG = {
    "cap": 8,
    "vocab_size": DEFAULT_VOCAB_SIZE,
    "d_model": DEFAULT_D_MODEL,
    "lr": DEFAULT_LR,
    "seed": DEFAULT_SEED,
}
