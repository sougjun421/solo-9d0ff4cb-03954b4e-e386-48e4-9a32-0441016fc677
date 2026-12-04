"""词元序列解析与校验。

网页文本框约定：每行一篇整数词元序列，词元之间用空格、逗号、中文逗号或
方括号等分隔均可（用正则抽取整数）。JSON API 也可以直接传
``{"sequences": [[...], ...]}``。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from . import config

_INTEGER_RE = re.compile(r"[+-]?\d+")


class LabError(ValueError):
    """面向网页的可展示错误（消息可直接给用户看）。

    ``details`` 是可选的机器可读附加信息（如已实算的元素数、上限），API 会把它
    原样合并进错误 JSON，前端据此展示“超限”细节。
    """

    error_type = "lab_error"

    def __init__(self, message: str, **details) -> None:
        super().__init__(message)
        self.details = details


class TokenParseError(LabError):
    error_type = "token_parse"


class PackingError(LabError):
    error_type = "packing"


class ScratchLimitError(LabError):
    """训练员的暂存上限不足以容纳一个（分数 + 权重）块。"""

    error_type = "scratch_limit"


class ComputeLimitError(LabError):
    """下一次分块计算会突破训练的总 QK 实算上限，训练被提前停止。"""

    error_type = "compute_limit"


class InputTooLarge(LabError):
    error_type = "too_large"


@dataclass(frozen=True)
class ExperimentConfig:
    """一次对照实验的数值与组批配置。

    * ``cap``            每个微批（拼接输入行）的词元上限；
    * ``scratch_budget`` 训练员设置的暂存上限：**同时**存放的注意力分数元素
                         与注意力权重元素的总数（fused 块里的 2 份）；
    * ``qk_budget``      本次训练允许的 QK 实算元素总数上限（含重算）。
    """

    cap: int = config.DEFAULT_CAP
    vocab_size: int = config.DEFAULT_VOCAB_SIZE
    d_model: int = config.DEFAULT_D_MODEL
    lr: float = config.DEFAULT_LR
    seed: int = config.DEFAULT_SEED
    scratch_budget: int = config.DEFAULT_SCRATCH_BUDGET
    qk_budget: int = config.DEFAULT_QK_BUDGET

    def to_dict(self) -> dict:
        return {
            "cap": self.cap,
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "lr": self.lr,
            "seed": self.seed,
            "scratch_budget": self.scratch_budget,
            "qk_budget": self.qk_budget,
        }


def _coerce_int(value, name: str, *, minimum: int, maximum: int, default: int) -> int:
    if value is None or value == "":
        return default
    if isinstance(value, bool):  # bool 是 int 子类，显式拒绝
        raise TokenParseError(f"参数 {name} 必须是整数。")
    try:
        # 容忍 "12"、12.0 这类输入，但不接受 12.5
        if isinstance(value, float):
            if not float(value).is_integer():
                raise ValueError
            iv = int(value)
        else:
            iv = int(str(value).strip())
    except (TypeError, ValueError):
        raise TokenParseError(f"参数 {name} 必须是整数，收到：{value!r}。") from None
    if not (minimum <= iv <= maximum):
        raise TokenParseError(f"参数 {name} 必须在 [{minimum}, {maximum}] 之间，收到 {iv}。")
    return iv


def _coerce_float(value, name: str, *, minimum: float, maximum: float, default: float) -> float:
    if value is None or value == "":
        return default
    try:
        fv = float(value)
    except (TypeError, ValueError):
        raise TokenParseError(f"参数 {name} 必须是数字，收到：{value!r}。") from None
    if not (minimum <= fv <= maximum):
        raise TokenParseError(f"参数 {name} 必须在 [{minimum}, {maximum}] 之间，收到 {fv}。")
    return fv


def parse_config(payload: dict | None) -> ExperimentConfig:
    """从请求 JSON / 表单字典解析实验配置并做范围校验。"""
    payload = payload or {}
    return ExperimentConfig(
        cap=_coerce_int(
            payload.get("cap"), "每个微批的词元上限 cap",
            minimum=config.MIN_CAP, maximum=config.MAX_CAP,
            default=config.DEFAULT_CAP,
        ),
        vocab_size=_coerce_int(
            payload.get("vocab_size"), "词表大小",
            minimum=config.MIN_VOCAB_SIZE, maximum=config.MAX_VOCAB_SIZE,
            default=config.DEFAULT_VOCAB_SIZE,
        ),
        d_model=config.DEFAULT_D_MODEL,  # 本试验固定 8 维单头，页面不开放
        lr=_coerce_float(
            payload.get("lr"), "学习率",
            minimum=1e-6, maximum=10.0, default=config.DEFAULT_LR,
        ),
        seed=_coerce_int(
            payload.get("seed"), "随机种子",
            minimum=0, maximum=2**31 - 1, default=config.DEFAULT_SEED,
        ),
        scratch_budget=_coerce_int(
            payload.get("scratch_budget"), "暂存上限",
            minimum=config.MIN_SCRATCH_BUDGET, maximum=config.MAX_SCRATCH_BUDGET,
            default=config.DEFAULT_SCRATCH_BUDGET,
        ),
        qk_budget=_coerce_int(
            payload.get("qk_budget"), "QK 实算总上限",
            minimum=config.MIN_QK_BUDGET, maximum=config.MAX_QK_BUDGET,
            default=config.DEFAULT_QK_BUDGET,
        ),
    )


def tokens_from_line(line: str, line_no: int, vocab_size: int) -> np.ndarray:
    """把一行文本解析成 int64 词元数组并校验 id 范围。"""
    numbers = _INTEGER_RE.findall(line)
    if not numbers:
        raise TokenParseError(f"第 {line_no} 行没有解析到整数词元（每行一篇序列）。")
    tokens = np.asarray([int(x) for x in numbers], dtype=np.int64)
    bad = tokens[(tokens < 0) | (tokens >= vocab_size)]
    if bad.size:
        raise TokenParseError(
            f"第 {line_no} 行存在越界词元 id {int(bad[0])}；"
            f"合法范围是 [0, {vocab_size - 1}]。请改用范围内的整数，或把“词表大小”调大到至少 "
            f"{int(tokens.max()) + 1}。"
        )
    return tokens


def parse_text_sequences(text: str, vocab_size: int) -> list[np.ndarray]:
    """解析文本框：非空行各为一篇序列，空行忽略。"""
    if text is None or not str(text).strip():
        raise TokenParseError("请先填入至少一篇整数词元序列（每行一篇）。")
    docs: list[np.ndarray] = []
    for line_no, raw_line in enumerate(str(text).splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        docs.append(tokens_from_line(line, line_no, vocab_size))
    if not docs:
        raise TokenParseError("没有解析到任何序列：请每行填入一篇整数词元序列。")
    if len(docs) > config.MAX_DOCS:
        raise TokenParseError(f"一次最多提交 {config.MAX_DOCS} 篇序列，当前 {len(docs)} 篇。")
    return docs


def parse_json_sequences(raw: object, vocab_size: int) -> list[np.ndarray]:
    """解析 ``{"sequences": [[...], ...]}`` 形式的结构化输入。"""
    if not isinstance(raw, list) or not raw:
        raise TokenParseError("JSON 字段 sequences 必须是非空的二维整数数组。")
    if len(raw) > config.MAX_DOCS:
        raise TokenParseError(f"一次最多提交 {config.MAX_DOCS} 篇序列，当前 {len(raw)} 篇。")
    docs: list[np.ndarray] = []
    for i, seq in enumerate(raw, start=1):
        if isinstance(seq, str):
            # 兼容 ["1 2 3", "4, 5"] 这种“每行一篇”的字符串数组。
            arr = tokens_from_line(seq, i, vocab_size)
        elif isinstance(seq, (list, tuple)):
            if not seq:
                raise TokenParseError(f"第 {i} 篇序列为空；请至少填入一个词元。")
            try:
                arr = np.asarray([int(t) for t in seq], dtype=np.int64)
            except (TypeError, ValueError):
                raise TokenParseError(f"第 {i} 篇序列包含无法转成整数的词元。") from None
        else:
            raise TokenParseError(f"第 {i} 篇序列必须是整数数组或字符串。")
        if arr.size == 0:
            raise TokenParseError(f"第 {i} 篇序列为空；请至少填入一个词元。")
        bad = arr[(arr < 0) | (arr >= vocab_size)]
        if bad.size:
            raise TokenParseError(
                f"第 {i} 篇存在越界词元 id {int(bad[0])}，合法范围 [0, {vocab_size - 1}]；"
                f"请把词表大小调大到至少 {int(arr.max()) + 1}。"
            )
        docs.append(arr)
    return docs


def parse_request_docs(payload: dict, cfg: ExperimentConfig) -> list[np.ndarray]:
    """统一入口：优先结构化 sequences，否则解析 text 文本框。"""
    if payload.get("sequences") is not None:
        return parse_json_sequences(payload["sequences"], cfg.vocab_size)
    text = payload.get("text")
    if text is None:
        raise TokenParseError("请求中缺少 text 或 sequences 字段。")
    return parse_text_sequences(text, cfg.vocab_size)


def parse_training_budgets(payload: dict) -> tuple[int | None, int | None]:
    """把暂存上限 / QK 总上限的原始值解析成整数（None 表示沿用页面值）。

    只做类型与范围校验，范围常量在 :mod:`config`；单独抽出来便于 API 清晰
    回报“哪一项参数不合法”。
    """
    scratch = _coerce_int(
        payload.get("scratch_budget"), "暂存上限",
        minimum=config.MIN_SCRATCH_BUDGET, maximum=config.MAX_SCRATCH_BUDGET,
        default=config.DEFAULT_SCRATCH_BUDGET,
    )
    qk = _coerce_int(
        payload.get("qk_budget"), "QK 实算总上限",
        minimum=config.MIN_QK_BUDGET, maximum=config.MAX_QK_BUDGET,
        default=config.DEFAULT_QK_BUDGET,
    )
    return scratch, qk
