"""按“每个微批的词元上限”把多篇短文贪心拼进同一输入行。

组批规则（确定性的 next-fit，按网页输入顺序）：

* 维护当前打开的拼接行与其已用词元数；
* 下一篇若能完整放入（``当前长度 + 本篇长度 <= cap``）就拼进当前行；
* 否则封存当前行，用该篇开启新行；
* 任何单篇长度超过 cap 都直接报错，提示调大上限（而不是截断）。

每个 :class:`PackedRow` 记录行内各篇的下标与段内起止位置；数值核心据此
让位置编码、因果掩码和预测目标都按“篇”重置，绝不跨篇。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .tokens import PackingError


@dataclass(frozen=True)
class Segment:
    """拼接行中的一篇文档片段。"""

    doc_index: int
    length: int
    start: int  # 在拼接行中的起始全局下标

    @property
    def end(self) -> int:
        return self.start + self.length


@dataclass(frozen=True)
class PackedRow:
    """一个微批输入行（多篇拼接，总词元数 <= cap）。"""

    row_index: int
    segments: tuple[Segment, ...]

    @property
    def length(self) -> int:
        return sum(seg.length for seg in self.segments)

    @property
    def doc_indices(self) -> tuple[int, ...]:
        return tuple(seg.doc_index for seg in self.segments)

    def to_dict(self, cap: int) -> dict:
        return {
            "row_index": self.row_index,
            "length": self.length,
            "cap": cap,
            "utilization": round(self.length / cap, 6) if cap else 0.0,
            "is_tail": False,  # 由 plan 统一标注最后一行
            "segments": [
                {
                    "doc_index": seg.doc_index,
                    "length": seg.length,
                    "start": seg.start,
                    "end": seg.end,
                }
                for seg in self.segments
            ],
        }


@dataclass(frozen=True)
class PackingPlan:
    rows: tuple[PackedRow, ...]
    cap: int
    doc_lengths: tuple[int, ...]

    @property
    def num_rows(self) -> int:
        return len(self.rows)

    @property
    def tail_row_length(self) -> int:
        return self.rows[-1].length if self.rows else 0

    def to_dict(self) -> dict:
        rows = []
        last = self.num_rows - 1
        for row in self.rows:
            d = row.to_dict(self.cap)
            d["is_tail"] = row.row_index == last
            rows.append(d)
        return {
            "cap": self.cap,
            "num_docs": len(self.doc_lengths),
            "num_rows": self.num_rows,
            "doc_lengths": list(self.doc_lengths),
            "tail_row_length": self.tail_row_length,
            "rows": rows,
        }


def pack_documents(doc_lengths: list[int] | tuple[int, ...], cap: int) -> PackingPlan:
    """把各篇长度按输入顺序贪心拼接成不超过 ``cap`` 的行。"""
    if not isinstance(cap, int) or cap < 1:
        raise PackingError(f"每个微批的词元上限必须是正整数，收到 {cap!r}。")
    lengths = tuple(int(n) for n in doc_lengths)
    if not lengths:
        raise PackingError("没有可组批的序列。")

    for i, length in enumerate(lengths, start=1):
        if length > cap:
            raise PackingError(
                f"第 {i} 篇序列有 {length} 个词元，超过每个微批的词元上限 {cap}；"
                f"单篇放不下，请调大上限（将 cap 调到至少 {length}）后重试，"
                f"系统不会截断任何单篇。"
            )

    rows: list[PackedRow] = []
    current_segments: list[Segment] = []
    current_len = 0

    def close_row() -> None:
        nonlocal current_segments, current_len
        if current_segments:
            rows.append(PackedRow(row_index=len(rows), segments=tuple(current_segments)))
        current_segments = []
        current_len = 0

    for doc_index, length in enumerate(lengths):
        if current_segments and current_len + length > cap:
            # 当前行放不下这一篇：封存当前行，另起新行。
            close_row()
        start = current_len
        current_segments.append(Segment(doc_index=doc_index, length=length, start=start))
        current_len += length

    close_row()
    return PackingPlan(rows=tuple(rows), cap=cap, doc_lengths=lengths)
