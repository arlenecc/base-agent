"""Hybrid chunking: document structure + semantic splitting.

Combines the strengths of two approaches:

  1. **Structure-aware splitting** — Markdown headings (``#`` … ``######``)
     and blank-line paragraph boundaries delimit natural "sections" of a
     document, so a chunk never straddles a section boundary (preserving
     headings, lists, tables and code blocks as coherent units).

  2. **Semantic splitting** — within an over-long section, we fall back to
     chonkie's SemanticChunker (nomic-embed-text) to cut at topic boundaries
     rather than arbitrary character offsets.

Chunk sizing (all measured in tokens via the shared heuristic):
  * min 100 tokens — undersized sections are merged with their neighbours.
  * max 1000 tokens — over-long sections are split (semantically).
  * overlap 5% (50 tokens) — consecutive chunks borrow the tail sentence(s)
    of the previous chunk to preserve cross-boundary context.

The pipeline is:

    markdown text
      └─ _split_by_structure()          # headings + blank lines
           ├─ section ≤ 800 tokens → keep
           └─ section > 800 tokens → semantic_chunk_text() (chonkie)
      └─ _merge_to_target_size()        # merge undersized chunks to ≥100
      └─ _apply_overlap()               # 10% overlap, sentence-aligned
"""
from __future__ import annotations

import logging
import re
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

# Heading levels we treat as structural boundaries.  Lists/tables/code blocks
# stay inside their enclosing section (they follow a heading or blank line).
_HEADING_RE = re.compile(r"^(#{1,6})\s+\S", re.MULTILINE)


def hybrid_chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 50,
    min_chunk_size: int = 100,
    overlap_percent: float = 0.05,
    embedding_function=None,
    semantic_threshold: float = 0.55,
) -> List[str]:
    """Split text using structure + semantic hybrid chunking.

    Args:
        text: The (Markdown) text to split.
        chunk_size: Maximum chunk size in tokens (1000).
        chunk_overlap: Overlap in tokens (default 5% of chunk_size = 50).
        min_chunk_size: Minimum chunk size in tokens (100).
        overlap_percent: Overlap as a fraction of chunk_size.
        embedding_function: Optional ``embed_documents(list[str]) -> list``
            callable for semantic splitting of over-long sections.  When
            omitted, the shared nomic-embed-text singleton is used.

    Returns:
        List of chunk strings.
    """
    if not text or not text.strip():
        return []

    from .chunker import estimate_tokens

    # 原子块（代码块/表格）先占位保护：结构/语义切分都不得拆开它们。
    protected, atomic_map = _protect_atomic_blocks(text, chunk_size)
    source = protected

    # 80% 下限：禁止显著小于目标容量的碎片（短文档/尾片例外）。
    floor = max(int(min_chunk_size or 0), int(chunk_size * 0.8))

    chunks: List[str] = []
    for section in _split_by_structure(source):
        if estimate_tokens(section) <= chunk_size:
            chunks.append(section)
            continue
        # 章节过长：先按小节整体装箱。
        subs = _split_subsections(section)
        if len(subs) > 1:
            packed = _pack_units(subs, chunk_size, floor, source=source)
            expanded: List[str] = []
            for unit in packed:
                if estimate_tokens(unit) <= chunk_size:
                    expanded.append(unit)
                    continue
                # 单个小节仍超长：段落 → 语义 → 递归。
                paragraphs = [p for p in _split_by_paragraph(unit, chunk_size)
                              if estimate_tokens(p) <= chunk_size]
                if len(paragraphs) > 1:
                    expanded.extend(_pack_units(
                        paragraphs, chunk_size, floor, source=source))
                else:
                    sub = _semantic_split(
                        unit, chunk_size, embedding_function, semantic_threshold)
                    expanded.extend(sub or _recursive_split(unit, chunk_size))
            chunks.extend(expanded)
            continue
        # 无小节：段落优先，段落也失效才语义切。
        paragraphs = [p for p in _split_by_paragraph(section, chunk_size)
                      if estimate_tokens(p) <= chunk_size]
        if len(paragraphs) > 1:
            chunks.extend(_pack_units(paragraphs, chunk_size, floor, source=source))
        else:
            sub = _semantic_split(
                section, chunk_size, embedding_function, semantic_threshold)
            chunks.extend(sub or _recursive_split(section, chunk_size))

    # 合并仍低于 80% 的相邻片（只在同章内；尾片无法合并时保留）。
    merged = _merge_small_chunks(chunks, chunk_size, floor, source=source)
    with_overlap = _apply_overlap(
        merged, chunk_size, chunk_overlap, overlap_percent, source=source)
    return [_restore_atomic_blocks(c, atomic_map) for c in with_overlap]


# ---------------------------------------------------------------------------
# atomic blocks (code fences / Markdown tables)
# ---------------------------------------------------------------------------

_ATOMIC_PREFIX = "⟦WIKIATOMIC"


def _protect_atomic_blocks(text: str, chunk_size: int = 2000) -> tuple[str, dict]:
    """Replace short code/table blocks with size-preserving single-line markers.

    The marker is padded with a neutral character so token-based packing sees
    roughly the same budget as the original block.  ``_restore_atomic_blocks``
    puts the exact original text back after all cuts/overlaps are computed.
    """
    from .chunker import estimate_tokens

    lines = text.splitlines(keepends=True)
    out: List[str] = []
    mapping: dict = {}
    i = 0
    idx = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        fence = stripped[:3] if stripped.startswith(("```", "~~~")) else ""
        if fence:
            start = i
            i += 1
            while i < len(lines) and not lines[i].strip().startswith(fence):
                i += 1
            i = min(i + 1, len(lines))
            block = "".join(lines[start:i])
        elif raw.strip().startswith("|") and raw.strip().endswith("|"):
            start = i
            while (i < len(lines) and "|" in lines[i]
                   and lines[i].strip().startswith("|")):
                i += 1
            block = "".join(lines[start:i])
            if block.count("\n") < 1 and "---" not in block:
                out.append(block)
                continue
        else:
            out.append(raw)
            i += 1
            continue
        tokens = max(1, estimate_tokens(block))
        if tokens > chunk_size:
            # 超长代码块/表格允许按行切开：原子保护只承诺「不超长时完整」。
            out.append(block)
            continue
        # 句末标点让 overlap 只能从原子块开头 borrowing，避免占位符被切断。
        marker = f"{_ATOMIC_PREFIX}{idx}⟧。" + "原" * max(0, tokens - 13)
        mapping[marker] = block
        out.append(marker)
        idx += 1
    return "".join(out), mapping


def _restore_atomic_blocks(text: str, mapping: dict) -> str:
    for marker, block in mapping.items():
        text = text.replace(marker, block)
    return text


def _split_subsections(section: str) -> List[str]:
    """Split an over-long chapter into its sub-heading sections."""
    starts = _find_heading_starts(section)
    if not starts:
        return []
    levels = []
    for m in _HEADING_RE.finditer(section):
        levels.append(len(m.group(1)))
    if len(levels) != len(starts) or len(levels) < 2:
        return []
    parent = min(levels)
    sub_starts = [s for s, lv in zip(starts, levels) if lv > parent]
    if not sub_starts:
        return []
    out = []
    prefix = section[:sub_starts[0]].strip()
    if prefix:
        out.append(prefix)
    for i, start in enumerate(sub_starts):
        end = sub_starts[i + 1] if i + 1 < len(sub_starts) else len(section)
        piece = section[start:end].strip()
        if piece:
            out.append(piece)
    return out


def _pack_units(units: List[str], chunk_size: int, floor: int,
                source: Optional[str] = None) -> List[str]:
    """Pack whole units up to the token budget; avoid small fragments."""
    from .chunker import estimate_tokens

    out: List[str] = []
    current = ""
    current_tokens = 0
    for unit in units:
        n = estimate_tokens(unit)
        if not current:
            current, current_tokens = unit, n
            continue
        if current_tokens + n <= chunk_size:
            current = current + "\n\n" + unit
            current_tokens = estimate_tokens(current)
        else:
            out.append(current)
            current, current_tokens = unit, n
    if current:
        out.append(current)
    # 80% 下限：小片优先并入同章前片（不跨 120% 上限）。
    merged: List[str] = []
    for chunk in out:
        if (merged and estimate_tokens(chunk) < floor
                and estimate_tokens(merged[-1]) + estimate_tokens(chunk)
                <= int(chunk_size * 1.2)):
            merged[-1] = merged[-1] + "\n\n" + chunk
        else:
            merged.append(chunk)
    return merged


def _recursive_split(text: str, chunk_size: int) -> List[str]:
    """最后一级兜底：结构/段落/语义都失效时才递归切分。"""
    from .chunker import chunk_text

    return chunk_text(text, chunk_size, 0) or [text]


def _merge_small_chunks(chunks: List[str], chunk_size: int, floor: int,
                        source: Optional[str] = None) -> List[str]:
    from .chunker import estimate_tokens

    out: List[str] = []
    for chunk in chunks:
        if (out and estimate_tokens(chunk) < floor
                and estimate_tokens(out[-1]) + estimate_tokens(chunk)
                <= int(chunk_size * 1.2)):
            out[-1] = out[-1] + "\n\n" + chunk
        else:
            out.append(chunk)
    return out


# ---------------------------------------------------------------------------
# structure-aware split
# ---------------------------------------------------------------------------

def _find_heading_starts(
    text: str, ignore_fences: bool = False,
) -> Optional[List[int]]:
    """返回所有标题行的**绝对偏移**；遇到未闭合围栏时返回 ``None``。

    ``ignore_fences=True`` 时不识别围栏，用于未闭合代码块的重扫回退。

    Fenced code blocks (```` ``` ```` / ``~~``) are skipped: shell and Python
    comments inside them start with ``#`` and would otherwise be mistaken for
    Markdown headings, cutting code samples in half.  Only a fence of the same
    kind can close a fence (`` ``` `` is not closed by ``~~~``).
    """
    heading_starts: List[int] = []
    in_fence = False
    fence_marker = ""
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if not in_fence:
            if not ignore_fences and (stripped.startswith("```") or stripped.startswith("~~~")):
                in_fence = True
                fence_marker = stripped[:3]
                offset += len(line)
                continue
        else:
            if stripped.startswith(fence_marker):
                in_fence = False
                fence_marker = ""
            offset += len(line)
            continue
        if _HEADING_RE.match(line):
            heading_starts.append(offset)
        offset += len(line)
    if in_fence:
        return None      # 围栏未闭合
    return heading_starts


def _headings_with_levels(text: str) -> List[Tuple[int, int]]:
    """Return ``(offset, level)`` for headings outside fenced code blocks."""
    out: List[Tuple[int, int]] = []
    in_fence = False
    fence_marker = ""
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if not in_fence and (stripped.startswith("```")
                             or stripped.startswith("~~~")):
            in_fence, fence_marker = True, stripped[:3]
            offset += len(line)
            continue
        if in_fence:
            if stripped.startswith(fence_marker):
                in_fence, fence_marker = False, ""
            offset += len(line)
            continue
        m = _HEADING_RE.match(line)
        if m:
            out.append((offset, len(m.group(1))))
        offset += len(line)
    return out


def _split_by_structure(text: str) -> List[str]:
    """Split at chapter-level headings; keep each chapter's subsections with it.

    章节优先规则：只把**最高层级**标题作为顶层切点；小节在该章节超长时由
    `_split_subsections` 进一步处理，避免所有标题被平铺成同级碎片。
    """
    headings = _headings_with_levels(text)
    if not headings:
        return _split_by_paragraph(text, max_tokens=None)
    chapter_level = min(level for _, level in headings)
    starts = [start for start, level in headings if level == chapter_level]
    if not starts:
        return _split_by_paragraph(text, max_tokens=None)

    sections: List[str] = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(text)
        piece = text[start:end].strip()
        if piece:
            sections.append(piece)
    if starts[0] > 0:
        prefix = text[:starts[0]].strip()
        if prefix:
            sections.insert(0, prefix)
    return [s for s in sections if s.strip()]


def _split_by_paragraph(text: str, max_tokens: Optional[int]) -> List[str]:
    """Split by blank-line-separated paragraphs, optionally grouping up to
    ``max_tokens`` tokens per group."""
    from .chunker import estimate_tokens

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if max_tokens is None:
        return paragraphs

    # 超长段落保持完整单元，交给上层做语义切分；这里绝不提前硬切。
    paragraphs = [p for p in paragraphs if p.strip()]

    groups: List[str] = []
    current = ""
    # 增量维护当前组的 token 数：旧写法在每次追加时重新估算整个 current，
    # 组越长扫描越长 → 整段文本是 O(n²)，大章节下明显卡顿。
    current_tokens = 0
    for p in paragraphs:
        p_tokens = estimate_tokens(p)
        if not current:
            current = p
            current_tokens = p_tokens
        elif current_tokens + p_tokens <= max_tokens:
            current = current + "\n\n" + p
            current_tokens += p_tokens
        else:
            groups.append(current)
            current = p
            current_tokens = p_tokens
    if current:
        groups.append(current)
    return groups


# ---------------------------------------------------------------------------
# semantic split (chonkie) for over-long sections
# ---------------------------------------------------------------------------

def _semantic_split(section: str, chunk_size: int, embedding_function,
                    semantic_threshold: float = 0.55) -> Optional[List[str]]:
    try:
        from .semantic_chunker import semantic_chunk_text

        return semantic_chunk_text(
            section,
            chunk_size=chunk_size,
            chunk_overlap=0,  # overlap applied later, uniformly across all chunks
            min_chunk_size=1,  # no merging here; done globally after
            overlap_percent=0.0,
            embedding_function=embedding_function,
            semantic_threshold=semantic_threshold,
        )
    except Exception as e:
        logger.warning("semantic split failed, falling back to paragraphs: %s", e)
        return None


# ---------------------------------------------------------------------------
# merge + overlap (reuse the semantic_chunker helpers for consistency)
# ---------------------------------------------------------------------------

def _merge_to_target_size(chunks: List[str], chunk_size: int, min_chunk_size: int,
                          source: Optional[str] = None) -> List[str]:
    from .semantic_chunker import _merge_to_target_size as _m
    return _m(chunks, chunk_size, min_chunk_size, source=source)


def _apply_overlap(
    chunks: List[str],
    chunk_size: int,
    chunk_overlap: int,
    overlap_percent: float,
    source: Optional[str] = None,
) -> List[str]:
    from .semantic_chunker import _apply_overlap as _o
    return _o(chunks, chunk_size, chunk_overlap, overlap_percent, source=source)
