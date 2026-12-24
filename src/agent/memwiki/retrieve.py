"""每轮回复前的长期记忆自动检索、阈值过滤与打分融合。

流程：
1. 用户画像常驻（每次自动注入上下文，见 :func:`build_injection`）；
2. 其余记忆按需检索：MixSegment + FTS5 bm25 加权召回；
3. 相关性低于阈值的直接丢弃，避免无关记忆引入；
4. 通过阈值的再做结构化过滤（user / scope / type）；
5. 融合相关性、新近度、重要性、历史使用率（含提权 boost）排序，最多 5 条；
6. 命中后读取对应 Markdown 原文返回，供模型参考总结回复。
"""
from __future__ import annotations

import math
import re
import time
from typing import Any, Dict, Iterable, List, Optional

from ..rag.wiki_index import clean_markdown, mix_segment
from .store import STATUS_ACTIVE, MemWikiStore

DEFAULT_RELEVANCE_THRESHOLD = 0.35
DEFAULT_MAX_INJECT = 5
# 新近度半衰期（天）
RECENCY_HALF_LIFE_DAYS = 14.0
MAX_INJECT_CHARS = 3200
MAX_ENTRY_CHARS = 700

ALLOWED_SCOPES = frozenset({
    "profile", "general", "project", "task", "tool", "user",
})
ALLOWED_TYPES = frozenset({
    "profile", "preference", "constraint", "correction", "procedure",
    "entity", "episode", "task_state", "todo", "fact",
})


def _safe_text(value: Any) -> str:
    return "" if value is None else str(value)


def token_coverage(query_tokens: Iterable[str], text: str) -> float:
    """查询词在词条标题/标签/双链/正文中的覆盖率。"""
    tokens = set(query_tokens)
    if not tokens:
        return 0.0
    corpus = set(mix_segment(clean_markdown(text)))
    if not corpus:
        return 0.0
    return len(tokens & corpus) / len(tokens)


def _hit_corpus(hit: Dict[str, Any]) -> str:
    return " ".join([
        _safe_text(hit.get("title")), _safe_text(hit.get("tags")),
        _safe_text(hit.get("links")), _safe_text(hit.get("text")),
    ])


def relevance_score(hit: Dict[str, Any], query_tokens: Iterable[str], *,
                    coverage: Optional[float] = None) -> float:
    """归一化相关性 = 查询词覆盖率 + BM25 强度。"""
    if coverage is None:
        coverage = token_coverage(query_tokens, _hit_corpus(hit))
    score = max(0.0, float(hit.get("score") or 0.0))
    bm25_norm = score / (score + 3.0)
    return round(0.65 * coverage + 0.35 * bm25_norm, 6)


def fused_score(hit: Dict[str, Any], relevance: float, *,
                now: Optional[float] = None) -> float:
    """融合相关性、新近度、重要性、历史使用率（含提权 boost）。"""
    ts = now if now is not None else time.time()
    known = float(hit.get("effective_at") or hit.get("known_at") or 0.0)
    age_days = max(0.0, (ts - known) / 86400.0) if known else 0.0
    recency = 2 ** (-age_days / RECENCY_HALF_LIFE_DAYS)
    importance = max(1, min(5, int(hit.get("importance") or 3))) / 5.0
    usage = max(0, int(hit.get("usage_count") or 0))
    boost = max(0.0, min(1.0, float(hit.get("boost") or 0.0)))
    usage_norm = min(1.0, (usage + boost * 3.0) / 6.0)
    return round(
        0.50 * relevance
        + 0.15 * recency
        + 0.20 * importance
        + 0.15 * usage_norm
        + 0.15 * boost,
        6,
    )


def retrieve_for_turn(
    store: MemWikiStore,
    query: str,
    *,
    user: str = "global",
    max_items: int = DEFAULT_MAX_INJECT,
    relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
    allowed_scopes: Optional[Iterable[str]] = None,
    allowed_types: Optional[Iterable[str]] = None,
    now: Optional[float] = None,
    record_usage: bool = True,
) -> List[Dict[str, Any]]:
    """按用户问句检索长期记忆，过滤、打分并返回带 Markdown 原文的条目。"""
    query = _safe_text(query).strip()
    if not query:
        return []
    tokens = mix_segment(query)
    if not tokens:
        return []
    limit = max(1, min(int(max_items or DEFAULT_MAX_INJECT), DEFAULT_MAX_INJECT))
    scopes = set(allowed_scopes) if allowed_scopes is not None else ALLOWED_SCOPES
    types = set(allowed_types) if allowed_types is not None else ALLOWED_TYPES
    # 结构化过滤下推到 SQL：避免召回被过滤耗尽导致不足 limit 条。
    candidates = store.search(
        query, top_k=max(20, limit * 4), include_archived=False,
        user=user or "global", scope=scopes, types=types)
    min_coverage = 0.5 if len(set(tokens)) == 1 else 0.34
    scored: List[Dict[str, Any]] = []
    for hit in candidates:
        # 结构化过滤：user/scope/type 已由 store.search 完成，这里兜底 status。
        if hit.get("status") != STATUS_ACTIVE:
            continue
        coverage = token_coverage(tokens, _hit_corpus(hit))
        if coverage < min_coverage:
            continue
        rel = relevance_score(hit, tokens, coverage=coverage)
        if rel < relevance_threshold:
            continue
        hit["relevance"] = rel
        hit["fused_score"] = fused_score(hit, rel, now=now)
        scored.append(hit)
    scored.sort(key=lambda h: h["fused_score"], reverse=True)
    selected = scored[:limit]
    if record_usage:
        for hit in selected:
            try:
                store.record_usage(hit["file_path"], now=now)
                hit["usage_count"] = int(hit.get("usage_count") or 0) + 1
            except Exception:  # pragma: no cover - 使用统计失败不影响回复
                pass
    return selected


def build_injection(
    store: MemWikiStore,
    query: str,
    *,
    user: str = "global",
    max_items: int = DEFAULT_MAX_INJECT,
    relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
    max_chars: int = MAX_INJECT_CHARS,
    now: Optional[float] = None,
) -> str:
    """组装常驻用户画像 + 按需召回记忆（≤5 条）的上下文注入段。"""
    parts: List[str] = []
    # 1) 用户画像常驻：每次自动注入，不占用按需检索的 5 条配额。
    profile = [
        e for e in store.profile_entries()
        if e["user"] in ("global", user or "global")
    ]
    if profile:
        profile.sort(key=lambda e: (e["importance"], e["known_at"]), reverse=True)
        lines = []
        used = 0
        for e in profile[:5]:
            body_lines = [
                ln for ln in _safe_text(e.get("body")).strip().splitlines()
                if not ln.strip().startswith("#")
            ]
            body = " ".join(ln.strip() for ln in body_lines if ln.strip())
            if len(body) > MAX_ENTRY_CHARS:
                body = body[:MAX_ENTRY_CHARS] + "…"
            lines.append(f"- {e['title']}: {body}")
            used += len(lines[-1])
            if used >= max_chars // 2:
                break
        if lines:
            parts.append("# User profile (persistent)\n" + "\n".join(lines))
    # 2) 其余记忆按需检索。
    hits = retrieve_for_turn(
        store, query, user=user, max_items=max_items,
        relevance_threshold=relevance_threshold, now=now)
    if hits:
        lines = []
        used = 0
        room = max_chars - sum(len(p) for p in parts)
        for h in hits[:DEFAULT_MAX_INJECT]:
            body = _safe_text(h.get("text")).strip().replace("\n", " ")
            if len(body) > MAX_ENTRY_CHARS:
                body = body[:MAX_ENTRY_CHARS] + "…"
            line = f"- [{h['file_path']}] {body}"
            if used + len(line) > room and lines:
                break
            lines.append(line)
            used += len(line)
        if lines:
            parts.append(
                "# Long-term memory (auto-recalled; from memwiki)\n"
                + "\n".join(lines))
    return "\n\n".join(parts)
