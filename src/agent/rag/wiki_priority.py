"""Wiki 第二阶段提取的热点优先级队列。

双轨检索命中的 wiki 词条、原文本切片、wiki 来源切片都会记为热点；
后台 refine 与 dreaming 抽检优先处理热点文档。状态持久化到
``<wiki_root>/.wiki-priority.json``，跨检索/跨请求有效。
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from ..atomic_io import atomic_write_json, backup_corrupt

STATE_FILE = ".wiki-priority.json"
STATE_VERSION = 1
MANIFEST_FILE = ".wiki-build.json"
# 热点半衰期 7 天；超过 30 天无命中则清理。
HALF_LIFE_DAYS = 7.0
EXPIRE_DAYS = 30.0


def _safe_text(value: Any) -> str:
    return "" if value is None else str(value)


def _load(root: Path) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "version": STATE_VERSION, "updated_at": 0.0,
        "last_query_key": "", "entries": {},
    }
    try:
        loaded = json.loads((Path(root) / STATE_FILE).read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and isinstance(loaded.get("entries"), dict):
            state.update(loaded)
    except (OSError, ValueError):
        path = Path(root) / STATE_FILE
        if path.exists():
            backup_corrupt(str(path))
    return state


def _save(root: Path, state: Dict[str, Any]) -> None:
    state["version"] = STATE_VERSION
    state["updated_at"] = time.time()
    entries = state.get("entries") or {}
    if len(entries) > 500:
        keep = sorted(
            entries.items(),
            key=lambda kv: float(kv[1].get("score") or 0), reverse=True)[:500]
        state["entries"] = dict(keep)
    atomic_write_json(str(Path(root) / STATE_FILE), state, indent=2)


def _manifest_rel_index(root: Path) -> Tuple[Dict[str, str], Dict[str, str], Set[str]]:
    source_to_rel: Dict[str, str] = {}
    wiki_to_rel: Dict[str, str] = {}
    rels: Set[str] = set()
    try:
        manifest = json.loads(
            (Path(root) / MANIFEST_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return source_to_rel, wiki_to_rel, rels
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, dict):
        return source_to_rel, wiki_to_rel, rels
    for rel, record in files.items():
        rels.add(rel)
        if not isinstance(record, dict):
            continue
        wiki_rel = _safe_text(record.get("wiki"))
        if wiki_rel:
            wiki_to_rel[wiki_rel] = rel
            wiki_to_rel[Path(wiki_rel).name] = rel
        # 冲突时不覆盖：一个 source 被多个 wiki 引用时不能把所有热点塞给
        # 最后一个条目；保留首个稳定映射，避免误判用户命中的文档。
        source_to_rel.setdefault(str(record.get("source_md") or rel), rel)
        for ref in record.get("source_chunks") or []:
            if isinstance(ref, dict):
                source = _safe_text(ref.get("source"))
                if source:
                    source_to_rel.setdefault(source, rel)
    return source_to_rel, wiki_to_rel, rels


def _add_entry(
    state: Dict[str, Any], rel: str, weight: float,
    source: str = "", doc_name: str = "", chunk_index: Optional[int] = None,
) -> None:
    if not rel or weight <= 0:
        return
    entries = state.setdefault("entries", {})
    entry = entries.get(rel)
    if not isinstance(entry, dict):
        entry = {
            "score": 0.0, "hits": 0, "first_hit": time.time(),
            "last_hit": 0.0, "last_refined": 0.0,
            "sources": [], "doc_names": [], "hot_chunks": [],
        }
        entries[rel] = entry
    now = time.time()
    elapsed_days = max(0.0, now - float(entry.get("last_hit") or now)) / 86400
    entry["score"] = float(entry.get("score") or 0.0) * (
        2 ** (-elapsed_days / HALF_LIFE_DAYS))
    entry["score"] = round(float(entry.get("score") or 0.0) + weight, 6)
    entry["hits"] = int(entry.get("hits") or 0) + 1
    entry["last_hit"] = now
    for key, value in (("sources", source), ("doc_names", doc_name)):
        if value:
            items = entry.setdefault(key, [])
            if value not in items:
                items.append(value)
    if chunk_index is not None:
        chunks = entry.setdefault("hot_chunks", [])
        if chunk_index not in chunks:
            chunks.append(chunk_index)


def record_hits(
    wiki_root: str | Path,
    wiki_hits: Iterable[Dict[str, Any]],
    chunk_hits: Iterable[Dict[str, Any]],
    query: str = "",
) -> Dict[str, Any]:
    """把一次双轨检索的命中写入热点队列；返回本次热点 rel 列表。"""
    root = Path(wiki_root)
    target = root / STATE_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    source_to_rel, wiki_to_rel, valid_rels = _manifest_rel_index(root)
    state = _load(root)

    # 连续相同 query 不重复计分；不同 query 即使同文档也累加。
    query_key = hashlib.sha1((query or "").strip().encode("utf-8")).hexdigest()
    if query and state.get("last_query_key") == query_key:
        return {"hits": [], "state": state}

    touched: Set[str] = set()
    for rank, wiki in enumerate(wiki_hits or []):
        if not isinstance(wiki, dict):
            continue
        # wiki top1 权重最高，后续命中递减；确保用户当前最关心的文档先 refine。
        wiki_weight = max(0.1, 1.0 - rank * 0.15)
        rel = _safe_text(wiki.get("source_md"))
        if rel not in valid_rels:
            wiki_source = _safe_text(wiki.get("source"))
            rel = (wiki_to_rel.get(Path(wiki_source).name, "")
                   or wiki_to_rel.get(wiki_source, "")
                   or source_to_rel.get(wiki_source, ""))
        if rel:
            _add_entry(state, rel, wiki_weight)
            touched.add(rel)
        for ref in wiki.get("source_chunks") or []:
            if not isinstance(ref, dict):
                continue
            ref_rel = source_to_rel.get(_safe_text(ref.get("source")), rel)
            if ref_rel:
                try:
                    idx = int(ref.get("chunk_index"))
                except (TypeError, ValueError):
                    idx = None
                _add_entry(
                    state, ref_rel, 0.5,
                    _safe_text(ref.get("source")),
                    _safe_text(ref.get("doc_name")), idx)
                touched.add(ref_rel)
    for chunk in chunk_hits or []:
        if not isinstance(chunk, dict):
            continue
        source = _safe_text(chunk.get("source"))
        rel = source_to_rel.get(source, "")
        if not rel:
            # 兜底：chunk 的 source 是绝对路径，取 basename 与 source_md 匹配。
            base = Path(source).name
            rel = source_to_rel.get(base, "")
            if not rel:
                for candidate, mapped in source_to_rel.items():
                    if Path(candidate).name == base:
                        rel = mapped
                        break
        if not rel:
            continue
        try:
            idx = int(chunk.get("chunk_index"))
        except (TypeError, ValueError):
            idx = None
        _add_entry(state, rel, 0.3, source, Path(source).name, idx)
        touched.add(rel)

    # 清理已删除文档与过期热点。
    now = time.time()
    stale = [
        rel for rel, entry in (state.get("entries") or {}).items()
        if rel not in valid_rels
        or (now - float(entry.get("last_hit") or 0)) / 86400 > EXPIRE_DAYS
    ]
    for rel in stale:
        (state.get("entries") or {}).pop(rel, None)
    if query:
        state["last_query_key"] = query_key
    _save(root, state)
    return {"hits": sorted(touched), "state": state}


def prioritized_rels(
    wiki_root: str | Path, *, drafts_only: bool = False, limit: int = 0,
) -> List[str]:
    """按热点分数返回待优先处理的文件 rel。"""
    state = _load(wiki_root)
    entries = state.get("entries") or {}
    _source_to_rel, _wiki_to_rel, valid_rels = _manifest_rel_index(wiki_root)
    now = time.time()
    stale = [
        rel for rel, entry in entries.items()
        if rel not in valid_rels
        or (now - float(entry.get("last_hit") or 0)) / 86400 > EXPIRE_DAYS
    ]
    if stale:
        for rel in stale:
            entries.pop(rel, None)
        _save(wiki_root, state)
    items = []
    for rel, entry in entries.items():
        if not isinstance(entry, dict):
            continue
        if drafts_only and float(entry.get("last_refined") or 0) > 0:
            continue
        items.append((
            float(entry.get("score") or 0),
            float(entry.get("last_hit") or 0),
            rel))
    items.sort(key=lambda x: (x[0], x[1]), reverse=True)
    out = [rel for _score, _hit, rel in items]
    return out[:max(1, int(limit))] if limit > 0 else out


def mark_refined(wiki_root: str | Path, rels: Iterable[str]) -> List[str]:
    """标记热点已细化，降低权重但保留历史，避免反复抢占。"""
    state = _load(wiki_root)
    entries = state.get("entries") or {}
    changed = []
    for rel in rels or []:
        entry = entries.get(rel)
        if not isinstance(entry, dict):
            continue
        entry["last_refined"] = time.time()
        entry["score"] = round(float(entry.get("score") or 0) * 0.25, 6)
        changed.append(rel)
    if changed:
        _save(wiki_root, state)
    return changed
