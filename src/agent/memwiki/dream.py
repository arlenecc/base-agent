"""记忆 Wiki 的生命周期与 Dreaming 整理。

参考 ``src/agent/rag/wiki_dream.py`` 的轮换抽检 + consolidation 机制：
1. 双时间轴/TTL 到期 → 遗忘（打「遗忘」标签，退出 FTS 索引，不再检索采用）；
2. 有效期内长期未使用 → 降级 archive（打「归档」标签，可主动搜索但不自动注入）；
3. 有效期内反复使用 → 提权（boost 上升，检索时优先采用）；
4. 轮换抽检词条，合并重复、按新旧消解矛盾、补齐元数据，提升记忆质量。
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..atomic_io import atomic_write_json, atomic_write_text, backup_corrupt
from .store import (
    ARCHIVE_TAG, BOOST_USAGE_THRESHOLD, FORGOT_TAG, STATUS_ACTIVE,
    STATUS_ARCHIVED, STATUS_FORGOTTEN, MemWikiStore, _now_iso,
)

logger = logging.getLogger(__name__)

STATE_FILE = ".memwiki-dream.json"
STATE_VERSION = 1

_CONFLICT_RE = re.compile(
    r"(?i)\bCONFLICT\b|\bwas\s+.+?\buntil\b|不再|改为|纠正|以.{1,12}为准|实际上")
_CONSOLIDATION_MARKER = "## Dream Consolidation"


def _safe_text(value: Any) -> str:
    return "" if value is None else str(value)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", _safe_text(text).strip().lower())


def _load_state(root: Path) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "version": STATE_VERSION, "cursor": 0, "passes": 0,
        "last_run": 0.0, "history": [],
    }
    try:
        loaded = json.loads((root / STATE_FILE).read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            state.update(loaded)
    except (OSError, ValueError):
        path = root / STATE_FILE
        if path.exists():
            backup_corrupt(str(path))
    if not isinstance(state.get("history"), list):
        state["history"] = []
    return state


def _save_state(root: Path, state: Dict[str, Any]) -> None:
    state["version"] = STATE_VERSION
    history = state.get("history") or []
    state["history"] = history[-20:]
    atomic_write_json(str(root / STATE_FILE), state, indent=2)


def _set_status(store: MemWikiStore, entry: Dict[str, Any], status: str,
                **extra: Any) -> None:
    tags = [t for t in entry.get("tags", [])
            if t not in (FORGOT_TAG, ARCHIVE_TAG)]
    if status == STATUS_FORGOTTEN:
        tags.append(FORGOT_TAG)
    elif status == STATUS_ARCHIVED:
        tags.append(ARCHIVE_TAG)
    changes: Dict[str, Any] = {"status": status, "tags": tags}
    changes.update(extra)
    store.update_meta(entry["file_path"], **changes)


def apply_lifecycle(
    store: MemWikiStore,
    *,
    now: Optional[float] = None,
    archive_unused_days: float = 14.0,
) -> Dict[str, Any]:
    """对全部词条执行遗忘、归档与提权，返回变动统计。"""
    ts = now if now is not None else time.time()
    stats: Dict[str, Any] = {
        "forgotten": [], "archived": [], "boosted": [], "restored": [],
    }
    for entry in store.all_entries(include_forgotten=True):
        rel = entry["file_path"]
        status = entry["status"]
        expires_at = entry["expires_at"] or 0.0
        # 1) 超过有效期 → 遗忘（不再采用）
        if status != STATUS_FORGOTTEN and expires_at and ts > expires_at:
            _set_status(store, entry, STATUS_FORGOTTEN)
            stats["forgotten"].append(rel)
            continue
        if status == STATUS_FORGOTTEN:
            # 已遗忘的条目不自动复活；需显式 restore。
            continue
        usage = int(entry.get("usage_count") or 0)
        boost = float(entry.get("boost") or 0.0)
        # 归档按「何时知道 / 最近使用」计；effective_at 可以是历史生效时间。
        last_activity = max(
            entry.get("last_used") or 0.0,
            entry.get("known_at") or 0.0,
        )
        in_ttl = not expires_at or ts <= expires_at
        # 2) 反复使用且仍在有效期内 → 提权 / 从归档恢复
        if usage >= BOOST_USAGE_THRESHOLD and in_ttl:
            if status == STATUS_ARCHIVED:
                _set_status(store, entry, STATUS_ACTIVE,
                            boost=round(min(1.0, max(boost, 0.1)), 4))
                stats["restored"].append(rel)
            elif boost < 1.0:
                store.update_meta(rel, boost=round(min(1.0, boost + 0.1), 4))
                stats["boosted"].append(rel)
            continue
        # 3) 有效期内长期未使用 → 降级到 archive（仍可被主动搜索）
        if (status == STATUS_ACTIVE and entry["type"] != "profile"
                and archive_unused_days > 0 and last_activity > 0
                and (ts - last_activity) / 86400.0 > archive_unused_days):
            _set_status(store, entry, STATUS_ARCHIVED)
            stats["archived"].append(rel)
    return stats


def _overlap(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    """标题/标签的 Jaccard 重叠，用于识别近似重复。

    只比较标题与标签，不比较正文：两个不同主题的词条正文可能碰巧共享较多
    常用词，纳入正文会把互补记忆误判为重复而错误遗忘。
    """
    def tokens(entry: Dict[str, Any]) -> set:
        raw = " ".join([entry.get("title", "")] + list(entry.get("tags", [])))
        return set(re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_-]{3,}", raw.lower()))
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _append_consolidation(store: MemWikiStore, rel: str, line: str) -> None:
    entry = store.get_entry(rel)
    if entry is None:
        return
    text = entry["text"]
    clean_line = line.strip()
    if _norm(clean_line) in _norm(text):
        return
    if _CONSOLIDATION_MARKER in text:
        pos = text.find(_CONSOLIDATION_MARKER) + len(_CONSOLIDATION_MARKER)
        insert_at = text.find("\n", pos)
        if insert_at < 0:
            insert_at = len(text)
        insert_at += 1
        end = insert_at
        while end < len(text):
            line_end = text.find("\n", end)
            if line_end < 0:
                line_end = len(text)
            cur = text[end:line_end]
            if cur.startswith("- "):
                end = line_end + 1 if line_end < len(text) else line_end
                continue
            if not cur.strip() and end > insert_at:
                end = line_end + 1 if line_end < len(text) else line_end
                continue
            break
        body = text[:end].rstrip() + "\n- " + clean_line + "\n" + text[end:]
    else:
        body = text.rstrip() + "\n\n" + _CONSOLIDATION_MARKER + "\n\n- " + clean_line + "\n"
    with store._lock:
        atomic_write_text(str(store.root / rel), body)
        store.index_file(rel)


def consolidate_entries(
    store: MemWikiStore,
    *,
    sample_size: int = 5,
    max_patches: int = 10,
    cursor: int = 0,
    now: Optional[float] = None,
) -> Tuple[Dict[str, Any], int]:
    """轮换抽检词条，合并重复并按时间轴消解矛盾；返回 (stats, next_cursor)。"""
    # 归档条目仍可被主动检索，也应参与去重/消解矛盾；已遗忘的不参与。
    entries = [e for e in store.all_entries()
               if e["status"] in (STATUS_ACTIVE, STATUS_ARCHIVED)]
    stats: Dict[str, Any] = {
        "checked": 0, "merged": 0, "contradictions": 0, "patched": 0,
        "changed": [],
    }
    if not entries or sample_size <= 0:
        return stats, cursor
    entries.sort(key=lambda e: e["file_path"])
    start = max(0, int(cursor or 0)) % len(entries)
    selected = [entries[(start + i) % len(entries)]
                for i in range(min(int(sample_size), len(entries)))]
    stats["checked"] = len(selected)
    patches = 0
    for item in selected:
        if patches >= max_patches:
            break
        rel = item["file_path"]
        current = store.get_entry(rel)
        if current is None or current["status"] not in (STATUS_ACTIVE, STATUS_ARCHIVED):
            continue
        # 找同标题/同范围的其它有效词条：重复或矛盾。
        others = [
            e for e in entries
            if e["file_path"] != rel
            and e["status"] in (STATUS_ACTIVE, STATUS_ARCHIVED)
            and e["user"] == current["user"]
            and e["scope"] == current["scope"]
            and (_norm(e["title"]) == _norm(current["title"])
                 or _overlap(e, current) >= 0.85)
        ]
        for other in others:
            if patches >= max_patches:
                break
            fresh_other = store.get_entry(other["file_path"])
            fresh_current = store.get_entry(rel)
            if (fresh_other is None or fresh_current is None
                    or fresh_other["status"] not in (STATUS_ACTIVE, STATUS_ARCHIVED)
                    or fresh_current["status"] not in (STATUS_ACTIVE, STATUS_ARCHIVED)):
                continue
            if fresh_other["file_path"] == fresh_current["file_path"]:
                continue
            # 按双时间轴取较新者为准，旧者打遗忘标签并指向新者。
            other = fresh_other
            current = fresh_current
            newer, older = ((current, other) if
                            (current.get("effective_at") or current.get("known_at") or 0)
                            >= (other.get("effective_at") or other.get("known_at") or 0)
                            else (other, current))
            # 同标题但正文不同，或出现显式冲突标记，才算真正矛盾；
            # 仅标题相近的近似重复不算矛盾。
            same_title = _norm(newer["title"]) == _norm(older["title"])
            contradiction = bool(
                _CONFLICT_RE.search(newer.get("body", ""))
                or _CONFLICT_RE.search(older.get("body", ""))
                or (same_title and _norm(newer.get("body"))
                    != _norm(older.get("body"))))
            if contradiction:
                stats["contradictions"] += 1
            older_until = newer.get("effective_at") or newer.get("known_at") or 0
            until_iso = (_now_iso(float(older_until)) if older_until else "")
            note = (f"was {older['body'].strip()[:180]} until "
                    f"{until_iso}, per {older['file_path']}; "
                    f"superseded by {newer['file_path']}")
            _append_consolidation(store, newer["file_path"], note)
            _set_status(store, older, STATUS_FORGOTTEN,
                        supersedes=newer["file_path"])
            stats["merged"] += 1
            stats["patched"] += 1
            stats["changed"].extend([newer["file_path"], older["file_path"]])
            patches += 1
            if older["file_path"] == rel:
                break
    return stats, (start + len(selected)) % len(entries)


def spot_check(
    store: MemWikiStore,
    *,
    sample_size: int = 5,
    cursor: int = 0,
    prefer_files: Optional[List[str]] = None,
    now: Optional[float] = None,
) -> Tuple[List[str], List[Dict[str, Any]], int]:
    """轮换抽检若干词条，返回 ``(selected, findings, next_cursor)``。

    参考 ``rag/wiki_dream.spot_check``：热点文件优先，其余按 cursor 轮换；
    质量校验复用 ``memwiki.quality.validate_entry``。
    """
    from .quality import validate_entry

    entries = sorted(store.all_entries(), key=lambda e: e["file_path"])
    rels = [e["file_path"] for e in entries]
    if not rels or sample_size <= 0:
        return [], [], cursor
    size = min(int(sample_size), len(rels))
    start = max(0, int(cursor or 0)) % len(rels)
    preferred = [r for r in (prefer_files or []) if r in rels][:size]
    selected = list(preferred)
    for i in range(len(rels)):
        if len(selected) >= size:
            break
        rel = rels[(start + i) % len(rels)]
        if rel not in selected:
            selected.append(rel)
    findings: List[Dict[str, Any]] = []
    by_rel = {e["file_path"]: e for e in entries}
    for rel in selected:
        entry = by_rel.get(rel)
        if entry is None:
            continue
        res = validate_entry(entry["text"], rel, now=now)
        issues = {k: v for k, v in res["findings"].items() if v}
        if issues:
            findings.append({"file_path": rel, "issues": issues})
    return selected, findings, (start + len(selected)) % len(rels)


def dream_consolidate(
    store: MemWikiStore,
    *,
    enabled: bool = True,
    interval_hours: float = 24.0,
    sample_size: int = 5,
    max_patches: int = 10,
    archive_unused_days: float = 14.0,
    force: bool = False,
    prefer_files: Optional[List[str]] = None,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """定期整理长期记忆：遗忘 / 归档 / 提权 + 抽检去重消解矛盾。"""
    ts = now if now is not None else time.time()
    root = Path(store.root)
    root.mkdir(parents=True, exist_ok=True)
    state = _load_state(root)
    stats: Dict[str, Any] = {
        "enabled": bool(enabled), "ran": False, "checked": 0,
        "forgotten": 0, "archived": 0, "boosted": 0, "restored": 0,
        "merged": 0, "contradictions": 0, "patched": 0,
        "quality_issues": 0, "quality_fixed": 0, "changed": [],
    }
    if not enabled:
        return stats
    interval = max(0.0, float(interval_hours or 0.0)) * 3600
    if not force and interval > 0 and ts - float(state.get("last_run") or 0) < interval:
        return stats

    # 抽检 + 质量校验，自动修复可修复项（状态/标签、标题行、frontmatter 引号）。
    selected, findings, quality_cursor = spot_check(
        store, sample_size=sample_size, cursor=int(state.get("cursor") or 0),
        prefer_files=prefer_files, now=ts)
    from .quality import organize_memwiki
    organized = organize_memwiki(
        store, rels=[f["file_path"] for f in findings], now=ts)

    life = apply_lifecycle(store, now=ts, archive_unused_days=archive_unused_days)
    merged, next_cursor = consolidate_entries(
        store, sample_size=sample_size, max_patches=max_patches,
        cursor=quality_cursor, now=ts)
    stats.update({
        "ran": True,
        "forgotten": len(life["forgotten"]),
        "archived": len(life["archived"]),
        "boosted": len(life["boosted"]),
        "restored": len(life["restored"]),
        "checked": merged["checked"] or len(selected),
        "merged": merged["merged"],
        "contradictions": merged["contradictions"],
        "patched": merged["patched"],
        "quality_issues": len(findings),
        "quality_fixed": len(organized["fixed"]),
        "changed": sorted(set(
            organized["fixed"] + life["forgotten"] + life["archived"]
            + life["boosted"] + life["restored"] + merged["changed"])),
    })
    state["cursor"] = next_cursor
    state["passes"] = int(state.get("passes") or 0) + 1
    state["last_run"] = ts
    history = state.get("history") or []
    history.append({
        "at": ts, "checked": stats["checked"], "forgotten": stats["forgotten"],
        "archived": stats["archived"], "boosted": stats["boosted"],
        "merged": stats["merged"], "contradictions": stats["contradictions"],
        "quality_issues": stats["quality_issues"],
        "quality_fixed": stats["quality_fixed"],
    })
    state["history"] = history[-20:]
    _save_state(root, state)
    return stats
