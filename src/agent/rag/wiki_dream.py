"""Wiki 抽检与 dreaming consolidation。

参考 cookbook 的「analyzer 复验 + organizer consolidation」思路，但做成
主应用内可限流、可审计、无额外模型的确定性实现：

1. 轮换抽检 source markdown 与 wiki 词条；
2. 抽取数字/日期/CONFLICT/was-until 等高价值事实；
3. 若源文档有、wiki 词条没有，回补到 `## Dream Consolidation` 段落；
4. 记录状态到 `.wiki-dream.json`，避免每次问答都跑。
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..atomic_io import atomic_write_json, atomic_write_text, backup_corrupt

logger = logging.getLogger(__name__)

STATE_FILE = ".wiki-dream.json"
STATE_VERSION = 1

_DATE = re.compile(r"\b(?:19|20)\d{2}[-/年]\d{1,2}[-/月]\d{1,2}\b")
_NUMBER = re.compile(r"(?<![\w.])(?:\$|USD\s*)?\d[\d,]*(?:\.\d+)?\s*%?"
                     r"(?:[MBK]|million|billion)?(?![\w.])", re.I)
_CONFLICT = re.compile(r"(?i)\bCONFLICT\b|\bwas\s+.+?\buntil\b|Open question")


def _safe_text(value: Any) -> str:
    return "" if value is None else str(value)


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
    history = state.get("history") or []
    state["history"] = history[-20:]
    atomic_write_json(str(root / STATE_FILE), state, indent=2)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", _safe_text(text).strip().lower())


def high_signal_lines(text: str, limit: int = 12) -> List[str]:
    """抽取值得回补的事实行（数字/日期/冲突），保持原文顺序。"""
    out: List[str] = []
    seen = set()
    for raw in _safe_text(text).splitlines():
        line = re.sub(r"^[\s#>\-*]+", "", raw).strip()
        if not line or line.startswith("---") or line.startswith("```"):
            continue
        if not (_NUMBER.search(line) or _DATE.search(line)
                or _CONFLICT.search(line)):
            continue
        key = _normalize(line)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(line[:400])
        if len(out) >= limit:
            break
    return out


def _source_text(source_dir: Path, rel: str) -> str:
    path = source_dir / rel
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def _wiki_text(wiki_root: Path, wiki_rel: str) -> str:
    try:
        return (wiki_root / wiki_rel).read_text(encoding="utf-8")
    except OSError:
        return ""


def spot_check(
    wiki_root: Path,
    source_dir: Path,
    manifest: Dict[str, Any],
    *,
    sample_size: int = 5,
    cursor: int = 0,
    prefer_rels: Optional[Iterable[str]] = None,
) -> Tuple[List[str], List[Dict[str, str]], int]:
    """轮换抽检若干词条；返回 (checked, findings, next_cursor)。"""
    records = manifest.get("files") or {}
    rels = sorted(
        rel for rel, rec in records.items()
        if isinstance(rec, dict) and rec.get("wiki")
        # dreaming 只碰 final 词条；draft 稍后会被全文 refine 整体覆盖，
        # 在 draft 上补写会造成事实丢失。
        and str(rec.get("stage") or "final") == "final"
        and (wiki_root / str(rec["wiki"])).is_file()
    )
    if not rels:
        return [], [], cursor
    size = max(0, min(int(sample_size or 0), 50))
    if size == 0:
        return [], [], cursor
    start = max(0, int(cursor or 0)) % len(rels)
    # 热点优先：用户最近命中的文档先抽检，剩余名额再按 cursor 轮换。
    preferred = []
    for rel in (prefer_rels or []):
        if rel in rels and rel not in preferred:
            preferred.append(rel)
            if len(preferred) >= size:
                break
    selected = list(preferred)
    for i in range(len(rels)):
        if len(selected) >= size:
            break
        rel = rels[(start + i) % len(rels)]
        if rel not in selected:
            selected.append(rel)
    findings: List[Dict[str, str]] = []
    for rel in selected:
        rec = records[rel]
        wiki_rel = str(rec.get("wiki"))
        source_md = _safe_text(rec.get("source_md") or rel)
        source = _source_text(source_dir, source_md)
        wiki = _wiki_text(wiki_root, wiki_rel)
        if not source or not wiki:
            continue
        wiki_norm = _normalize(wiki)
        for line in high_signal_lines(source):
            tokens = [m.group(0).strip() for m in _NUMBER.finditer(line)]
            tokens += [m.group(0) for m in _DATE.finditer(line)]
            if _CONFLICT.search(line):
                tokens.append("conflict")
            tokens = [_normalize(t) for t in tokens if _normalize(t)]
            # 全部关键 token 已在 wiki 中出现 → 视为已覆盖。
            if tokens and all(t in wiki_norm for t in tokens):
                continue
            findings.append({
                "source_md": source_md,
                "wiki": wiki_rel,
                "fact": line,
            })
    return selected, findings, (start + len(selected)) % len(rels)


def dream_consolidate(
    wiki_root: Path,
    source_dir: Path,
    manifest: Dict[str, Any],
    *,
    enabled: bool = True,
    interval_hours: float = 24.0,
    sample_size: int = 5,
    max_patches: int = 10,
    force: bool = False,
    prefer_rels: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """抽检并回补漏掉的高价值事实；返回统计，限流由状态文件控制。"""
    root = Path(wiki_root)
    root.mkdir(parents=True, exist_ok=True)
    state = _load_state(root)
    stats: Dict[str, Any] = {
        "enabled": bool(enabled), "ran": False, "checked": 0,
        "findings": 0, "patched": 0, "changed": [],
    }
    if not enabled:
        return stats
    now = time.time()
    interval = max(0.0, float(interval_hours or 0.0)) * 3600
    if not force and interval > 0 and now - float(state.get("last_run") or 0) < interval:
        return stats

    selected, findings, next_cursor = spot_check(
        root, Path(source_dir), manifest,
        sample_size=sample_size, cursor=int(state.get("cursor") or 0),
        prefer_rels=prefer_rels)
    stats.update({
        "ran": True, "checked": len(selected), "findings": len(findings),
    })

    changed: List[str] = []
    by_wiki: Dict[str, List[str]] = {}
    for finding in findings[:max(0, int(max_patches or 0))]:
        by_wiki.setdefault(finding["wiki"], []).append(finding["fact"])
    for wiki_rel, facts in by_wiki.items():
        text = _wiki_text(root, wiki_rel)
        if not text:
            continue
        normalized = _normalize(text)
        additions = []
        for fact in facts:
            if _normalize(fact) in normalized:
                continue
            additions.append(f"- {fact}")
        if not additions:
            continue
        # 合并到已有的 Dream Consolidation 段，避免多轮 dreaming 重复建段。
        marker = "## Dream Consolidation"
        if marker in text:
            # 只在已有 Dream 段的连续 bullet 尾部插入新事实，段后其它正文
            # /标题/事实行必须原样保留（禁止静默删事实）。
            pos = text.find(marker) + len(marker)
            insert_at = text.find("\n", pos)
            if insert_at < 0:
                insert_at = len(text)
            insert_at += 1
            end = insert_at
            existing: List[str] = []
            while end < len(text):
                line_end = text.find("\n", end)
                if line_end < 0:
                    line_end = len(text)
                line = text[end:line_end]
                if line.startswith("- "):
                    existing.append(line[2:])
                    end = line_end + 1 if line_end < len(text) else line_end
                    continue
                if not line.strip() and end > insert_at:
                    end = line_end + 1 if line_end < len(text) else line_end
                    continue
                break
            existing_norm = {_normalize(x) for x in existing}
            merged = [f"- {fact}" for fact in facts
                      if _normalize(fact) not in existing_norm][:10]
            if not merged:
                continue
            body = (text[:end].rstrip() + "\n"
                    + "\n".join(merged) + "\n" + text[end:])
            new_facts = len(merged)
        else:
            body = text.rstrip() + "\n\n" + marker + "\n\n"
            body += "\n".join(additions[:10]) + "\n"
            new_facts = len(additions[:10])
        try:
            atomic_write_text(str(root / wiki_rel), body)
        except OSError:
            continue
        changed.append(wiki_rel)
        stats["patched"] += new_facts
        rec = next((r for r in manifest.get("files", {}).values()
                    if isinstance(r, dict) and r.get("wiki") == wiki_rel), None)
        if rec is not None:
            rec["wiki_sha1"] = hashlib.sha1(
                body.encode("utf-8")).hexdigest()

    # 独立调用 dream_consolidate 时也要把 wiki_sha1 写回 manifest，
    # 避免下次 ensure_built 误判词条被外部改动而全量重建。
    if changed:
        try:
            atomic_write_json(
                str(root / ".wiki-build.json"), manifest, indent=2)
        except OSError:
            logger.warning("dreaming 写回 manifest 失败（不影响本次词条）")

    state["cursor"] = next_cursor
    state["passes"] = int(state.get("passes") or 0) + 1
    state["last_run"] = now
    history = state.get("history") or []
    history.append({
        "at": now, "checked": len(selected), "findings": len(findings),
        "patched": stats["patched"], "changed": changed,
    })
    state["history"] = history[-20:]
    _save_state(root, state)
    stats["changed"] = sorted(changed)
    return stats
