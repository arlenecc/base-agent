"""记忆 Wiki 质量校验与整理（对齐 ``rag/wiki_quality.py`` 的质检层）。

检查词条 frontmatter / 双时间轴 / 状态标签一致性 / 正文 / 敏感信息，
并提供可自动修复项（状态与标签同步、标题行校正、frontmatter 引号规范化），
由 Dreaming 抽检与 ``long_memory(op="lint"|"consolidate")`` 共同调用。
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..atomic_io import atomic_write_text
from .extract import _SENSITIVE_RE
from .store import (
    ARCHIVE_TAG, FORGOT_TAG, STATUS_ACTIVE, STATUS_ARCHIVED,
    STATUS_FORGOTTEN, MemWikiStore, normalize_frontmatter, parse_entry_meta,
    parse_frontmatter, render_memory_frontmatter,
)

FINDING_KEYS = (
    "missing_title", "empty_body", "missing_timeline", "bad_status_tag",
    "heading_mismatch", "sensitive", "oversized", "duplicate_title",
    "expired_active", "dangling_meta",
)
MAX_ENTRY_BYTES = 20_000

_AUTO_FIXABLE = frozenset({"bad_status_tag", "heading_mismatch", "dangling_meta"})


def _empty_findings() -> Dict[str, list]:
    return {key: [] for key in FINDING_KEYS}


def validate_entry(text: str, rel: str = "", *,
                   now: Optional[float] = None) -> Dict[str, Any]:
    """校验单个记忆词条，返回 ``{ok, findings, info}``。"""
    ts = now if now is not None else time.time()
    info = parse_entry_meta(text, rel)
    findings = _empty_findings()
    title = info["title"]
    body = info["body"].strip()
    tags = info["tags"]
    status = info["status"]

    if not title or title == "未命名记忆":
        findings["missing_title"].append(rel)
    if len(body) < 4:
        findings["empty_body"].append(rel)
    if not info["known_at"] or (not info["expires_at"] and info["ttl_days"] is None
                                and info["type"] != "profile"):
        findings["missing_timeline"].append(rel)
    # 状态与「归档/遗忘」标签必须一致。
    has_forgot = FORGOT_TAG in tags
    has_archive = ARCHIVE_TAG in tags
    if ((status == STATUS_FORGOTTEN and not has_forgot)
            or (status == STATUS_ARCHIVED and (not has_archive or has_forgot))
            or (status == STATUS_ACTIVE and (has_forgot or has_archive))):
        findings["bad_status_tag"].append(rel)
    # 正文首行 `# 标题` 与 frontmatter title 对齐。
    body_lines = parse_frontmatter(text)[1].lstrip("\n").splitlines()
    first = body_lines[0].strip() if body_lines else ""
    if first.startswith("#") and first.lstrip("#").strip() != title:
        findings["heading_mismatch"].append(rel)
    if _SENSITIVE_RE.search(text):
        findings["sensitive"].append(rel)
    if len(text.encode("utf-8")) > MAX_ENTRY_BYTES:
        findings["oversized"].append(rel)
    if status == STATUS_ACTIVE and info["expires_at"] and info["expires_at"] <= ts:
        findings["expired_active"].append(rel)
    # 历史多次覆写造成的引号/方括号污染。
    raw_meta = info.get("raw_meta") or {}
    if any(isinstance(v, str) and (
            v.startswith('"[') or v.startswith('"\\"') or '"[' in v)
           for v in raw_meta.values()):
        findings["dangling_meta"].append(rel)
    ok = not any(findings.values())
    return {"ok": ok, "findings": findings, "info": info}


def lint_memwiki(store: MemWikiStore, *, include_forgotten: bool = True,
                 now: Optional[float] = None) -> Dict[str, Any]:
    """全量质检：返回 ``{total, ok, issues, summary}``。"""
    issues: Dict[str, Dict[str, list]] = {}
    summary = {key: 0 for key in FINDING_KEYS}
    seen_titles: Dict[str, List[str]] = {}
    checked = 0
    ok_count = 0
    for entry in store.all_entries(include_forgotten=include_forgotten):
        checked += 1
        rel = entry["file_path"]
        res = validate_entry(entry["text"], rel, now=now)
        findings = {k: v for k, v in res["findings"].items() if v}
        seen_titles.setdefault(entry["title"].strip().lower(), []).append(rel)
        for key, value in findings.items():
            summary[key] += len(value)
        if findings:
            issues[rel] = findings
        else:
            ok_count += 1
    for title, rels in seen_titles.items():
        if title and len(rels) > 1:
            for rel in rels:
                issues.setdefault(rel, {})["duplicate_title"] = [
                    r for r in rels if r != rel]
            summary["duplicate_title"] += len(rels) - 1
    return {
        "total": checked, "ok": ok_count,
        "issues": issues, "summary": summary,
    }


def organize_memwiki(store: MemWikiStore, *,
                     rels: Optional[List[str]] = None,
                     now: Optional[float] = None) -> Dict[str, Any]:
    """自动修复可修复的格式/状态标签问题，返回修复统计。"""
    stats: Dict[str, Any] = {"checked": 0, "fixed": [], "left": []}
    entries = ([store.get_entry(rel) for rel in (rels or [])]
               if rels is not None else store.all_entries(include_forgotten=True))
    for entry in entries:
        if entry is None:
            continue
        stats["checked"] += 1
        rel = entry["file_path"]
        res = validate_entry(entry["text"], rel, now=now)
        fixable = [k for k in res["findings"] if k in _AUTO_FIXABLE
                   and res["findings"][k]]
        if not fixable:
            if any(res["findings"].values()):
                stats["left"].append(rel)
            continue
        path = store.root / rel
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        meta, body = parse_frontmatter(text)
        meta = normalize_frontmatter(meta)
        status = res["info"]["status"]
        tags = [t for t in res["info"]["tags"]
                if t not in (ARCHIVE_TAG, FORGOT_TAG)]
        if status == STATUS_FORGOTTEN:
            tags.append(FORGOT_TAG)
        elif status == STATUS_ARCHIVED:
            tags.append(ARCHIVE_TAG)
        meta["status"] = status
        meta["tags"] = tags
        new_text = render_memory_frontmatter(meta) + body.lstrip("\n")
        if "heading_mismatch" in fixable and res["info"]["title"]:
            heading = f"# {res['info']['title']}"
            _meta, new_body = parse_frontmatter(new_text)
            lines = new_body.lstrip("\n").splitlines(keepends=True)
            if lines and lines[0].lstrip().startswith("#"):
                lines[0] = heading + "\n"
                new_text = render_memory_frontmatter(meta) + "".join(lines).lstrip("\n")
        with store._lock:
            atomic_write_text(str(path), new_text)
            store.index_file(rel)
        stats["fixed"].append(rel)
    return stats
