"""记忆 Wiki 存储：Markdown 词条 + SQLite FTS5 `memory` 表 + 生命周期。

词条以 YAML Frontmatter + Markdown 正文存放于 ``<workspace>/memwiki/``；
索引是同目录下 ``memory.sqlite3`` 的 FTS5 虚拟表 ``memory``，字段顺序固定为
``file_path, title, tags, links, body``，BM25 权重数组 ``[0, 10, 5, 3, 1]``。

入库用 jieba QuerySegment（搜索引擎模式）分词，查询用 MixSegment（精确模式），
命中后读取对应 Markdown 原文返回给模型。``memory_meta`` 记录双时间轴、TTL、
状态（active/archived/forgotten）、重要度与历史使用率，用于遗忘、归档与提权。
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..atomic_io import atomic_write_json, atomic_write_text, backup_corrupt
from ..rag.wiki_index import (
    alias_list, clean_markdown, extract_wikilinks, mix_segment,
    parse_frontmatter, query_segment,
)

logger = logging.getLogger(__name__)

# FTS5 bm25() 权重顺序必须与 memory 表字段顺序一致：
# file_path 不打分，title=10、tags=5、links=3、body=1。
BM25_WEIGHTS: Tuple[float, ...] = (0.0, 10.0, 5.0, 3.0, 1.0)
_FIELDS = ("file_path", "title", "tags", "links", "body")

STATUS_ACTIVE = "active"
STATUS_ARCHIVED = "archived"
STATUS_FORGOTTEN = "forgotten"
ARCHIVE_TAG = "归档"
FORGOT_TAG = "遗忘"

# 非词条元文件：不参与 FTS 索引，也不算记忆条目。
_META_FILES = {"_index.md", "SKILL.md", "_schema.md", "_memory-dream.json"}

# 按记忆类型设定的默认 TTL（天）。None 表示长期有效（如稳定画像）。
# 任务状态几小时、情节摘要几周、偏好长期但冲突时复核。
TTL_BY_TYPE: Dict[str, Optional[float]] = {
    "task": 0.25,          # 6 小时
    "task_state": 0.25,    # 6 小时
    "todo": 0.25,          # 6 小时
    "episode": 21.0,       # 3 周
    "episodic": 21.0,      # 3 周
    "procedure": 90.0,     # 可复用套路
    "fact": 90.0,
    "entity": 365.0,
    "preference": 3650.0,  # ~10 年，冲突时复核
    "profile": None,       # 稳定画像常驻
    "constraint": 3650.0,
    "correction": 3650.0,
    "legacy_entity": 365.0,
}
DEFAULT_TTL_DAYS: Optional[float] = 30.0
# 长期未使用降级到 archive 的天数
ARCHIVE_UNUSED_DAYS = 14.0
# 反复使用触发提权的次数阈值
BOOST_USAGE_THRESHOLD = 3

_META_NUM_FIELDS = (
    "known_at", "effective_at", "expires_at", "ttl_days", "importance",
    "usage_count", "last_used", "boost", "confidence",
)
_META_TEXT_FIELDS = (
    "status", "user", "scope", "type", "source", "last_boosted", "supersedes",
)


def _safe_text(value: Any) -> str:
    return "" if value is None else str(value)


def _now_iso(ts: Optional[float] = None) -> str:
    return datetime.fromtimestamp(
        ts if ts is not None else time.time(), tz=timezone.utc
    ).strftime("%Y-%m-%dT%H:%M:%SZ")


def _unquote(value: Any) -> str:
    text = _safe_text(value).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        try:
            return json.loads(text) if text[0] == '"' else text[1:-1]
        except ValueError:
            return text[1:-1]
    return text


def _parse_ts(value: Any) -> float:
    """兼容 epoch 秒与 ISO 字符串（含 frontmatter 里的引号）；失败返回 0。"""
    if value is None or value == "":
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    text = _unquote(value)
    try:
        return float(text)
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return 0.0


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(_unquote(value))
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(_unquote(value)))
    except (TypeError, ValueError):
        return default


def _slug(text: str, limit: int = 40) -> str:
    """把标题压成安全的 ASCII/中文混合文件名片段。"""
    s = re.sub(r"[^\w\u4e00-\u9fff-]+", "-", _safe_text(text).strip().lower())
    s = re.sub(r"-{2,}", "-", s).strip("-")
    return s[:limit] or "memory"


def _fts_tokens(text: str) -> str:
    """QuerySegment（搜索引擎模式）：入库字段分词。"""
    return " ".join(query_segment(text))


def _render_value(value: Any) -> str:
    if isinstance(value, (list, tuple, set)):
        items = [_safe_text(v).strip() for v in value if _safe_text(v).strip()]
        rendered = []
        for item in items:
            if any(ch in item for ch in (",", "[", "]", '"', "'")):
                rendered.append(json.dumps(item, ensure_ascii=False))
            else:
                rendered.append(item)
        return "[" + ", ".join(rendered) + "]"
    s = _safe_text(value).replace("\r", " ").replace("\n", " ").strip()
    if any(ch in s for ch in (":", "#", "[", "]")):
        return json.dumps(s, ensure_ascii=False)
    return s


def render_memory_frontmatter(meta: Dict[str, Any]) -> str:
    """渲染记忆词条的 YAML Frontmatter（兼容 wiki_index.parse_frontmatter）。"""
    order = (
        "title", "tags", "aliases", "user", "scope", "type",
        "importance", "known_at", "effective_at", "ttl_days", "expires_at",
        "status", "usage_count", "last_used", "boost", "confidence",
        "source", "supersedes", "description",
    )
    keys = [k for k in order if k in meta]
    # 保留手工添加的未知元数据字段，避免 update_meta 覆写时静默丢失。
    keys.extend(k for k in meta if k not in order)
    lines = ["---"]
    for key in keys:
        value = meta.get(key)
        if value is None or value == "" or value == []:
            continue
        lines.append(f"{key}: {_render_value(value)}")
    lines.append("---")
    return "\n".join(lines) + "\n"


def normalize_frontmatter(meta: Dict[str, Any]) -> Dict[str, Any]:
    """规范化从 frontmatter 读入的元数据，消除多次覆写造成的引号累积。"""
    out = dict(meta)
    for key in ("tags", "aliases"):
        if key in out:
            out[key] = as_list(out[key])
    for key in ("title", "user", "scope", "type", "status", "source",
                "supersedes", "description", "last_boosted"):
        if key in out:
            out[key] = _unquote(out[key])
    for key in ("known_at", "effective_at", "expires_at", "last_used"):
        if key in out:
            ts = _parse_ts(out[key])
            out[key] = _now_iso(ts) if ts else ""
    return out


def _dedup(items: Iterable[Any]) -> List[str]:
    out: List[str] = []
    seen = set()
    for raw in items:
        item = _safe_text(raw).strip()
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def as_list(value: Any) -> List[str]:
    """解析 frontmatter 内联列表或 Python list/tuple/set 为去重字符串列表。

    逐项去引号，兼容历史多次覆写造成的引号累积（如 `"\\"[配方, 检索]\\""`）。
    """
    if isinstance(value, (list, tuple, set)):
        return _dedup(_unquote(v).strip("[] ") for v in value)
    return _dedup(_unquote(v).strip("[] ") for v in alias_list(_unquote(value)))


def compose_entry(data: Dict[str, Any], *, now: Optional[float] = None) -> str:
    """把结构化记忆字段渲染成完整的记忆 Wiki Markdown。"""
    ts = now if now is not None else time.time()
    title = _safe_text(data.get("title")).strip() or "未命名记忆"
    body = _safe_text(data.get("body")).strip()
    mem_type = _safe_text(data.get("type")).strip().lower() or "fact"
    scope = _safe_text(data.get("scope")).strip().lower() or "general"
    user = _safe_text(data.get("user")).strip() or "global"
    status = _safe_text(data.get("status")).strip().lower() or STATUS_ACTIVE
    if status not in (STATUS_ACTIVE, STATUS_ARCHIVED, STATUS_FORGOTTEN):
        status = STATUS_ACTIVE

    tags = as_list(data.get("tags"))
    aliases = as_list(data.get("aliases"))
    # 遗忘/归档标签写入 frontmatter tags，便于按标签检索与人工核对。
    if status == STATUS_FORGOTTEN and FORGOT_TAG not in tags:
        tags.append(FORGOT_TAG)
    if status == STATUS_ARCHIVED and ARCHIVE_TAG not in tags:
        tags.append(ARCHIVE_TAG)
    if status == STATUS_ACTIVE:
        tags = [t for t in tags if t not in (FORGOT_TAG, ARCHIVE_TAG)]
    links = _dedup(as_list(data.get("links")) + extract_wikilinks(body))

    known_at = _parse_ts(data.get("known_at")) or ts
    effective_at = _parse_ts(data.get("effective_at")) or known_at
    ttl_days = data.get("ttl_days")
    if ttl_days in (None, ""):
        ttl_days = TTL_BY_TYPE.get(mem_type, DEFAULT_TTL_DAYS)
    else:
        ttl_days = _as_float(ttl_days, DEFAULT_TTL_DAYS or 0.0)
    expires_at = _parse_ts(data.get("expires_at"))
    if not expires_at and ttl_days is not None and ttl_days > 0:
        expires_at = effective_at + ttl_days * 86400

    meta = {
        "title": title,
        "tags": tags,
        "aliases": aliases,
        "user": user,
        "scope": scope,
        "type": mem_type,
        "importance": max(1, min(5, _as_int(data.get("importance"), 3))),
        "known_at": _now_iso(known_at),
        "effective_at": _now_iso(effective_at),
        "ttl_days": ttl_days if ttl_days is not None else "",
        "expires_at": _now_iso(expires_at) if expires_at else "",
        "status": status,
        "usage_count": max(0, _as_int(data.get("usage_count"), 0)),
        "last_used": _now_iso(data.get("last_used")) if data.get("last_used") else "",
        "boost": round(max(0.0, min(1.0, _as_float(data.get("boost"), 0.0))), 4),
        "confidence": _as_float(data.get("confidence"), 0.0) or "",
        "source": _safe_text(data.get("source")).strip(),
        "supersedes": _safe_text(data.get("supersedes")).strip(),
    }
    header = render_memory_frontmatter(meta)
    if links and not any(f"[[{link}]]" in body for link in links):
        body = (body.rstrip() + "\n\n关联：" + " ".join(f"[[{link}]]" for link in links) + "\n")
    return header + f"# {title}\n\n{body.strip()}\n"


def parse_entry_meta(text: str, rel: str = "") -> Dict[str, Any]:
    """解析词条 frontmatter + 双链，得到统一元数据字典。"""
    meta, body = parse_frontmatter(text)
    title = (_unquote(meta.get("title")).strip()
             or _unquote(meta.get("name")).strip()
             or (Path(rel).stem if rel else "未命名记忆"))
    # 去掉正文首行的 `# 标题`，让 body 保持纯内容。
    body = body.lstrip("\n")
    first_line = body.splitlines()[0].strip() if body.splitlines() else ""
    if first_line.lstrip("#").strip() == title:
        body = "\n".join(body.splitlines()[1:]).lstrip("\n")
    tags = as_list(meta.get("tags")) + as_list(meta.get("aliases"))
    tags = _dedup(tags)
    links = _dedup(extract_wikilinks(text))
    status = _unquote(meta.get("status")).strip().lower() or STATUS_ACTIVE
    if status not in (STATUS_ACTIVE, STATUS_ARCHIVED, STATUS_FORGOTTEN):
        status = STATUS_ACTIVE
    # 兼容手工打标签：tags 中出现「遗忘」/「归档」时同步状态。
    if FORGOT_TAG in tags:
        status = STATUS_FORGOTTEN
    elif ARCHIVE_TAG in tags and status == STATUS_ACTIVE:
        status = STATUS_ARCHIVED
    mem_type = _unquote(meta.get("type")).strip().lower() or "fact"
    known_at = _parse_ts(meta.get("known_at"))
    effective_at = _parse_ts(meta.get("effective_at")) or known_at
    expires_at = _parse_ts(meta.get("expires_at"))
    ttl_raw = meta.get("ttl_days")
    ttl_days = None if ttl_raw in (None, "") else _as_float(ttl_raw, 0.0)
    if not expires_at and effective_at and ttl_days and ttl_days > 0:
        expires_at = effective_at + ttl_days * 86400
    return {
        "title": title,
        "tags": tags,
        "links": links,
        "body": body,
        "status": status,
        "user": _unquote(meta.get("user")).strip() or "global",
        "scope": _unquote(meta.get("scope")).strip().lower() or "general",
        "type": mem_type,
        "importance": max(1, min(5, _as_int(meta.get("importance"), 3))),
        "known_at": known_at,
        "effective_at": effective_at,
        "ttl_days": ttl_days,
        "expires_at": expires_at,
        "usage_count": max(0, _as_int(meta.get("usage_count"), 0)),
        "last_used": _parse_ts(meta.get("last_used")),
        "boost": round(max(0.0, min(1.0, _as_float(meta.get("boost"), 0.0))), 4),
        "confidence": _as_float(meta.get("confidence"), 0.0),
        "source": _unquote(meta.get("source")),
        "supersedes": _unquote(meta.get("supersedes")),
        "raw_meta": meta,
    }


class MemWikiStore:
    """一个 memwiki 目录对应的 FTS5 索引与词条读写门面。"""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.db_path = self.root / "memory.sqlite3"
        self._lock = threading.RLock()
        # 复用单个 SQLite 连接（RLock 保护），避免每次检索都重开连接 +
        # PRAGMA journal_mode=WAL + 两条 CREATE TABLE DDL。
        self._conn: Optional[sqlite3.Connection] = None

    def _connect(self) -> sqlite3.Connection:
        with self._lock:
            if self._conn is None:
                self.root.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(self.db_path), timeout=10,
                                       check_same_thread=False)
                conn.execute("PRAGMA busy_timeout=10000")
                conn.execute("PRAGMA journal_mode=WAL")
                self._create_schema(conn)
                self._conn = conn
            return self._conn

    @staticmethod
    def _create_schema(conn: sqlite3.Connection) -> None:
        conn.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS memory USING fts5(
                file_path UNINDEXED, title, tags, links, body,
                tokenize = "unicode61 remove_diacritics 2"
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS memory_meta (
                file_path TEXT PRIMARY KEY,
                sha1 TEXT NOT NULL,
                updated REAL NOT NULL,
                raw_title TEXT,
                raw_tags TEXT,
                raw_links TEXT,
                known_at REAL,
                effective_at REAL,
                expires_at REAL,
                ttl_days REAL,
                importance REAL,
                usage_count INTEGER,
                last_used REAL,
                boost REAL,
                status TEXT,
                user TEXT,
                scope TEXT,
                type TEXT,
                source TEXT,
                confidence REAL,
                supersedes TEXT
            )
        """)
        conn.commit()

    def ensure_schema(self) -> None:
        with self._lock, self._connect() as conn:
            self._create_schema(conn)

    def close(self) -> None:
        """释放缓存的 SQLite 连接（ToolRegistry.shutdown 时调用）。"""
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except sqlite3.Error:
                    pass
                self._conn = None

    def _entry_files(self) -> List[Path]:
        if not self.root.is_dir():
            return []
        return sorted(
            p for p in self.root.glob("*.md")
            if p.is_file() and p.name not in _META_FILES)

    def _safe_rel_path(self, rel: str) -> Optional[Path]:
        path = self.root / rel
        try:
            path.resolve().relative_to(self.root.resolve())
        except ValueError:
            return None
        return path

    def _index_row(self, conn: sqlite3.Connection, rel: str, text: str) -> None:
        info = parse_entry_meta(text, rel)
        sha1 = hashlib.sha1(text.encode("utf-8")).hexdigest()
        conn.execute(
            "DELETE FROM memory WHERE file_path = ?", (rel,))
        # 遗忘的记忆不进 FTS 索引：检索时绝不会被采用，原文与「遗忘」标签保留。
        if info["status"] != STATUS_FORGOTTEN:
            conn.execute(
                "INSERT INTO memory "
                "(file_path,title,tags,links,body) VALUES (?,?,?,?,?)",
                (rel, _fts_tokens(info["title"]),
                 _fts_tokens(" ".join(info["tags"])),
                 _fts_tokens(" ".join(info["links"])),
                 _fts_tokens(clean_markdown(info["body"]))))
        conn.execute(
            "INSERT OR REPLACE INTO memory_meta "
            "(file_path,sha1,updated,raw_title,raw_tags,raw_links,"
            "known_at,effective_at,expires_at,ttl_days,importance,"
            "usage_count,last_used,boost,status,user,scope,type,source,"
            "confidence,supersedes) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (rel, sha1, time.time(), info["title"],
             " ".join(info["tags"]), " ".join(info["links"]),
             info["known_at"], info["effective_at"], info["expires_at"],
             info["ttl_days"], info["importance"], info["usage_count"],
             info["last_used"], info["boost"], info["status"],
             info["user"], info["scope"], info["type"], info["source"],
             info["confidence"], info["supersedes"]))

    def index_file(self, rel: str) -> bool:
        """按文件名重建单条索引；返回是否成功。"""
        path = self._safe_rel_path(rel)
        if path is None or not path.is_file():
            return False
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return False
        with self._lock, self._connect() as conn:
            self._index_row(conn, rel, text)
            conn.commit()
        return True

    def rebuild(self) -> int:
        """从 memwiki 目录下全部 Markdown 重建 FTS5 索引，返回条目数。"""
        self.ensure_schema()
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM memory")
            conn.execute("DELETE FROM memory_meta")
            count = 0
            for path in self._entry_files():
                try:
                    rel = path.relative_to(self.root).as_posix()
                    text = path.read_text(encoding="utf-8")
                    self._index_row(conn, rel, text)
                    count += 1
                except (OSError, sqlite3.Error) as e:
                    logger.warning("memwiki 索引跳过 %s: %s", path, e)
            conn.commit()
            return count

    def sync(self) -> int:
        """增量同步：仅更新新增或 sha1 变化的条目，返回索引条目数。"""
        self.ensure_schema()
        with self._lock, self._connect() as conn:
            existing = {
                row[0]: row[1]
                for row in conn.execute("SELECT file_path, sha1 FROM memory_meta")
            }
            seen = set()
            changed = False
            for path in self._entry_files():
                rel = path.relative_to(self.root).as_posix()
                seen.add(rel)
                try:
                    text = path.read_text(encoding="utf-8")
                except OSError:
                    continue
                sha1 = hashlib.sha1(text.encode("utf-8")).hexdigest()
                if existing.get(rel) == sha1:
                    continue
                self._index_row(conn, rel, text)
                changed = True
            for stale in set(existing) - seen:
                conn.execute("DELETE FROM memory WHERE file_path = ?", (stale,))
                conn.execute("DELETE FROM memory_meta WHERE file_path = ?", (stale,))
                changed = True
            if changed:
                conn.commit()
            return len(seen)

    def write_entry(self, data: Dict[str, Any], *, rel: Optional[str] = None,
                    now: Optional[float] = None) -> str:
        """写入/更新一个记忆词条并返回相对路径。

        不指定 ``rel`` 时用 (title, user, scope) 的稳定 hash，重复写入同一
        主题会原地更新，避免语义重复堆积成多个文件。
        """
        ts = now if now is not None else time.time()
        text = compose_entry(data, now=ts)
        if not rel:
            title = _safe_text(data.get("title")).strip() or "未命名记忆"
            user = _safe_text(data.get("user")).strip() or "global"
            scope = _safe_text(data.get("scope")).strip().lower() or "general"
            key = f"{title}|{user}|{scope}".encode("utf-8")
            rel = f"m-{hashlib.sha1(key).hexdigest()[:12]}.md"
        path = self._safe_rel_path(rel)
        if path is None:
            raise ValueError(f"unsafe memwiki path: {rel!r}")
        with self._lock:
            atomic_write_text(str(path), text)
            with self._connect() as conn:
                self._index_row(conn, rel, text)
                conn.commit()
        return rel

    def update_meta(self, rel: str, **changes: Any) -> bool:
        """修改词条 frontmatter 字段并重索引（生命周期/使用率更新入口）。"""
        path = self._safe_rel_path(rel)
        if path is None or not path.is_file():
            return False
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return False
        meta, body = parse_frontmatter(text)
        # 先规范化已有字段，消除历史引号累积；再应用本次改动。
        meta = normalize_frontmatter(meta)
        for key, value in changes.items():
            if value is None or value == "":
                meta.pop(key, None)
            elif key in ("tags", "aliases"):
                meta[key] = as_list(value)
            elif key in ("known_at", "effective_at", "expires_at", "last_used"):
                ts = _parse_ts(value)
                meta[key] = _now_iso(ts) if ts else ""
            else:
                meta[key] = value
        new_text = render_memory_frontmatter(meta) + body.lstrip("\n")
        with self._lock:
            atomic_write_text(str(path), new_text)
            with self._connect() as conn:
                self._index_row(conn, rel, new_text)
                conn.commit()
        return True

    def get_entry(self, rel: str) -> Optional[Dict[str, Any]]:
        path = self._safe_rel_path(rel)
        if path is None or not path.is_file():
            return None
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return None
        info = parse_entry_meta(text, rel)
        return {"file_path": rel, "text": text, **info}

    def delete_entry(self, rel: str) -> bool:
        path = self._safe_rel_path(rel)
        if path is None:
            return False
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM memory WHERE file_path = ?", (rel,))
            conn.execute("DELETE FROM memory_meta WHERE file_path = ?", (rel,))
            conn.commit()
            try:
                path.unlink()
                return True
            except OSError:
                return False

    def clear(self) -> int:
        """清空所有记忆词条与索引，返回删除的条目数。"""
        files = self._entry_files()
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM memory")
            conn.execute("DELETE FROM memory_meta")
            conn.commit()
            for path in files:
                try:
                    path.unlink()
                except OSError:
                    pass
        return len(files)

    def all_entries(self, *, include_forgotten: bool = False,
                    status: Optional[str] = None,
                    mem_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """返回全部词条的元数据 + Markdown 原文（供抽取对比/整理/dreaming）。"""
        out: List[Dict[str, Any]] = []
        for path in self._entry_files():
            rel = path.relative_to(self.root).as_posix()
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                continue
            info = parse_entry_meta(text, rel)
            if status and info["status"] != status:
                continue
            if not include_forgotten and info["status"] == STATUS_FORGOTTEN:
                continue
            if mem_type and info["type"] != mem_type:
                continue
            out.append({"file_path": rel, "text": text, **info})
        return out

    def profile_entries(self) -> List[Dict[str, Any]]:
        """常驻的用户画像记忆（type=profile 或 scope=profile，active）。

        每轮注入都会调用，因此只从 memory_meta 定位候选，避免全量读盘。
        """
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT file_path FROM memory_meta "
                "WHERE COALESCE(status, 'active') = ? "
                "AND (type = 'profile' OR scope = 'profile')",
                (STATUS_ACTIVE,),
            ).fetchall()
        out = []
        for (rel,) in rows:
            entry = self.get_entry(rel)
            if (entry is not None and entry["status"] == STATUS_ACTIVE
                    and (entry["type"] == "profile"
                         or entry["scope"] == "profile")):
                out.append(entry)
        return out

    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        include_archived: bool = True,
        user: Optional[str] = None,
        scope: Optional[str] = None,
        types: Optional[Iterable[str]] = None,
    ) -> List[Dict[str, Any]]:
        """MixSegment 分词 + FTS5 bm25 加权检索，命中后返回 Markdown 原文。"""
        tokens = mix_segment(query)
        if not tokens:
            return []
        match = " OR ".join('"' + t.replace('"', '""') + '"' for t in tokens[:32])
        weights = ",".join(str(w) for w in BM25_WEIGHTS)
        sql = (
            "SELECT memory.file_path,"
            "COALESCE(meta.raw_title, memory.title),"
            "COALESCE(meta.raw_tags, memory.tags),"
            "COALESCE(meta.raw_links, memory.links),"
            "COALESCE(meta.status, 'active'),"
            "COALESCE(meta.user, 'global'),"
            "COALESCE(meta.scope, 'general'),"
            "COALESCE(meta.type, 'fact'),"
            f"-bm25(memory,{weights}) AS score "
            "FROM memory LEFT JOIN memory_meta AS meta "
            "ON meta.file_path = memory.file_path "
            "WHERE memory MATCH ?"
        )
        params: List[Any] = [match]
        status_clause = (
            "COALESCE(meta.status, 'active') != 'forgotten'"
            if include_archived else
            "COALESCE(meta.status, 'active') = 'active'")
        sql += f" AND {status_clause}"
        if user:
            sql += " AND COALESCE(meta.user, 'global') IN (?, 'global')"
            params.append(user)
        if scope:
            scopes = [s.strip() for s in (scope if not isinstance(scope, str)
                                          else [scope]) if s and str(s).strip()]
            if scopes:
                sql += (" AND COALESCE(meta.scope, 'general') IN ("
                        + ",".join("?" for _ in scopes) + ")")
                params.extend(scopes)
        if types:
            type_list = [t.strip().lower() for t in types if t and str(t).strip()]
            if type_list:
                sql += (" AND COALESCE(meta.type, 'fact') IN ("
                        + ",".join("?" for _ in type_list) + ")")
                params.extend(type_list)
        sql += f" ORDER BY bm25(memory,{weights}) ASC LIMIT ?"
        params.append(max(1, min(int(top_k or 5), 50)))
        try:
            with self._lock, self._connect() as conn:
                rows = conn.execute(sql, params).fetchall()
        except sqlite3.Error as e:
            logger.warning("memwiki FTS5 检索失败: %s", e)
            return []
        results: List[Dict[str, Any]] = []
        for (file_path, title, tags, links, status, user_v, scope_v,
             type_v, score) in rows:
            entry = self.get_entry(file_path)
            if entry is None:
                continue
            results.append({
                "file_path": file_path,
                "source": str(self.root / file_path),
                "title": " ".join(_safe_text(title).split()),
                "tags": " ".join(_safe_text(tags).split()),
                "links": " ".join(_safe_text(links).split()),
                "status": status,
                "user": user_v,
                "scope": scope_v,
                "type": type_v,
                "score": float(score or 0.0),
                "importance": entry["importance"],
                "usage_count": entry["usage_count"],
                "last_used": entry["last_used"],
                "boost": entry["boost"],
                "known_at": entry["known_at"],
                "effective_at": entry["effective_at"],
                "expires_at": entry["expires_at"],
                "text": entry["text"],
                "memwiki_mode": True,
            })
        return results

    def record_usage(self, file_path: str, *, now: Optional[float] = None) -> None:
        """记录一次命中使用；反复用到时提权（boost）以优先采用。"""
        entry = self.get_entry(file_path)
        if entry is None:
            return
        ts = now if now is not None else time.time()
        changes: Dict[str, Any] = {
            "usage_count": entry["usage_count"] + 1,
            "last_used": _now_iso(ts),
        }
        if changes["usage_count"] >= BOOST_USAGE_THRESHOLD:
            changes["boost"] = round(min(1.0, entry["boost"] + 0.1), 4)
            changes["status"] = STATUS_ACTIVE
        self.update_meta(file_path, **changes)

    def stats(self) -> Dict[str, Any]:
        """条目分布统计（含状态、类型、过期数），基于 memory_meta 聚合。"""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT status, type, expires_at FROM memory_meta").fetchall()
        by_status: Dict[str, int] = {}
        by_type: Dict[str, int] = {}
        now = time.time()
        expired = 0
        total = len(rows)
        for status, mem_type, expires_at in rows:
            status = status or STATUS_ACTIVE
            mem_type = mem_type or "fact"
            by_status[status] = by_status.get(status, 0) + 1
            by_type[mem_type] = by_type.get(mem_type, 0) + 1
            if (status == STATUS_ACTIVE and expires_at
                    and float(expires_at) <= now):
                expired += 1
        return {
            "root": str(self.root),
            "db_path": str(self.db_path),
            "total": total,
            "active": by_status.get(STATUS_ACTIVE, 0),
            "archived": by_status.get(STATUS_ARCHIVED, 0),
            "forgotten": by_status.get(STATUS_FORGOTTEN, 0),
            "expired_pending": expired,
            "by_status": by_status,
            "by_type": by_type,
        }
