"""旧知识图谱 API 的兼容适配层（底层统一为 memwiki Markdown 词条）。

保留 ``LongTermMemory.graph`` / 兼容别名 ``memory_graph`` 的调用语义，
但不维护第二套 LanceDB 存储：实体即词条标题，观察即正文条目，关系以
``[[双链]]`` 写入词条，因而与新的 FTS5 ``memory`` 索引完全互通。
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .store import MemWikiStore, _dedup

_LEGACY_TYPE = "legacy_entity"
_OBS_HEAD = "## Observations"
_REL_HEAD = "## Relations"


def _safe_text(value: Any) -> str:
    return "" if value is None else str(value)


def _find_by_title(store: MemWikiStore, name: str) -> Optional[Dict[str, Any]]:
    target = _safe_text(name).strip().lower()
    if not target:
        return None
    for entry in store.all_entries(include_forgotten=True):
        if entry["title"].strip().lower() == target and entry["type"] == _LEGACY_TYPE:
            return entry
    return None


def _split_body(body: str) -> tuple[List[str], List[str]]:
    text = _safe_text(body).strip()
    obs_lines: List[str] = []
    rel_lines: List[str] = []
    section = "obs"
    for line in text.splitlines():
        s = line.strip()
        if s == _OBS_HEAD:
            section = "obs"
            continue
        if s == _REL_HEAD:
            section = "rel"
            continue
        if s.startswith("#") or not s:
            continue
        item = s[2:].strip() if s.startswith("- ") else s
        if not item:
            continue
        (rel_lines if section == "rel" else obs_lines).append(item)
    return obs_lines, rel_lines


def _compose_body(observations: List[str], relations: List[str]) -> str:
    parts = [_OBS_HEAD]
    parts.extend(f"- {o}" for o in observations)
    if relations:
        parts.append("")
        parts.append(_REL_HEAD)
        parts.extend(f"- {r}" for r in relations)
    return "\n".join(parts) + "\n"


class LegacyGraphAdapter:
    """在 memwiki 词条之上提供旧 GraphMemoryStore 的最小 CRUD 接口。"""

    def __init__(self, store: MemWikiStore):
        self._store = store

    @property
    def store(self) -> MemWikiStore:
        return self._store

    def _save(self, name: str, entity_type: str,
              observations: List[str], relations: List[str],
              *, rel: Optional[str] = None) -> None:
        tags = [entity_type] if entity_type else []
        body = _compose_body(observations, relations)
        links = []
        for line in relations:
            links.extend(re.findall(r"\[\[([^\[\]|#]+)", line))
        self._store.write_entry({
            "title": name,
            "body": body,
            "tags": tags,
            "links": links,
            "type": _LEGACY_TYPE,
            "scope": "general",
            "source": "legacy-graph",
        }, rel=rel)

    def create_entity(self, name: str, entity_type: str = "",
                      observations: Optional[List[str]] = None) -> Dict[str, Any]:
        name = _safe_text(name).strip()
        existing = _find_by_title(self._store, name)
        old_obs, old_rels = _split_body(existing["body"]) if existing else ([], [])
        obs = _dedup(old_obs + [str(o).strip() for o in (observations or [])
                                if str(o).strip()])
        self._save(name, entity_type or (existing["tags"][0] if existing and existing["tags"] else ""),
                   obs, old_rels, rel=existing["file_path"] if existing else None)
        return {"name": name, "type": entity_type, "observations": obs}

    def delete_entity(self, name: str) -> bool:
        existing = _find_by_title(self._store, name)
        return bool(existing and self._store.delete_entry(existing["file_path"]))

    def add_observations(self, name: str, observations: List[str]) -> int:
        name = _safe_text(name).strip()
        existing = _find_by_title(self._store, name)
        old_obs, old_rels = _split_body(existing["body"]) if existing else ([], [])
        incoming = [str(o).strip() for o in (observations or []) if str(o).strip()]
        added = [o for o in incoming if o not in old_obs]
        if not added and existing is not None:
            return 0
        self._save(name, existing["tags"][0] if existing and existing["tags"] else "",
                   _dedup(old_obs + incoming), old_rels,
                   rel=existing["file_path"] if existing else None)
        return len(added)

    def create_relation(self, source: str, target: str, label: str) -> bool:
        source, target, label = (str(source).strip(), str(target).strip(),
                                 str(label).strip())
        if not (source and target and label):
            return False
        existing = _find_by_title(self._store, source)
        obs, rels = _split_body(existing["body"]) if existing else ([], [])
        line = f"[[{target}]]: {label}"
        if line in rels:
            return False
        self._save(source,
                   existing["tags"][0] if existing and existing["tags"] else "",
                   obs, rels + [line],
                   rel=existing["file_path"] if existing else None)
        return True

    def list_entities(self) -> List[Dict[str, Any]]:
        out = []
        for entry in self._store.all_entries(status="active"):
            if entry["type"] != _LEGACY_TYPE:
                continue
            obs, _rels = _split_body(entry["body"])
            out.append({
                "name": entry["title"],
                "type": entry["tags"][0] if entry["tags"] else "",
                "observations": obs,
            })
        return out

    def get_entity(self, name: str) -> Optional[Dict[str, Any]]:
        existing = _find_by_title(self._store, name)
        if existing is None:
            return None
        obs, rels = _split_body(existing["body"])
        return {
            "name": existing["title"],
            "type": existing["tags"][0] if existing["tags"] else "",
            "observations": obs,
            "relations": rels,
        }

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        return [
            {
                "text": h["text"],
                "entity": h["title"],
                "score": h["score"],
                "file_path": h["file_path"],
            }
            for h in self._store.search(query, top_k=top_k)
        ]

    def snapshot(self, max_items: int = 10) -> str:
        entries = [
            e for e in self._store.all_entries(status="active")
            if e["type"] == _LEGACY_TYPE
        ][:max(0, int(max_items))]
        lines = []
        for e in entries:
            obs, _ = _split_body(e["body"])
            lines.append(f"- {e['title']} [{e['type'] or '?'}] "
                         f"[{len(obs)} obs]")
        return "\n".join(lines)

    def clear(self) -> None:
        self._store.clear()
