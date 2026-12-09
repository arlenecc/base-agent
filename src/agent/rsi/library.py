"""领域经验库（harnessing-level recursion 的持久化载体）。

对应设计文档第 4.2 节：每个条目 = 采纳的 harness **全量树** + EXPERIENCE.md
（cue/lesson/evidence/confidence），绝不摘要化；INDEX.md 供编辑器浏览。

硬门槛（对齐 Harness2 library.add）：cue/lesson/evidence 三者缺一不入库——
「仅凭选择结果」不构成可迁移经验，必须要有执行对比支撑。
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ..atomic_io import atomic_write_json
from . import surface
from .surface import Tree


def domain_slug(domain: str) -> str:
    """领域名 → 目录名（只折叠分隔符，绝不引入路径穿越）。"""
    return re.sub(r"\s*[/\\]\s*", "__", str(domain).strip()).strip() or "unknown"


_EVIDENCE_ANCHOR_RE = re.compile(
    r"(?:T\d+/tool\d+(?:\.result)?|\b(?:roll|candidate|ref):[A-Za-z0-9_-]+)",
    re.I)


def has_experience(exp: Optional[Dict], evidence_text: str = "") -> bool:
    """cue/lesson/evidence 必须齐备，且 evidence 必须引用结构化轨迹锚点。

    只检查字符串非空的旧门槛让模型写 `evidence: x` 就能把未经执行支撑的
    结论写进跨任务经验库。这里要求至少出现一个可回查锚点（工具调用或回放标签）。
    """
    if not isinstance(exp, dict):
        return False
    if not all(isinstance(exp.get(k), str) and exp[k].strip()
               for k in ("cue", "lesson", "evidence")):
        return False
    anchors = _EVIDENCE_ANCHOR_RE.findall(exp["evidence"])
    if not anchors:
        return False
    # 有真实轨迹文本时必须回查锚点存在，防止模型编造 evidence。
    if evidence_text:
        return any(str(a).lower() in evidence_text.lower() for a in anchors)
    return True


def task_slug(task_id: str) -> str:
    return re.sub(r"[^\w\-]+", "_", str(task_id)).strip("_") or "task"


# 容量上限：经验库只增不减会让编辑器上下文被无关经验淹没。
MAX_ENTRIES = 100


class Library:
    """一个 (library 根, 领域) 的经验库：任务前读、任务后追加。"""

    def __init__(self, root: Path, domain: str):
        self.root = Path(root)
        self.domain = domain_slug(domain)

    @property
    def dir(self) -> Path:
        return self.root / self.domain

    @property
    def index(self) -> Path:
        return self.dir / "INDEX.md"

    def entry_dir(self, task_id: str) -> Path:
        return self.dir / "harnesses" / task_slug(task_id)

    def exists(self) -> bool:
        return self.index.is_file()

    def context_dir(self) -> Optional[Path]:
        """交给编辑器会话的库目录；领域为空时返回 None。"""
        if self.exists() and any(self.dir.rglob("EXPERIENCE.md")):
            return self.dir
        return None

    def entries(self) -> List[str]:
        d = self.dir / "harnesses"
        if not d.is_dir():
            return []
        return sorted(p.name for p in d.iterdir() if p.is_dir())

    def tree_of(self, task_id: str) -> Tree:
        return surface.read_tree(self.entry_dir(task_id) / "harness")

    def _lesson_key(self, experience: Dict) -> str:
        cue = re.sub(r"\s+", " ", str(experience.get("cue", ""))).strip().lower()
        lesson = re.sub(r"\s+", " ", str(experience.get("lesson", ""))).strip().lower()
        return f"{cue}|{lesson}"

    def _existing_by_lesson(self, experience: Dict) -> Optional[Path]:
        key = self._lesson_key(experience)
        if not key.strip("|"):
            return None
        for name in self.entries():
            p = self.dir / "harnesses" / name / "EXPERIENCE.md"
            try:
                text = p.read_text(encoding="utf-8")
            except OSError:
                continue
            cue = re.search(r"\*\*cue\*\*:\s*(.+)", text)
            lesson = re.search(r"\*\*lesson\*\*:\s*(.+)", text)
            existing = (f"{cue.group(1).strip() if cue else ''}|"
                        f"{lesson.group(1).strip() if lesson else ''}")
            if existing.lower() == key:
                return p.parent
        return None

    def recall(self, query: str, top_k: int = 5) -> List[Path]:
        """按 cue/lesson 词面重叠召回最相关经验（全量树仍按需打开）。"""
        terms = {t for t in re.findall(r"[\w\u4e00-\u9fff]{2,}",
                                       str(query or "").lower())}
        if not terms:
            return []
        hits: List[tuple] = []
        for name in self.entries():
            p = self.dir / "harnesses" / name / "EXPERIENCE.md"
            try:
                text = p.read_text(encoding="utf-8").lower()
            except OSError:
                continue
            score = sum(1 for t in terms if t in text)
            if score:
                hits.append((score, p.parent))
        hits.sort(key=lambda x: (-x[0], x[1].name))
        return [p for _, p in hits[:max(1, int(top_k))]]

    def _evict_if_full(self) -> None:
        names = self.entries()
        if len(names) <= MAX_ENTRIES:
            return
        oldest = min(
            (self.dir / "harnesses" / n / "EXPERIENCE.md" for n in names),
            key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
            default=None)
        if oldest is not None:
            shutil.rmtree(oldest.parent, ignore_errors=True)

    def add(self, task_id: str, harness: Tree, *, label: str = "",
            why: str = "", experience: Optional[Dict] = None,
            evidence_text: str = "") -> Optional[Path]:
        """存入一个采纳的 harness + 经验。经验不完整/锚点不可回查时拒绝入库。"""
        if not has_experience(experience, evidence_text):
            return None
        # 同 cue + lesson 视为重复经验，保留最早条目，避免库被近重复污染。
        dup = self._existing_by_lesson(experience or {})
        if dup is not None:
            return dup
        self._evict_if_full()
        d = self.entry_dir(task_id)
        shutil.rmtree(d / "harness", ignore_errors=True)
        (d / "harness").mkdir(parents=True, exist_ok=True)
        surface.write_tree(d / "harness", harness)
        exp = experience or {}
        lines = [
            f"# {task_id}",
            "",
            f"- adopted: `{label}`",
            f"- components: {self._inventory(harness)}",
            "",
        ]
        if why.strip():
            lines += ["## Why this was chosen", why.strip(), ""]
        lines += ["## Transferable lesson"]
        for key in ("cue", "lesson", "evidence", "confidence"):
            if exp.get(key):
                lines.append(f"- **{key}**: {str(exp[key]).strip()}")
        lines.append("")
        (d / "EXPERIENCE.md").write_text("\n".join(lines), encoding="utf-8")
        self.rebuild_index()
        return d

    def rebuild_index(self) -> Path:
        rows = [
            f"# Library — {self.domain}",
            "",
            "每个条目是**本领域**一个早前任务的采纳 harness（全量组件树）+ "
            "EXPERIENCE.md（为何选中、适用场景、支撑证据）。先浏览本索引，再打开"
            "相关条目的 EXPERIENCE.md 与 harness/ 目录。",
            "",
        ]
        names = self.entries()
        if not names:
            rows.append("_(empty — this is the first task in this domain)_")
        for name in names:
            ed = self.dir / "harnesses" / name
            tree = surface.read_tree(ed / "harness")
            exp_path = ed / "EXPERIENCE.md"
            try:
                exp_text = exp_path.read_text(encoding="utf-8")
            except OSError:
                exp_text = ""
            cue = re.search(r"\*\*cue\*\*:\s*(.+)", exp_text)
            lesson = re.search(r"\*\*lesson\*\*:\s*(.+)", exp_text)
            rows += [
                f"## `harnesses/{name}/`",
                f"- cue:     {(cue.group(1).strip() if cue else '')[:160]}",
                f"- lesson:  {(lesson.group(1).strip() if lesson else '')[:160]}",
                f"- harness: `harnesses/{name}/harness/` — {self._inventory(tree)}",
                f"- why:     `harnesses/{name}/EXPERIENCE.md`",
                "",
            ]
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index.write_text("\n".join(rows), encoding="utf-8")
        return self.index

    def _inventory(self, tree: Tree) -> str:
        bits = []
        for rel in tree:
            if rel.endswith("SKILL.md"):
                bits.append("skills")
            elif rel.startswith("scripts/"):
                bits.append("scripts")
            elif rel == "rules.json":
                bits.append("rules")
        on = len(surface.always_on_text(tree))
        uniq = sorted({b for b in bits})
        return f"{', '.join(uniq) or 'always-on edits only'}; {on:,} always-on chars"

    def write_record(self, record: Dict) -> Path:
        """把完整改进记录（含决策/证据引用）存进条目目录，供反思回查。"""
        d = self.entry_dir(record.get("task_id", "task"))
        d.mkdir(parents=True, exist_ok=True)
        p = d / "improvement_record.json"
        atomic_write_json(str(p), record, indent=2)
        return p
