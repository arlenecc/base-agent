"""驾驭级递归：反思改进过程 → 提炼经验 → 入库（有对比证据才入库）。

对齐 Harness2 selection.reflect_adoption + library.add 的硬门槛：
cue / lesson / evidence 缺一不可，且 evidence 必须引用具体轨迹时刻。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from . import context, prompts
from .editor import run_stage
from .library import Library, has_experience
from .replay import RunView
from .surface import Tree

_EXP_RE = re.compile(r"<experience>(.*?)</experience>", re.S)
_EDITS_RE = re.compile(r"<edits>(.*?)</edits>", re.S)


@dataclass
class Reflection:
    ok: bool = False
    experience: Dict[str, str] = field(default_factory=dict)
    edits: str = ""
    error: str = ""
    kept_base: bool = False

    def to_dict(self) -> Dict:
        return {"ok": self.ok, "experience": self.experience,
                "edits": self.edits, "error": self.error,
                "kept_base": self.kept_base}


def reflect(*, task_id: str, work_dir: Path, harness_dir: Path,
            base_harness: Tree, rollouts: List[RunView],
            adopted_label: str, decisions: Dict[str, str],
            factory: Callable[[str, str], str],
            overrides: Dict[str, str],
            pool: Optional[Sequence] = None,
            why: str = "") -> Reflection:
    """跑反思阶段：完整改进记录 → 一条可迁移教训（或空）。

    证据里展示的是**采纳后的 harness**（run_stage 的 fallback 也用它——
    绝不能用 base 覆盖证据里的采纳树），并附 base 树与候选池供对比。
    """
    import json

    from . import surface as _surface

    adopted_tree = (_surface.read_tree(Path(harness_dir))
                    if Path(harness_dir).is_dir() else dict(base_harness))
    ref_rv = next((r for r in rollouts if (r.label or "").startswith("base")),
                  rollouts[0] if rollouts else None)
    ev = context.build(
        work_dir / "reflection", task_id, f"Reflect on task {task_id}",
        rollouts, harness_dir=harness_dir,
        pool=pool or (), decisions=decisions, reference=ref_rv)
    if ev.root.is_dir():
        (ev.root / "adoption.json").write_text(
            json.dumps({
                "adopted_label": adopted_label,
                "why": (why or "")[:2000],
                "candidates": sorted({s for s in decisions}),
                "base_harness_files": sorted(base_harness),
            }, ensure_ascii=False, indent=2),
            encoding="utf-8")
        # 改进前的 base 树也落盘，供「改了什么」对照（对齐 reflect_adoption）
        if base_harness:
            _surface.write_tree(ev.root / "base_harness", dict(base_harness))
    mission = context.mission(ev, job=prompts.with_override(
        "reflect", prompts.reflect(), overrides))
    stage = run_stage(label="reflect", dim="REFLECT",
                      factory=factory, work_dir=ev.root,
                      fallback=adopted_tree, mission_text=mission)
    # <experience>/<edits> 在完整回执里（stage.notes 只含 <notes> 块）
    reply_full = stage.reply or stage.notes
    m = _EXP_RE.search(reply_full)
    out: Dict[str, str] = {}
    if m:
        for line in m.group(1).strip().splitlines():
            if ":" in line:
                key, _, val = line.partition(":")
                key = key.strip().lower()
                if key in ("cue", "lesson", "evidence", "confidence"):
                    out[key] = val.strip()
    edits = ""
    e = _EDITS_RE.search(reply_full)
    if e:
        edits = e.group(1).strip()
    ref = Reflection(ok=has_experience(out), experience=out, edits=edits,
                     error=stage.error, kept_base=stage.kept_base)
    return ref


def update_library(lib: Library, *, task_id: str, adopted_tree: Tree,
                   adopted_label: str, why: str, reflection: Reflection,
                   rollouts: Optional[Sequence[RunView]] = None) -> Optional[Path]:
    """反思结果入库。经验不完整/证据锚点不可回查 → 不入库。"""
    if not reflection.ok:
        return None
    exp = dict(reflection.experience)
    if reflection.edits:
        exp["edits"] = reflection.edits
    parts: List[str] = []
    for rv in rollouts or ():
        parts.append(f"roll:{rv.label}")
        parts.append(rv.trajectory or "")
        parts.extend(str(e) for e in (rv.events or []))
    return lib.add(task_id, adopted_tree, label=adopted_label, why=why,
                   experience=exp, evidence_text="\n".join(parts))
