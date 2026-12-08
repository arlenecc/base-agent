"""任务级递归：对比式改进步（k=1）与并行/顺序递归（k>1）。

对应设计文档第 4.1 节与 Harness2 recursion.py：

    k=1 对比步    base 回放 → INV+DOM 提议 → 双探针回放 → 组合校验 → 采纳重跑
    并行 (agg)    k 参考回放 → 2k 候选（k INV + k DOM）→ k 路独立组合 → 选择
    顺序 (seq)    k 步链式：每步基于上一步的 harness + 累积证据

所有执行在 ``work_dir`` 下的克隆工作区进行；改进 harness R（经验库 + 阶段
提示覆盖）在任务级递归期间保持固定。
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import context, prompts, surface
from .editor import BudgetExceeded, Stage, run_stage
from .ledger import Ledger
from .replay import ReplayRunner, RunView
from .reflection import Reflection, reflect, update_library
from .selection import Selection, select_final
from .surface import Tree

EditorFactory = Callable[[str, str], str]      # (workspace, mission) -> reply
SelectorFactory = Callable[[str, str], str]    # (mission, candidates_dir) -> reply


@dataclass
class TaskResult:
    task_id: str
    mode: str                     # k1 | agg | seq
    k: int
    base_harness: Tree = field(default_factory=dict)
    adopted_harness: Tree = field(default_factory=dict)
    adopted_label: str = ""
    chosen_is_base: bool = False
    rollouts: Dict[str, RunView] = field(default_factory=dict)
    stages: List[Stage] = field(default_factory=list)
    selection: Optional[Selection] = None
    reflection: Optional[Reflection] = None
    ledger: Optional[Ledger] = None
    library_entry: Optional[str] = None
    errors: List[str] = field(default_factory=list)

    @property
    def fell_back(self) -> bool:
        return any(s.fell_back for s in self.stages)

    @property
    def kept_base(self) -> bool:
        return (not self.adopted_harness) or (
            self.adopted_harness == self.base_harness)

    def to_dict(self) -> Dict:
        return {
            "task_id": self.task_id, "mode": self.mode, "k": self.k,
            "adopted_label": self.adopted_label,
            "chosen_is_base": self.chosen_is_base,
            "kept_base": self.kept_base,
            "fell_back": self.fell_back,
            "stages": [s.to_dict() for s in self.stages],
            "selection": self.selection.to_dict() if self.selection else None,
            "reflection": self.reflection.to_dict() if self.reflection else None,
            "ledger": self.ledger.to_dict() if self.ledger else None,
            "library_entry": self.library_entry,
            "errors": self.errors,
            "adopted_harness": self.adopted_harness,
        }


def _materialize(work_dir: Path, label: str, tree: Tree) -> Path:
    d = work_dir / "harnesses" / label
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
    return surface.write_tree(d, tree)


def _propose_stage(*, label: str, dim: str, ctx_dir: Path,
                   base_tree: Tree, base_dir: Path,
                   editor: EditorFactory, task_id: str, task_text: str,
                   rollouts: Sequence[RunView], library_dir: Optional[Path],
                   pool: Sequence = (), decisions: Optional[Dict[str, str]] = None,
                   overrides: Dict[str, str] = None,
                   ledger: Ledger, budget_hook) -> Stage:
    """INV/DOM 提议阶段：证据树 + mission → 编辑会话 → 校验。"""
    ev = context.build(ctx_dir, task_id, task_text, rollouts,
                       harness_dir=base_dir, library_dir=library_dir,
                       pool=pool, decisions=decisions)
    mission_text = context.mission(ev, job=prompts.with_override(
        dim.lower(), prompts.propose(dim), overrides or {}))
    t0 = time.perf_counter()
    stage = run_stage(label=label, dim=dim, factory=editor,
                      work_dir=ev.root, fallback=base_tree,
                      mission_text=mission_text, budget_hook=budget_hook)
    stage.wall_s = time.perf_counter() - t0
    ledger.session(label, tokens=stage.tokens, wall_s=stage.wall_s,
                   ok=not stage.fell_back, error=stage.error)
    return stage


def run_contrastive_step(*, task_id: str, task_text: str, base_tree: Tree,
                         replay: ReplayRunner, editor: EditorFactory,
                         selector: Optional[SelectorFactory], work_dir: Path,
                         library_dir: Optional[Path] = None,
                         overrides: Optional[Dict[str, str]] = None,
                         token_budget: int = 0, wall_budget_s: float = 0.0,
                         k: int = 1) -> TaskResult:
    """k=1：一个完整的 Propose-Probe-Compose 对比步。"""
    ledger = Ledger(task_id=task_id, k=1, mode="k1")
    result = TaskResult(task_id=task_id, mode="k1", k=1,
                        base_harness=dict(base_tree), ledger=ledger)
    overrides = overrides or {}
    ctx_dir = work_dir / "context"

    def _budget(label: str) -> None:
        if ledger.over_budget(token_budget, wall_budget_s):
            raise BudgetExceeded(
                f"token/wall budget exceeded at stage {label} "
                f"({ledger.total_tokens} tok / {ledger.elapsed_s:.0f}s)")

    # 1) 参考执行
    _budget("base")
    base_rv = replay.roll("base", task_text, harness_tree=base_tree)
    base_rv.wall_s = base_rv.wall_s
    ledger.rollout("base", tokens=base_rv.tokens, wall_s=base_rv.wall_s,
                   ok=base_rv.ok, error=base_rv.error)
    result.rollouts["base"] = base_rv
    base_dir = _materialize(work_dir, "base", base_tree)

    # 2) 提议：INV + DOM
    stages: List[Stage] = []
    for i, dim in enumerate(("INV", "DOM"), 1):
        st = _propose_stage(
            label=f"{dim.lower()}{i}", dim=dim,
            ctx_dir=ctx_dir / dim.lower(), base_tree=base_tree,
            base_dir=base_dir, editor=editor,
            task_id=task_id, task_text=task_text, rollouts=[base_rv],
            library_dir=library_dir, overrides=overrides,
            ledger=ledger, budget_hook=_budget)
        stages.append(st)
        result.stages.append(st)
        result.rollouts[st.label] = replay.roll(
            st.label, task_text, harness_tree=st.tree)
        rv = result.rollouts[st.label]
        ledger.rollout(st.label, tokens=rv.tokens, wall_s=rv.wall_s,
                       ok=rv.ok, error=rv.error)

    # 3) 组合
    pool_ev = [(_materialize(work_dir, st.label, st.tree), st.label)
               for st in stages]
    ev = context.build(ctx_dir / "compose", task_id, task_text,
                       [base_rv] + [result.rollouts[st.label] for st in stages],
                       harness_dir=base_dir, library_dir=library_dir,
                       pool=[(lbl, d, result.rollouts[lbl]) for d, lbl in pool_ev],
                       decisions={st.label: st.notes for st in stages},
                       reference=base_rv)
    mission_text = context.mission(ev, job=prompts.with_override(
        "compose", prompts.compose(pool_has_candidates=True), overrides))
    t0 = time.perf_counter()
    comp = run_stage(label="c1", dim="COMPOSE", factory=editor,
                     work_dir=ev.root, fallback=base_tree,
                     mission_text=mission_text, budget_hook=_budget)
    comp.wall_s = time.perf_counter() - t0
    ledger.session("c1", tokens=comp.tokens, wall_s=comp.wall_s,
                   ok=not comp.fell_back, error=comp.error)
    result.stages.append(comp)

    # 4) 采纳重跑 + 平凡选择（k=1）
    final_rv = replay.roll("c1", task_text, harness_tree=comp.tree)
    ledger.rollout("c1", tokens=final_rv.tokens, wall_s=final_rv.wall_s,
                   ok=final_rv.ok, error=final_rv.error)
    result.rollouts["c1"] = final_rv
    sel = select_final(task_id, 1, {"c1": final_rv}, base_labels=["base"],
                       selector=None, work_dir=work_dir, task_text=task_text,
                       select_mission_fn=lambda: prompts.select())
    result.selection = sel
    # 组合器 KEEP_BASE（组合树 == 基础树）→ 采纳的是 base，不是 c1
    if sel.ok and not comp.kept_base:
        result.adopted_label = "c1"
        result.adopted_harness = dict(comp.tree)
    else:
        result.adopted_label = "base"
        result.adopted_harness = dict(base_tree)
        result.chosen_is_base = True
    return result


def run_parallel(*, task_id: str, task_text: str, base_tree: Tree, k: int,
                 replay: ReplayRunner, editor: EditorFactory,
                 selector: Optional[SelectorFactory], work_dir: Path,
                 library_dir: Optional[Path] = None,
                 overrides: Optional[Dict[str, str]] = None,
                 token_budget: int = 0, wall_budget_s: float = 0.0) -> TaskResult:
    """并行递归：共享参考证据 → 2k 候选 → k 路独立组合 → 匿名选择。"""
    ledger = Ledger(task_id=task_id, k=k, mode="agg")
    result = TaskResult(task_id=task_id, mode="agg", k=k,
                        base_harness=dict(base_tree), ledger=ledger)
    overrides = overrides or {}
    ctx_dir = work_dir / "context"

    def _budget(label: str) -> None:
        if ledger.over_budget(token_budget, wall_budget_s):
            raise BudgetExceeded(f"budget exceeded at stage {label}")

    base_rvs = []
    for i in range(1, k + 1):
        rv = replay.roll(f"base{i}", task_text, harness_tree=base_tree)
        ledger.rollout(rv.label, tokens=rv.tokens, wall_s=rv.wall_s, ok=rv.ok)
        result.rollouts[rv.label] = rv
        base_rvs.append(rv)
    base_dir = _materialize(work_dir, "base", base_tree)

    stages: List[Stage] = []
    for i in range(1, k + 1):
        for dim in ("INV", "DOM"):
            st = _propose_stage(
                label=f"{dim.lower()}{i}", dim=dim,
                ctx_dir=ctx_dir / f"{dim.lower()}{i}", base_tree=base_tree,
                base_dir=base_dir, editor=editor,
                task_id=task_id, task_text=task_text, rollouts=base_rvs,
                library_dir=library_dir, overrides=overrides,
                ledger=ledger, budget_hook=_budget)
            stages.append(st)
            result.stages.append(st)
            rv = replay.roll(st.label, task_text, harness_tree=st.tree)
            ledger.rollout(st.label, tokens=rv.tokens, wall_s=rv.wall_s, ok=rv.ok)
            result.rollouts[st.label] = rv

    pool_ev = [(_materialize(work_dir, st.label, st.tree), st.label)
               for st in stages]
    finals: Dict[str, RunView] = {}
    for i in range(1, k + 1):
        lbl = f"agg{i}"
        ev = context.build(ctx_dir / lbl, task_id, task_text, base_rvs,
                           harness_dir=base_dir, library_dir=library_dir,
                           pool=[(l, d, result.rollouts[l]) for d, l in pool_ev],
                           decisions={st.label: st.notes for st in stages},
                           reference=base_rvs[0])
        mission_text = context.mission(ev, job=prompts.with_override(
            "compose", prompts.compose(pool_has_candidates=True), overrides))
        t0 = time.perf_counter()
        comp = run_stage(label=lbl, dim="AGG", factory=editor,
                         work_dir=ev.root, fallback=base_tree,
                         mission_text=mission_text, budget_hook=_budget)
        comp.wall_s = time.perf_counter() - t0
        ledger.session(lbl, tokens=comp.tokens, wall_s=comp.wall_s,
                       ok=not comp.fell_back, error=comp.error)
        result.stages.append(comp)
        rv = replay.roll(lbl, task_text, harness_tree=comp.tree)
        ledger.rollout(lbl, tokens=rv.tokens, wall_s=rv.wall_s, ok=rv.ok)
        result.rollouts[lbl] = rv
        finals[lbl] = rv

    sel = select_final(task_id, k, finals, base_labels=[r.label for r in base_rvs],
                       selector=selector, work_dir=work_dir, task_text=task_text,
                       select_mission_fn=lambda: prompts.select())
    result.selection = sel
    if sel.ok and sel.chosen_label in result.rollouts:
        chosen = sel.chosen_label
        tree_of = {s.label: s.tree for s in result.stages}.get(chosen, base_tree)
        result.adopted_label = chosen
        result.adopted_harness = dict(tree_of)
        result.chosen_is_base = chosen in {r.label for r in base_rvs}
    else:
        result.adopted_label = "base"
        result.adopted_harness = dict(base_tree)
        result.chosen_is_base = True
    return result


def run_sequential(*, task_id: str, task_text: str, base_tree: Tree, k: int,
                   replay: ReplayRunner, editor: EditorFactory,
                   selector: Optional[SelectorFactory], work_dir: Path,
                   library_dir: Optional[Path] = None,
                   overrides: Optional[Dict[str, str]] = None,
                   token_budget: int = 0, wall_budget_s: float = 0.0) -> TaskResult:
    """顺序递归：k 步链式，每步携带上一步 harness + 累积证据。"""
    ledger = Ledger(task_id=task_id, k=k, mode="seq")
    result = TaskResult(task_id=task_id, mode="seq", k=k,
                        base_harness=dict(base_tree), ledger=ledger)
    overrides = overrides or {}
    ctx_dir = work_dir / "context"

    def _budget(label: str) -> None:
        if ledger.over_budget(token_budget, wall_budget_s):
            raise BudgetExceeded(f"budget exceeded at stage {label}")

    base_rvs = []
    for i in range(1, k + 1):
        rv = replay.roll(f"base{i}", task_text, harness_tree=base_tree)
        ledger.rollout(rv.label, tokens=rv.tokens, wall_s=rv.wall_s, ok=rv.ok)
        result.rollouts[rv.label] = rv
        base_rvs.append(rv)

    current = dict(base_tree)
    history: List[Tuple[str, Path]] = []
    finals: Dict[str, RunView] = {}
    for t in range(1, k + 1):
        current_dir = _materialize(work_dir, f"cur{t-1}", current)
        stages: List[Stage] = []
        for dim in ("INV", "DOM"):
            st = _propose_stage(
                label=f"{dim.lower()}{t}", dim=dim,
                ctx_dir=ctx_dir / f"{dim.lower()}{t}", base_tree=current,
                base_dir=current_dir, editor=editor,
                task_id=task_id, task_text=task_text, rollouts=base_rvs,
                library_dir=library_dir,
                pool=[(lbl, d, result.rollouts.get(lbl)) for lbl, d in history],
                decisions={s.label: s.notes for s in result.stages},
                overrides=overrides, ledger=ledger, budget_hook=_budget)
            stages.append(st)
            result.stages.append(st)
            rv = replay.roll(st.label, task_text, harness_tree=st.tree)
            ledger.rollout(st.label, tokens=rv.tokens, wall_s=rv.wall_s, ok=rv.ok)
            result.rollouts[st.label] = rv

        round_pool = list(history) + [
            (_materialize(work_dir, st.label, st.tree), st.label) for st in stages]
        lbl = f"c{t}"
        ev = context.build(ctx_dir / lbl, task_id, task_text, base_rvs,
                           harness_dir=current_dir, library_dir=library_dir,
                           pool=[(l, d, result.rollouts[l]) for d, l in round_pool],
                           decisions={s.label: s.notes for s in result.stages},
                           reference=base_rvs[0])
        mission_text = context.mission(ev, job=prompts.with_override(
            "compose", prompts.compose(pool_has_candidates=True), overrides))
        t0 = time.perf_counter()
        comp = run_stage(label=lbl, dim="COMPOSE", factory=editor,
                         work_dir=ev.root, fallback=current,
                         mission_text=mission_text, budget_hook=_budget)
        comp.wall_s = time.perf_counter() - t0
        ledger.session(lbl, tokens=comp.tokens, wall_s=comp.wall_s,
                       ok=not comp.fell_back, error=comp.error)
        result.stages.append(comp)
        rv = replay.roll(lbl, task_text, harness_tree=comp.tree)
        ledger.rollout(lbl, tokens=rv.tokens, wall_s=rv.wall_s, ok=rv.ok)
        result.rollouts[lbl] = rv
        finals[lbl] = rv
        history = round_pool + [(_materialize(work_dir, lbl, comp.tree), lbl)]
        current = dict(comp.tree)

    sel = select_final(task_id, k, finals, base_labels=[r.label for r in base_rvs],
                       selector=selector, work_dir=work_dir, task_text=task_text,
                       select_mission_fn=lambda: prompts.select())
    result.selection = sel
    if sel.ok and sel.chosen_label in finals:
        tree_of = {s.label: s.tree for s in result.stages}.get(
            sel.chosen_label, base_tree)
        result.adopted_label = sel.chosen_label
        result.adopted_harness = dict(tree_of)
    else:
        result.adopted_label = "base"
        result.adopted_harness = dict(base_tree)
        result.chosen_is_base = True
    return result


def run_task_level(mode: str, **kw) -> TaskResult:
    """按 mode 分发：k1（对比步）/ agg（并行）/ seq（顺序）。"""
    if mode in ("k1", "step"):
        return run_contrastive_step(**kw)
    if mode == "agg":
        return run_parallel(**kw)
    if mode == "seq":
        return run_sequential(**kw)
    raise ValueError(f"unknown mode {mode!r}; expected k1 / agg / seq")
