"""编辑器会话：让一个（可能更强的）模型读证据树、改 harness、回执决策说明。

对应 Harness2 proposer.py 的 ``_run_stage`` 语义：
    - 证据树在 work_dir 下，mission 是短指针；
    - 会话回执后读回 harness 树 → 校验 → 非法则带校验消息**重试一次**；
    - 再失败回退继承树（fell_back），错误记入 Stage。

编辑器通过 ``EditorSessionFactory`` 注入：``factory(workspace, mission) -> str``
返回会话最终文本（生产实现见 agent_adapter.py；测试注入假编辑器直接改文件）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import surface
from .surface import SurfaceError, Tree

EditorSessionFactory = Callable[[str, str], str]  # (workspace, mission) -> reply text

_NOTES_RE = re.compile(r"<notes>(.*?)</notes>", re.S)
_STAGE_ATTEMPTS = 2


@dataclass
class Stage:
    """一个改进阶段（含重试、继承树与决策备注）。"""

    label: str
    dim: str                       # INV / DOM / COMPOSE / REFLECT ...
    tree: Tree = field(default_factory=dict)
    kept_base: bool = False
    fell_back: bool = False
    error: str = ""
    attempts: int = 0
    notes: str = ""
    reply: str = ""                # 会话最终完整回执（notes 之外还含 experience 等块）
    tokens: int = 0
    wall_s: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "label": self.label, "dim": self.dim, "kept_base": self.kept_base,
            "fell_back": self.fell_back, "attempts": self.attempts,
            "notes": self.notes[:2000], "error": self.error[:400],
            "tokens": self.tokens, "wall_s": round(self.wall_s, 2),
        }


def _accept(tree: Tree, fallback: Tree) -> tuple[bool, str]:
    """校验提案树：返回 (kept_base, error)。"""
    surface.autotrigger(tree)  # 技能触发器自动补齐（提案阶段允许）
    changed = surface.diff_summary(fallback, tree)
    kept = not (changed["added"] or changed["removed"] or changed["modified"])
    try:
        surface.validate(tree, auto_trigger=False)
        # 凭据闸门：只查本次改动的文件——继承自基线的内容不阻塞提案，
        # 但编辑器不得把新凭据写进常驻提示（写回用户工作区即持久泄漏）。
        from .context import assert_tree_no_secrets
        touched = {rel: tree[rel]
                   for rel in set(changed["added"]) | set(changed["modified"])
                   if rel in tree}
        assert_tree_no_secrets(touched)
    except (SurfaceError, ValueError) as exc:
        return kept, str(exc)
    return kept, ""


def run_stage(*, label: str, dim: str, factory: EditorSessionFactory,
              work_dir: Path, fallback: Tree, mission_text: str,
              budget_hook: Optional[Callable[[str], None]] = None) -> Stage:
    """跑一个编辑阶段：物化基线树 → 会话 → 读回 → 校验/重试/回退。

    ``budget_hook(label)``：会话开始前调用，供 runner 检查成本上限（可抛
    BudgetExceeded 终止整个改进）。
    """
    surface.write_tree(work_dir / "harness", fallback)
    err = ""
    notes = ""
    reply_text = ""
    tokens = 0
    for attempt in range(1, _STAGE_ATTEMPTS + 1):
        if budget_hook is not None:
            budget_hook(label)
        prompt = mission_text
        if err:
            prompt += (f"\n\n# YOUR PREVIOUS ATTEMPT WAS REJECTED\n\n{err}\n\n"
                       f"Fix it in `harness/` and reply again.")
        try:
            reply = factory(str(work_dir), prompt)
            tokens += int(getattr(factory, "last_tokens", 0) or 0)
        except Exception as exc:
            tokens += int(getattr(factory, "last_tokens", 0) or 0)
            return Stage(label=label, dim=dim, tree=dict(fallback),
                         fell_back=True, error=f"editor session failed: "
                         f"{type(exc).__name__}: {exc}"[:400], attempts=attempt,
                         reply=reply_text, tokens=tokens)
        if not isinstance(reply, str):
            reply = str(reply)
        reply_text = reply
        m = _NOTES_RE.search(reply)
        notes = m.group(1).strip() if m else reply.strip()

        tree = surface.read_tree(work_dir / "harness")
        if not tree and fallback:
            # 基线有内容而提案删光了 → 非法；基线本身为空则空树是合法的
            err = ("`harness/` came back empty -- edit the files, "
                   "do not delete them all")
            continue
        kept, err = _accept(tree, fallback)
        if err:
            continue
        return Stage(label=label, dim=dim, tree=tree, kept_base=kept,
                     attempts=attempt, notes=notes, reply=reply_text,
                     tokens=tokens)
    return Stage(label=label, dim=dim, tree=dict(fallback), fell_back=True,
                 error=err[:400], attempts=_STAGE_ATTEMPTS, notes=notes,
                 reply=reply_text, tokens=tokens)


class BudgetExceeded(RuntimeError):
    """成本上限（token/耗时）触发：终止整个任务级递归，不烧穿预算。"""
