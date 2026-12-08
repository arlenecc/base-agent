"""最终选择：匿名对比交付物（k>1）；k=1 直接采纳。

对齐 Harness2 selection.py：
    - 匿名 ID 用种子洗牌（稳定可复现，与来源 harness 无关）；
    - 未交付候选先剔除并记录原因；
    - 选择器失败 → 回退 base 交付物（永不抛出）。
"""
from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from .replay import RunView

SelectorCall = Callable[[str, str], str]  # (mission, candidates_dir) -> reply

_CHOICE_RE = re.compile(r"```choice\s*\n?\s*([A-Za-z0-9_-]+)\s*\n?\s*```", re.S)
_WHY_RE = re.compile(r"<why>(.*?)</why>", re.S)


def assign_ids(labels: Sequence[str], *, task_id: str, k: int) -> Dict[str, str]:
    """匿名 id -> 标签：按序排序后种子洗牌，跨次运行稳定。"""
    seed = int(hashlib.sha1(f"{task_id}|{k}".encode()).hexdigest()[:12], 16)
    ordered = sorted(labels)
    random.Random(seed).shuffle(ordered)
    return {_anon_id(i): lbl for i, lbl in enumerate(ordered)}


def _anon_id(index: int) -> str:
    out = ""
    n = int(index) + 1
    while n:
        n, rem = divmod(n - 1, 26)
        out = chr(ord("A") + rem) + out
    return out


@dataclass
class Selection:
    task_id: str
    k: int
    chosen_label: str = ""
    chosen_id: str = ""
    why: str = ""
    dropped: List[str] = field(default_factory=list)
    n_candidates: int = 0
    ok: bool = False
    fallback: bool = False
    error: str = ""

    def to_dict(self) -> Dict:
        return self.__dict__ | {"chosen_run_id": getattr(self, "chosen_run_id", "")}


def select_final(task_id: str, k: int, candidates: Dict[str, RunView],
                 *, base_labels: Sequence[str], selector: Optional[SelectorCall],
                 work_dir: Path, task_text: str,
                 select_mission_fn: Callable[[], str]) -> Selection:
    """从候选回放里选一个交付物。k=1 或 pool 为空 → 平凡选择。"""
    sel = Selection(task_id=task_id, k=k)
    pool: Dict[str, RunView] = {}
    for lbl, rv in candidates.items():
        if not (rv.ok and rv.delivered and rv.answer.strip()):
            sel.dropped.append(lbl)
            continue
        pool[lbl] = rv
    sel.n_candidates = len(pool)

    if not pool:
        sel.error = "no candidate produced an answer"
        return sel
    if len(pool) == 1:
        # 平凡选择：单一候选（k=1），跳过选择器会话
        label = next(iter(pool))
        sel.ok = True
        sel.chosen_id = "A"
        sel.chosen_label = label
        sel.why = "trivial pool: single final at k=1; delivered without a selector session"
        return sel

    # 匿名化 + 落盘候选文件
    id_map = assign_ids(list(pool), task_id=task_id, k=k)
    cand_dir = Path(work_dir) / "selection" / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    for anon, lbl in id_map.items():
        (cand_dir / f"{anon}.md").write_text(pool[lbl].answer, encoding="utf-8")

    if selector is None:
        # 无选择器注入：保守放弃采纳（调用方见 ok=False 会保留 base 树）；
        # 下面的 chosen_label 仅为诊断信息，不参与采纳决策。
        sel.fallback = True
        sel.error = "selector not available"
        base = next((l for l in sorted(pool) if l in base_labels), None)
        if base is None:
            base = sorted(pool)[0]
        sel.chosen_label = base
        sel.chosen_id = next(a for a, l in id_map.items() if l == base)
        return sel

    ids = ", ".join(sorted(id_map))
    mission = "\n\n".join([
        select_mission_fn(),
        "# YOUR EVIDENCE",
        "It is on disk. Read it -- do not answer from this message alone.",
        f"candidates/<id>.md    one file per candidate: {ids}",
        f"Open every candidate before choosing. Choose exactly one of: {ids}.",
    ])
    try:
        reply = selector(mission, str(cand_dir))
    except Exception as exc:
        sel.fallback = True
        sel.error = f"{type(exc).__name__}: {exc}"[:300]
        return sel
    m = _CHOICE_RE.search(reply)
    if not m or m.group(1).strip() not in id_map:
        sel.fallback = True
        sel.error = f"selector returned no valid choice: {reply[:200]!r}"
        return sel
    anon = m.group(1).strip()
    w = _WHY_RE.search(reply)
    sel.why = (w.group(1).strip() if w else "")[:2000]
    sel.chosen_id = anon
    sel.chosen_label = id_map[anon]
    sel.ok = True
    return sel
