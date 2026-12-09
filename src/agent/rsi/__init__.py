"""RSI（递归自我改进）子系统。

参考 Harness2（Recursive Agent Harnessing for an Open World）实现的
双层递归：
    - 任务级递归（runner.py）：对比式 Propose-Probe-Compose 改进步，
      支持 k=1 单步 / agg 并行 / seq 顺序三种模式；
    - 驾驭级递归（reflection.py + library.py）：反思改进过程 → 提炼
      cue/lesson/evidence 经验 → 按领域入库（全量树 + EXPERIENCE.md）。

设计文档：docs/rsi_design.md
"""
from . import (  # noqa: F401
    agent_adapter, context, editor, ledger, library, prompts, reflection,
    replay, rsi_manager, rules, runner, selection, surface,
)
from .rsi_manager import ImprovementOutcome, RSIManager  # noqa: F401
from .rules import apply_rule_hints, decide_rules, get_rules  # noqa: F401
from .surface import ensure_harness_dir, harness_dir, read_tree, write_tree  # noqa: F401

__all__ = [
    "RSIManager", "ImprovementOutcome",
    "apply_rule_hints", "decide_rules", "get_rules",
    "ensure_harness_dir", "harness_dir", "read_tree", "write_tree",
]
