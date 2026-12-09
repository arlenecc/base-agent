"""RSI 各阶段提示。

内置提示是**默认实现**；P4 允许 harness 目录的 ``improve/<stage>.md`` 覆盖/
追加——改进流程自身进入可编辑面，形成元层面闭环（improvement harness 的
自改进）。覆盖内容由 ``load_improve_overrides`` 读取，runner 在拼 mission 时
把 override 文本附加在内置提示之后。

answer-free 纪律（对齐 Harness2 prompts.py）：提示中永不出现评分/真值概念，
只允许基于行为对比的证据推理。
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Optional

_STAGE_KEYS = ("inv", "dom", "compose", "select", "reflect")

_WHAT_YOU_CAN_CHANGE = """\
# WHAT YOU CAN CHANGE

The harness is a file tree under `harness/` (relative to your workspace
root). Each component has a different runtime cost:

| path | what it is | when it is in context |
|---|---|---|
| `systemprompt.md` | role and procedure | ALWAYS ON -- every token competes with output budget |
| `guardrails.md` | standing rules | ALWAYS ON -- same cost |
| `tool_guidance.md` | how to use the tools | ALWAYS ON -- same cost |
| `skills/<name>/SKILL.md` | a reusable workflow | loaded ON DEMAND via skill_tools |
| `scripts/<name>.py` | a deterministic helper | run on demand via shell |
| `rules.json` | declarative middleware rules | evaluated outside the model loop |
| `improve/<stage>.md` | this improvement process's own prompts | read at improvement time |

Prefer, in this order: a SKILL for anything with a recognisable trigger; a
SCRIPT for a deterministic operation the runs got wrong; a RULE (rules.json)
for a recurring mechanical hook; ALWAYS-ON TEXT last, and only for a short
rule that genuinely applies to every run -- if you add always-on text, cut
something else to pay for it.

Files you do not touch are inherited unchanged. Delete a file to remove that
component. If the evidence does not argue for any change, leave everything as
it is and say KEEP_BASE in your notes -- that is a real answer, not a failure.

Your edits on disk ARE the proposal. Reply with ONE `<notes>` block: for each
change, the moment in a trajectory that motivated it."""

_WHAT_YOU_DO_NOT_HAVE = """\
# WHAT YOU DO NOT HAVE

There is no rubric, grading criteria, answer key, reference solution or score
anywhere in your context. Judge only by what the task asks for and by what the
trajectories show -- and trajectories show behavior, not correctness."""


def _tidy(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def propose(dim: str) -> str:
    """提议阶段 mission（dim = INV / DOM）。"""
    if dim == "INV":
        scope = ("You are the INVARIANT editor. Diagnose agentic deficiencies "
                 "that may recur across domains: planning, tool use, context "
                 "management, verification of work, delegation.")
    else:
        scope = ("You are the DOMAIN editor. Diagnose deficiencies specific to "
                 "the knowledge, procedures and constraints of this task's "
                 "domain/environment.")
    return _tidy(f"""\
{scope}

Your job: edit the harness in `harness/` to fix ONE OR TWO concrete
deficiencies you can trace to specific moments in the reference trajectories.
You may reuse or adapt components from `library/`, but task-specific
facts must be checked against the current task's evidence.

{_WHAT_YOU_DO_NOT_HAVE}

{_WHAT_YOU_CAN_CHANGE}""")


def compose(pool_has_candidates: bool = True) -> str:
    """组合阶段 mission。"""
    pool_note = (
        "# THE POOL\n\n"
        "pool/ holds candidate harnesses, their diffs against the "
        "current harness, and their rollouts. Open every candidate before "
        "deciding. Supported edits may be merged; conflicting edits revised; "
        "unsupported ones dropped. Every kept change must cite the behavioral "
        "contrast that supports it.\n"
    ) if pool_has_candidates else ""
    return _tidy(f"""\
You are the COMPOSER. Read the reference, the candidate harnesses, their diffs
and all execution evidence, then edit `harness/` to form the successor
harness. Composition is SELECTIVE: merge supported changes, revise conflicting
edits, adopt one candidate, or keep the current harness -- each decision tied
to a concrete observation, never a presumed score gain.

{pool_note}{_WHAT_YOU_DO_NOT_HAVE}

{_WHAT_YOU_CAN_CHANGE}""")


def select() -> str:
    return _tidy(f"""\
You are the SELECTOR. Choose the deliverable that best satisfies the task
request, comparing the anonymized candidates in `candidates/`.

# THE CANDIDATES ARE ANONYMOUS ON PURPOSE

The ids are arbitrary and shuffled, and tell you nothing about how an output
was produced. There is no 'final' candidate to defer to and no credit for
picking a more elaborate one. Several may look nearly identical; that is
normal -- decide on the small differences that actually matter.

{_WHAT_YOU_DO_NOT_HAVE}

Read every candidate before choosing. Reply with exactly one ```choice block
containing a candidate id, then a <why> block: why this deliverable best
satisfies the request.""")


def reflect() -> str:
    return _tidy(f"""\
You are the REFLECTOR. Review the complete improvement record of the task that
just finished -- reference executions, candidate harnesses and probes,
composition decisions and the adopted harness -- and extract AT MOST ONE
transferable lesson.

A lesson is retained ONLY when supported by execution contrasts: cite the
specific trajectory moments that show the change addressed the observed
deficiency. Selecting an output alone does not establish transferability. If
the evidence does not support a lesson, reply with an empty <experience> block.

Reply with:

<experience>
cue: <one line: the situation this lesson applies to>
lesson: <the transferable lesson>
evidence: <trajectory moments + contrasts supporting it>
confidence: low|medium|high
</experience>

and a separate <edits> block describing what each retained edit did.""")


# ---------------------------------------------------------------------------
# P4：改进流程自身提示的可编辑面
# ---------------------------------------------------------------------------

def load_improve_overrides(harness_dir: Optional[Path]) -> Dict[str, str]:
    """读取 harness 目录下 improve/<stage>.md 的自定义阶段提示。

    返回 {stage: 追加文本}；文件缺失/读取失败时为空 dict（内置提示兜底）。
    """
    out: Dict[str, str] = {}
    if not harness_dir or not Path(harness_dir).is_dir():
        return out
    for stage in _STAGE_KEYS:
        p = Path(harness_dir) / "improve" / f"{stage}.md"
        try:
            text = p.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if text:
            out[stage] = text
    return out


def with_override(stage: str, builtin: str, overrides: Dict[str, str]) -> str:
    """内置提示 + 用户/RSI 覆盖段（P4：改进流程自改进的落点）。

    覆盖文件首行写 `# HARNESS REPLACE_STAGE` 时整段替换内置提示；
    否则保持追加语义（兼容既有用法）。
    """
    extra = (overrides or {}).get(stage, "")
    if not extra:
        return builtin
    if extra.lstrip().startswith("# HARNESS REPLACE_STAGE"):
        return extra.split("\n", 1)[-1].strip()
    return builtin + "\n\n# OVERRIDES FROM improve/" + stage + ".md\n\n" + extra
