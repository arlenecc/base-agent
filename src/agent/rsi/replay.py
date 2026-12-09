"""回放器：把任务在指定 harness 下重跑一次，产出执行记录（RunView）。

对应设计文档第 4.1 节「参考执行与回放」。RSI 需要把同一任务在多个 harness
变体下各跑一遍做**行为对比**——因此回放必须：
    - 在克隆的工作区里进行（不污染用户真实工作区、并发安全）；
    - 记录结构性证据：最终回答 / 产出的工件清单 / 工具调用轨迹摘要 / 错误；
    - 不做对错评分（无真值反馈，只有行为对比）。

执行器通过 ``ExecutorFactory`` 注入：``executor(workspace, task_text) -> ExecResult``。
生产实现见 agent_adapter.py（真实 Agent）；测试注入假执行器。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# 克隆工作区时跳过的目录：大体积/状态目录，回放不需要也不该复制
_CLONE_IGNORE = {
    ".git", ".agent", "knowledge_base", "logs", "models", ".venv", "venv",
    "node_modules", "__pycache__", "library", "harness", ".rsi", "raw_sessions",
    ".delegate",
}

_BASELINE_FILE = ".rsi-artifact-baseline.json"


def _write_baseline(root: Path) -> None:
    """记录克隆执行前的文件 (mtime_ns,size)，供工件差异识别。"""
    baseline: Dict[str, List[int]] = {}
    for current, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in _CLONE_IGNORE]
        for name in files:
            if name == _BASELINE_FILE:
                continue
            p = Path(current) / name
            try:
                st = p.stat()
                baseline[p.relative_to(root).as_posix()] = [
                    st.st_mtime_ns, st.st_size]
            except OSError:
                continue
    try:
        (root / _BASELINE_FILE).write_text(
            json.dumps(baseline, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


ExecutorFactory = Callable[[str, str], Dict]  # (workspace, task) -> ExecResult dict


@dataclass
class RunView:
    """一次回放的执行记录。永不携带评分。"""

    label: str
    run_id: str
    run_dir: Path
    ok: bool
    delivered: bool                 # 是否产出了最终回答（非空）
    answer: str = ""
    artifacts: List[str] = field(default_factory=list)   # 相对克隆根的新增/改动文件
    trajectory: str = ""            # 工具调用轨迹摘要文本
    events: List[Dict] = field(default_factory=list)  # 结构化轨迹事件
    tokens: int = 0
    wall_s: float = 0.0
    error: str = ""

    @classmethod
    def from_exec(cls, label: str, run_id: str, run_dir: Path,
                  res: Dict) -> "RunView":
        return cls(
            label=label,
            run_id=run_id,
            run_dir=run_dir,
            ok=bool(res.get("ok", False)),
            delivered=bool(res.get("delivered", False)),
            answer=str(res.get("answer", "") or ""),
            artifacts=list(res.get("artifacts") or []),
            trajectory=str(res.get("trajectory", "") or ""),
            events=list(res.get("events") or []),
            tokens=int(res.get("tokens", 0) or 0),
            wall_s=float(res.get("wall_s", 0.0) or 0.0),
            error=str(res.get("error", "") or ""),
        )

    def to_dict(self) -> Dict:
        return {
            "label": self.label, "run_id": self.run_id, "ok": self.ok,
            "delivered": self.delivered, "answer": self.answer,
            "artifacts": self.artifacts, "trajectory": self.trajectory,
            "events": self.events,
            "tokens": self.tokens, "wall_s": self.wall_s, "error": self.error,
        }


def make_run_id(label: str, seed: str) -> str:
    h = hashlib.sha1(f"{seed}|{label}|{time.time_ns()}".encode()).hexdigest()[:10]
    return f"{label[:12]}-{h}"


def clone_workspace(base: Path, dest: Path) -> Path:
    """克隆工作区：复制普通文件，跳过体积/状态目录。失败则退回最小克隆。

    防护：dest 绝不允许在 base 内部——copytree 自包含（dest 是 src 的子孙）
    会无限递归复制自己，实测把进程卡死在 fcopyfile。
    """
    base = Path(base).resolve()
    dest = Path(dest).resolve()
    try:
        dest.relative_to(base)
        inside = True
    except ValueError:
        inside = False
    if inside:
        raise ValueError(
            f"clone dest {dest} must not be inside the base workspace {base} "
            f"(self-inclusive copytree would recurse forever)")
    dest.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copytree(base, dest, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns(*_CLONE_IGNORE))
    except (OSError, shutil.Error):
        # 大文件/权限问题：退化为只复制前 N 个普通文件的最小集
        for root, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in _CLONE_IGNORE]
            for f in files[:200]:
                src = Path(root) / f
                rel = src.relative_to(base)
                try:
                    dst = dest / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                except OSError:
                    continue
    return dest


class ReplayRunner:
    """任务级递归的执行 seam：materialise harness → 克隆工作区 → 跑一遍。"""

    def __init__(self, executor: ExecutorFactory, base_workspace: str,
                 work_dir: str, seed: str = ""):
        self.executor = executor
        self.base = Path(base_workspace)
        self.work_dir = Path(work_dir)
        self.seed = seed or self.base.name

    def roll(self, label: str, task_text: str,
             harness_tree: Optional[Dict] = None) -> RunView:
        """跑一次回放。harness_tree=None 表示用基础 harness（工作区现状）。"""
        from . import surface as _surface

        run_dir = self.work_dir / "runs" / label
        if run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)
        clone = run_dir / "ws"
        clone_workspace(self.base, clone)

        # 物化 harness：写进克隆工作区的 harness 目录（供 loader 读取）。
        # 参考轮也要物化 base harness，否则候选轮的 skills 改动无法对比。
        if harness_tree is not None:
            _surface.write_tree(clone / "harness", harness_tree)
        else:
            _surface.write_tree(
                clone / "harness",
                _surface.read_tree(self.base / _surface.HARNESS_DIR_NAME))
        # clone 是可丢弃的：先清掉从 base 复制来的旧 skills，再按本轮 harness
        # 镜像。否则 RSI 产出的技能永远不会进入回放执行面，行为对比失真。
        skills_root = clone / _surface.SKILL_DIR
        if skills_root.is_dir():
            shutil.rmtree(skills_root, ignore_errors=True)
        _surface.mirror_skills(clone / "harness", skills_root)
        # 基线清单：_collect_artifacts 只报"新增/改动"，避免把克隆里所有
        # 静态文件都当成产出（对比失真）。
        _write_baseline(clone)

        run_id = make_run_id(label, self.seed)
        t0 = time.perf_counter()
        try:
            res = self.executor(str(clone), task_text)
        except Exception as exc:  # 执行器崩溃 = 死回放，记录下来永不抛出
            res = {"ok": False, "delivered": False,
                   "error": f"{type(exc).__name__}: {exc}"}
        wall = time.perf_counter() - t0
        if not isinstance(res, dict):
            res = {"ok": False, "error": f"executor returned {type(res).__name__}"}
        rv = RunView.from_exec(label, run_id, run_dir, res)
        rv.wall_s = rv.wall_s or wall
        return rv


def contrast(reference: RunView, candidate: RunView) -> str:
    """参考执行与候选执行的行为对比文本（供组合器阅读）。

    对比聚焦结构性差异，不做对错判断：
        - 是否交付（有无最终回答）
        - 工具调用序列差异（动作面）
        - 产出工件差异
        - 错误签名差异
    """
    lines: List[str] = [
        f"## {candidate.label} vs 参考 {reference.label}",
    ]
    if reference.delivered != candidate.delivered:
        lines.append(f"- 交付差异：参考 {'已交付' if reference.delivered else '未交付'}，"
                     f"候选 {'已交付' if candidate.delivered else '未交付'}")
    else:
        lines.append(f"- 交付状态一致（{'均已交付' if reference.delivered else '均未交付'}）")
    ref_arts = set(reference.artifacts)
    cand_arts = set(candidate.artifacts)
    if ref_arts != cand_arts:
        lines.append(f"- 工件差异：候选新增 {sorted(cand_arts - ref_arts) or '无'}，"
                     f"缺失 {sorted(ref_arts - cand_arts) or '无'}")
    else:
        lines.append(f"- 工件一致：{sorted(ref_arts) or '（无文件工件）'}")
    if reference.error or candidate.error:
        lines.append(f"- 错误签名：参考={reference.error or '无'}；"
                     f"候选={candidate.error or '无'}")
    ref_calls = _call_seq(reference.trajectory, reference.events)
    cand_calls = _call_seq(candidate.trajectory, candidate.events)
    if ref_calls != cand_calls:
        lines.append(f"- 工具调用序列差异：参考 {ref_calls[:40]}；候选 {cand_calls[:40]}")
    if candidate.answer and reference.answer:
        ca, ra = candidate.answer[:400], reference.answer[:400]
        if ca == ra:
            lines.append("- 最终回答逐字一致")
        else:
            lines.append("- 最终回答不同（见 deliverables/<label>.md 全文）")
    return "\n".join(lines)


def _call_seq(trajectory: str, events: Optional[List[Dict]] = None) -> List[str]:
    """工具调用序列：结构化事件优先（含成功/错误签名），文本兜底。"""
    if events:
        return [f"{e.get('name', '?')} {'ok' if e.get('ok') else 'ERR'}"
                + (f" {str(e.get('error', ''))[:60]}" if e.get("error") else "")
                for e in events[:30]]
    out: List[str] = []
    for line in (trajectory or "").splitlines():
        line = line.strip()
        if line.startswith(("call ", "tool ", "[call]", "->")):
            out.append(line[:80])
    return out[:30]
