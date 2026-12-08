"""RSI 门面：触发判定 + 任务级/驾驭级递归调度 + 采纳落地。

对应设计文档第 4 节的三档触发（off/auto/on）与 shadow 模式：
    - off  完全不触发（默认，零开销）；
    - auto 仅在「重复失败 / 用户纠正 / 超时」信号出现时触发，且受每日
           限额约束；
    - on   用户显式指令触发（如「优化一下这个任务的处理方式」）。

采纳落地：把 adopted harness 写回**真实工作区**的 harness 目录，diff 交给
调用方确认（shadow 模式），并在 harness 目录内做 git 提交（可回退）。
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import library as libmod
from . import reflection as refl_mod
from . import runner, surface
from .editor import BudgetExceeded, EditorSessionFactory
from .ledger import DailyBudget, Ledger
from .replay import ExecutorFactory, ReplayRunner
from .selection import SelectorCall
from .surface import Tree

logger = logging.getLogger(__name__)

# 改进信号（auto 模式触发依据）：来自内核 failure_snapshot 的失败摘要文本
_TRIGGER_MARKERS = ("失败", "超时", "timeout", "failed", "error", "错误",
                    "纠正", "重试", "retry", "被拦截", "blocked")

# 单次任务级递归的成本上限（auto 模式更紧）
DEFAULT_TOKEN_BUDGET = 200_000
DEFAULT_WALL_BUDGET_S = 3600.0


@dataclass
class ImprovementOutcome:
    ok: bool = False
    task_id: str = ""
    mode: str = "k1"
    k: int = 1
    adopted: bool = False            # 是否有可采纳的新 harness
    kept_base: bool = True
    fell_back: bool = False
    diff: Dict[str, List[str]] = field(default_factory=dict)
    harness: Tree = field(default_factory=dict)
    library_entry: Optional[str] = None
    ledger: Optional[Ledger] = None
    errors: List[str] = field(default_factory=list)

    def summary(self) -> str:
        if not self.ok:
            return f"RSI 改进未完成：{'; '.join(self.errors[:3]) or 'unknown'}"
        if self.kept_base:
            return "RSI 改进完成：证据不足以支持改动，保留基础 harness（KEEP_BASE）"
        return (f"RSI 改进完成：采纳 harness（{self.mode} k={self.k}），"
                f"改动 {len(self.diff.get('added', []))} 增 / "
                f"{len(self.diff.get('modified', []))} 改 / "
                f"{len(self.diff.get('removed', []))} 删"
                + (f"，经验库条目 {self.library_entry}" if self.library_entry else ""))


class RSIManager:
    """调度任务级 + 驾驭级递归。所有执行器/编辑器通过工厂注入（可测试）。"""

    def __init__(self, workspace: str, *,
                 executor: Optional[ExecutorFactory] = None,
                 editor: Optional[EditorSessionFactory] = None,
                 selector: Optional[SelectorCall] = None,
                 mode: str = "off", k: int = 1, auto_max_per_day: int = 3,
                 library_root: Optional[str] = None,
                 domain_of: Optional[Callable[[str], str]] = None,
                 token_budget: int = DEFAULT_TOKEN_BUDGET,
                 wall_budget_s: float = DEFAULT_WALL_BUDGET_S,
                 trace_enabled: bool = True):
        self.workspace = Path(workspace)
        self.executor = executor
        self.editor = editor
        self.selector = selector
        self.mode = mode
        self.k = max(1, int(k or 1))
        self.auto_max_per_day = int(auto_max_per_day)
        self.library_root = Path(library_root) if library_root else (
            self.workspace / "library")
        self.domain_of = domain_of or (lambda _task: "general")
        self.token_budget = int(token_budget)
        self.wall_budget_s = float(wall_budget_s)
        self.trace_enabled = bool(trace_enabled)
        surface.ensure_harness_dir(str(self.workspace))
        self._daily = DailyBudget(
            str(self.workspace / "harness" / ".rsi_state.json"))
        # 单飞锁 + 每任务每日一次（auto 限频：每任务最多 1 轮、每日上限）
        self._improve_lock = threading.Lock()
        self._task_days: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # 触发判定
    # ------------------------------------------------------------------
    def available(self) -> bool:
        return self.executor is not None and self.editor is not None

    def _task_key(self, task_text: str) -> str:
        return re_normalize(task_text or "")

    def _mark_done(self, task_text: str) -> None:
        import datetime
        key = self._task_key(task_text)
        if key:
            self._task_days[key] = datetime.date.today().isoformat()

    def _done_today(self, task_text: str) -> bool:
        import datetime
        key = self._task_key(task_text)
        return (bool(key)
                and self._task_days.get(key) == datetime.date.today().isoformat())

    def should_trigger(self, *, user_requested: bool = False,
                       failure_snapshot: str = "",
                       task_text: str = "") -> bool:
        """三档触发：显式指令 > auto（失败信号 + 每任务一轮 + 每日限额）> off。"""
        if not self.available():
            return False
        if user_requested:
            return self.mode in ("auto", "on")
        if self.mode != "auto":
            return False
        if not failure_snapshot or not any(
                m in (failure_snapshot or "").lower()
                for m in _TRIGGER_MARKERS):
            return False
        if task_text and self._done_today(task_text):
            return False
        return self._daily.allow(self.auto_max_per_day)

    # ------------------------------------------------------------------
    # 主流程：任务级递归 → 反思入库 → 采纳落地
    # ------------------------------------------------------------------
    def improve(self, task_text: str, *, task_id: str = "",
                mode: Optional[str] = None, k: Optional[int] = None,
                adopt: bool = True) -> ImprovementOutcome:
        """对单个任务跑一次完整改进。``adopt=False`` 时只产出结果不写回。"""
        out = ImprovementOutcome(task_id=task_id or _task_id(task_text))
        if not self.available():
            out.errors.append("executor/editor factory not configured")
            return out
        k = max(1, int(k if k is not None else self.k))
        mode = (mode or ("agg" if k > 1 else "k1"))
        out.mode, out.k = mode, k
        if mode in ("agg", "seq") and self.selector is None:
            # k>1 的采纳依赖匿名选择器；没有选择器就别烧 4k 回放
            out.errors.append(
                "k>1 requires a selector factory (not configured); "
                "refusing to run 4k rollouts with no way to adopt")
            return out
        # 单飞：同一进程同时只跑一轮改进（auto 后台与显式调用共用）
        if not self._improve_lock.acquire(blocking=False):
            out.errors.append("another RSI improvement is already running")
            return out

        work_dir: Optional[Path] = None
        try:
            base_tree = surface.read_tree(surface.harness_dir(str(self.workspace)))
            domain = self.domain_of(task_text)
            lib = libmod.Library(self.library_root, domain)
            work_dir = Path(tempfile.mkdtemp(prefix=f"rsi-{out.task_id[:12]}-"))
            from .prompts import load_improve_overrides
            overrides = load_improve_overrides(surface.harness_dir(str(self.workspace)))

            try:
                replay = ReplayRunner(self.executor, str(self.workspace),
                                      str(work_dir), seed=out.task_id)
                kw = dict(task_id=out.task_id, task_text=task_text,
                          base_tree=base_tree, replay=replay, editor=self.editor,
                          selector=self.selector, work_dir=work_dir,
                          library_dir=lib.context_dir(), overrides=overrides,
                          token_budget=self.token_budget,
                          wall_budget_s=self.wall_budget_s)
                if mode in ("agg", "seq"):
                    kw["k"] = k
                result = runner.run_task_level(mode, **kw)
            except BudgetExceeded as exc:
                out.errors.append(f"budget exceeded: {exc}")
                return out
            except Exception as exc:
                out.errors.append(f"{type(exc).__name__}: {exc}")
                logger.exception("RSI improve failed")
                return out

            out.ok = True
            out.ledger = result.ledger
            out.fell_back = result.fell_back
            out.kept_base = result.kept_base
            out.adopted = not result.kept_base and bool(result.adopted_harness)
            out.diff = surface.diff_summary(base_tree, result.adopted_harness)
            out.harness = dict(result.adopted_harness)

            # 驾驭级递归：反思 + 入库（仅当有实际改动；经验是否入库由
            # has_experience 硬门槛决定——证据不足时反思返回空经验、不入库）。
            try:
                if not result.kept_base:
                    # 采纳树先物化（agg/seq 的 final 树此前不会落盘），
                    # 反思证据里展示的必须是采纳后的 harness 而非 base。
                    adopted_dir = (Path(work_dir) / "harnesses"
                                   / (result.adopted_label or "c"))
                    surface.write_tree(adopted_dir, result.adopted_harness)
                    pool = []
                    for s in result.stages:
                        d = Path(work_dir) / "harnesses" / s.label
                        if (s.label != result.adopted_label and d.is_dir()
                                and s.label in result.rollouts):
                            pool.append((s.label, d, result.rollouts[s.label]))
                    ref = refl_mod.reflect(
                        task_id=out.task_id, work_dir=work_dir,
                        harness_dir=adopted_dir,
                        base_harness=base_tree,
                        rollouts=list(result.rollouts.values()),
                        adopted_label=result.adopted_label,
                        decisions={s.label: s.notes for s in result.stages},
                        factory=self.editor,
                        overrides=overrides, pool=pool,
                        why=(result.selection.why if result.selection else ""))
                    result.reflection = ref
                    if ref.ok:
                        entry = refl_mod.update_library(
                            lib, task_id=out.task_id,
                            adopted_tree=result.adopted_harness,
                            adopted_label=result.adopted_label,
                            why=(result.selection.why if result.selection else ""),
                            reflection=ref)
                        if entry is not None:
                            out.library_entry = str(entry)
            except Exception as exc:
                logger.warning("RSI reflection failed: %s", exc)
                out.errors.append(f"reflection failed: {type(exc).__name__}")

            if adopt and out.adopted:
                try:
                    self.apply(out)
                except Exception as exc:
                    out.errors.append(f"apply failed: {type(exc).__name__}: {exc}")
            self._write_effect_record(out)
            self._trace_outcome(out)
            return out
        finally:
            # 计额（失败也计，防止反复烧钱）+ 临时目录清理 + 解锁
            self._mark_done(task_text)
            self._daily.record()
            if work_dir is not None:
                shutil.rmtree(work_dir, ignore_errors=True)
            self._improve_lock.release()

    def _trace_outcome(self, out: ImprovementOutcome) -> None:
        """把一次改进的结果写成结构化 trace 事件（效果台账，失败不能影响主流程）。"""
        try:
            from ..trace import get_tracer
            tracer = get_tracer(str(self.workspace), self.trace_enabled)
            ledger = out.ledger.to_dict() if out.ledger else {}
            tracer.emit("rsi_outcome",
                        task=out.task_id, mode=out.mode, k=out.k,
                        ok=out.ok, adopted=out.adopted,
                        kept_base=out.kept_base, fell_back=out.fell_back,
                        n_added=len(out.diff.get("added", [])),
                        n_modified=len(out.diff.get("modified", [])),
                        n_removed=len(out.diff.get("removed", [])),
                        library_entry=bool(out.library_entry),
                        tokens=ledger.get("total_tokens", 0),
                        wall_s=ledger.get("elapsed_s", 0),
                        errors=out.errors[:3])
        except Exception:
            pass

    def _write_effect_record(self, out: ImprovementOutcome) -> None:
        """把一次改进的成本与结果落盘，供下一轮 selector / 事后复盘使用。"""
        try:
            ledger = out.ledger.to_dict() if out.ledger else {}
            record = {
                "task_id": out.task_id,
                "ts": time.time(),
                "mode": out.mode,
                "k": out.k,
                "ok": out.ok,
                "adopted": out.adopted,
                "kept_base": out.kept_base,
                "fell_back": out.fell_back,
                "diff": out.diff,
                "harness_files": sorted(out.harness),
                "library_entry": out.library_entry,
                "tokens": ledger.get("total_tokens", 0),
                "wall_s": ledger.get("elapsed_s", 0),
                "errors": out.errors[:5],
            }
            lib = libmod.Library(self.library_root,
                                 self.domain_of(out.task_id))
            lib.write_record(record)
        except Exception as exc:
            logger.debug("RSI effect record failed: %s", exc)

    # ------------------------------------------------------------------
    # 采纳落地：写回真实 harness 目录 + git 提交（可回退）
    # ------------------------------------------------------------------
    def apply(self, outcome: ImprovementOutcome) -> Path:
        """把采纳的 harness 树写回工作区 harness 目录，并提交 git。"""
        root = surface.harness_dir(str(self.workspace))
        # 备份旧树（比 git 更直接的回退，git 不可用时也有兜底）。
        # 用纳秒而非秒：同一秒内连续两次采纳（auto 后台 + 显式指令）会让
        # int(time.time()) 撞名，copytree(dirs_exist_ok=True) 把两份备份合并
        # 成一份，第一次的回退点就此丢失。
        backup = root.parent / (root.name + f".bak-{time.time_ns()}")
        if root.is_dir():
            shutil.copytree(root, backup, dirs_exist_ok=True)
        surface.write_tree(root, outcome.harness)
        # 编辑面 → 执行面：运行时技能检索器扫的是 <workspace>/skills/，
        # 不是 harness/skills/（见 base.py get_skill_retriever /
        # skill_hint.py）。不镜像的话 RSI 改出的技能永远不会生效。
        _mirror_skills(root, self.workspace / "skills")
        # 显失效 harness 追加缓存：write_tree 后当前进程下一次读取立即生效。
        try:
            from ..harness_loader import invalidate as _invalidate_harness
            _invalidate_harness(str(self.workspace))
        except Exception:
            pass
        _git_commit(root, f"rsi: adopt harness for {outcome.task_id[:40]}")
        return root


def _mirror_skills(harness_root: Path, runtime_root: Path) -> None:
    """兼容旧调用点；实际实现收敛在 surface，回放与采纳共用同一函数。"""
    surface.mirror_skills(harness_root, runtime_root)


def _git_commit(root: Path, message: str) -> None:
    """harness 目录内 git 提交；git 不可用/未初始化时静默跳过（有 .bak 兜底）。"""
    try:
        if not (root / ".git").is_dir():
            subprocess.run(["git", "init", "-q"], cwd=root, check=False,
                           capture_output=True, timeout=20)
        subprocess.run(["git", "add", "-A"], cwd=root, check=False,
                       capture_output=True, timeout=20)
        subprocess.run(["git", "-c", "user.name=base-agent",
                        "-c", "user.email=agent@local",
                        "commit", "-q", "-m", message],
                       cwd=root, check=False, capture_output=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        pass


def _task_id(task_text: str) -> str:
    import hashlib
    return hashlib.sha1(re_normalize(task_text).encode()).hexdigest()[:12]


def re_normalize(text: str) -> str:
    return " ".join((text or "").split())[:200]
