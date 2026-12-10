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

import difflib
import json
import logging
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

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
    evaluation: Dict = field(default_factory=dict)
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
                 trace_enabled: bool = True,
                 cancel_checker: Optional[Callable[[], bool]] = None,
                 holdout_tasks: Optional[Sequence[str]] = None):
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
        # 0 表示“沿用内置默认”，而不是关闭预算。
        self.token_budget = int(token_budget) or DEFAULT_TOKEN_BUDGET
        self.wall_budget_s = float(wall_budget_s) or DEFAULT_WALL_BUDGET_S
        self.trace_enabled = bool(trace_enabled)
        self.cancel_checker = cancel_checker
        self.holdout_tasks = list(holdout_tasks or [])
        surface.ensure_harness_dir(str(self.workspace))
        self._daily = DailyBudget(
            str(self.workspace / "harness" / ".rsi_state.json"))
        # 单飞锁 + 每任务每日一次（auto 限频：每任务最多 1 轮、每日上限）
        self._improve_lock = threading.Lock()
        # 回滚与改进必须互斥：否则 git reset 会丢弃后台 apply 已写未提交的文件。
        self._rollback_lock = threading.Lock()
        self._task_days: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # 触发判定
    # ------------------------------------------------------------------
    def available(self) -> bool:
        return self.executor is not None and self.editor is not None

    def _task_key(self, task_text: str) -> str:
        return re_normalize(task_text or "")

    def _mark_done(self, task_text: str) -> None:
        key = self._task_key(task_text)
        if key:
            self._task_days[key] = self._daily.day or ""
            self._daily.mark_task(key)

    def _done_today(self, task_text: str) -> bool:
        key = self._task_key(task_text)
        return bool(key) and self._daily.task_done(key)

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
                adopt: bool = True,
                holdout_tasks: Optional[Sequence[str]] = None
                ) -> ImprovementOutcome:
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
            if callable(self.cancel_checker) and self.cancel_checker():
                out.errors.append("cancelled before improvement started")
                return out
            deadline = (time.monotonic() + self.wall_budget_s
                        if self.wall_budget_s > 0 else 0.0)
            for factory in (self.executor, self.editor, self.selector):
                if factory is not None:
                    try:
                        setattr(factory, "deadline", deadline)
                    except Exception:
                        pass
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
                          wall_budget_s=self.wall_budget_s,
                          holdout_tasks=(holdout_tasks
                                         if holdout_tasks is not None
                                         else self.holdout_tasks))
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
            out.evaluation = dict(result.evaluation or {})
            out.errors.extend(result.errors[:5])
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
                            reflection=ref,
                            rollouts=list(result.rollouts.values()))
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
            self._write_effect_record(out, domain)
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

    def _write_effect_record(self, out: ImprovementOutcome, domain: str) -> None:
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
                "evaluation": out.evaluation,
                "errors": out.errors[:5],
            }
            lib = libmod.Library(self.library_root, domain)
            lib.write_record(record)
        except Exception as exc:
            logger.debug("RSI effect record failed: %s", exc)

    # ------------------------------------------------------------------
    # 采纳落地：写回真实 harness 目录 + git 提交（可回退）
    # ------------------------------------------------------------------
    def apply(self, outcome: ImprovementOutcome) -> Path:
        """把采纳的 harness 树写回工作区 harness 目录，并提交 git。"""
        t0 = time.monotonic()
        root = surface.harness_dir(str(self.workspace))
        # 落盘前再校验一次：改进链路里可能有绕过 validate 的路径（提案树
        # 直接物化 / 外部调用），而这里一旦写入就是模型下次运行的系统提示。
        # 安全不变量（禁止「跳过确认」类指令）也在这道校验里。
        surface.validate(outcome.harness, auto_trigger=False)
        # 备份旧树（比 git 更直接的回退，git 不可用时也有兜底）。
        # 用纳秒而非秒：同一秒内连续两次采纳（auto 后台 + 显式指令）会让
        # int(time.time()) 撞名，copytree(dirs_exist_ok=True) 把两份备份合并
        # 成一份，第一次的回退点就此丢失。
        backup = root.parent / (root.name + f".bak-{time.time_ns()}")
        if root.is_dir():
            shutil.copytree(root, backup, dirs_exist_ok=True)
            self._prune_backups(root)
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
        try:
            from ..trace import get_tracer
            get_tracer(str(self.workspace), self.trace_enabled).stage(
                "harness_apply", task_id=outcome.task_id,
                files=len(outcome.harness),
                wall_s=round(time.monotonic() - t0, 3))
        except Exception:
            pass
        return root

    def _prune_backups(self, root: Path, keep: int = 10) -> None:
        """备份只保留最近 N 份，避免每次采纳都留一份完整 harness。"""
        try:
            backups = sorted(
                (p for p in root.parent.glob(root.name + ".bak-*")
                 if p.is_dir()), key=lambda p: p.name, reverse=True)
            for old in backups[max(1, int(keep)):]:
                shutil.rmtree(old, ignore_errors=True)
        except OSError:
            pass

    # ------------------------------------------------------------------
    # 变更历史 / 回滚入口
    #
    # apply() 已留下两种回退点（harness 内 git 提交 + `.bak-<ns>` 目录），但
    # 之前没有任何入口能看到「改了什么、为什么、怎么回退」——用户只能手动
    # 翻目录。这里提供只读历史与一次性回滚，供 UI / 宿主调用。
    # ------------------------------------------------------------------
    def history(self, limit: int = 20) -> List[Dict[str, str]]:
        """列出 harness 变更历史（git 提交优先；无 git 时退回备份目录）。"""
        root = surface.harness_dir(str(self.workspace))
        return harness_history(root, limit=limit)

    def rollback(self, target: str = "") -> str:
        """回滚 harness；与后台改进互斥，避免 git reset 丢数据。"""
        with self._rollback_lock, self._improve_lock:
            root = surface.harness_dir(str(self.workspace))
            return rollback_harness(root, self.workspace, target=target)


def _git(root: Path, *args: str, timeout: float = 20.0) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args], check=False,
                          capture_output=True, text=True, timeout=timeout)


def harness_history(root: Path, limit: int = 20) -> List[Dict[str, str]]:
    """harness 目录的变更历史。

    优先读 git 提交（含提交说明，能回答「改了什么 / 为什么」）；git 不可用或
    尚未产生提交时，退回 ``<harness>.bak-*`` 备份目录列表（至少能回退）。
    返回项：``{"kind": "git"|"backup", "ref": 提交号或备份名,
    "date": ..., "message": ...}``。
    """
    items: List[Dict[str, str]] = []
    if (root / ".git").is_dir():
        try:
            proc = _git(root, "log", f"-n{max(1, int(limit))}",
                        "--format=%H%x1f%ci%x1f%s")
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    parts = line.split("\x1f")
                    if len(parts) == 3:
                        items.append({"kind": "git", "ref": parts[0],
                                      "date": parts[1], "message": parts[2]})
        except (OSError, subprocess.SubprocessError):
            pass
    if items:
        return items
    # 无 git 历史：列备份目录（按名字里的纳秒时间戳倒序）
    try:
        backups = sorted(
            (p for p in root.parent.glob(root.name + ".bak-*") if p.is_dir()),
            key=lambda p: p.name, reverse=True)
    except OSError:
        backups = []
    for path in backups[:max(1, int(limit))]:
        items.append({
            "kind": "backup", "ref": path.name,
            "date": time.strftime(
                "%Y-%m-%d %H:%M:%S",
                time.localtime(path.stat().st_mtime)),
            "message": "采纳 harness 前的自动备份",
        })
    return items


def rollback_harness(root: Path, workspace: Path, target: str = "") -> str:
    """把 harness 回滚到 ``target``（git 提交号 / 备份目录名）；空 = 上一个版本。

    回滚后镜像技能到运行时目录并做一次新提交（保留「回滚过」这件事的历史，
    而不是改写历史）。返回给用户看的结果说明；失败时抛 RuntimeError。
    """
    root = Path(root)
    workspace = Path(workspace)
    if not root.is_dir():
        raise RuntimeError("harness 目录不存在，没有可回滚的变更")

    target = (target or "").strip()
    done = ""
    if target.startswith(root.name + ".bak-") or target.startswith(".bak-"):
        # 备份目录回滚：只覆盖文件，不动 .git（避免连历史一起回退）。
        backup = root.parent / (
            target if target.startswith(root.name) else f"{root.name}{target}")
        if not backup.is_dir():
            raise RuntimeError(f"备份不存在: {backup.name}")
        _restore_tree(backup, root)
        done = f"已回滚到备份 {backup.name}"
    elif (root / ".git").is_dir():
        rev = target or "HEAD~1"
        proc = _git(root, "rev-parse", "--verify", rev)
        if proc.returncode != 0 and not target:
            # 只有一次采纳（或首次提交）时没有 HEAD~1：退回最近一次 .bak。
            backups = sorted(
                (p for p in root.parent.glob(root.name + ".bak-*")
                 if p.is_dir()),
                key=lambda p: p.name, reverse=True)
            if backups:
                _restore_tree(backups[0], root)
                done = f"已回滚到备份 {backups[0].name}"
                rev = ""
        if proc.returncode != 0 and rev:
            raise RuntimeError(f"git 提交不存在: {rev}")
        if rev:
            head = _git(root, "rev-parse", "--short", "HEAD").stdout.strip()
            short = proc.stdout.strip()[:12]
            if _git(root, "reset", "--hard", proc.stdout.strip()).returncode != 0:
                raise RuntimeError(f"git 回滚失败: {rev}")
            done = f"已回滚 harness 到提交 {short}（原 HEAD {head or '?'}）"
    elif target:
        raise RuntimeError(f"未知的回滚目标: {target}")
    else:
        raise RuntimeError("没有 git 历史；请指定 .bak-* 备份目录名")

    _mirror_skills(root, workspace / "skills")
    try:
        from ..harness_loader import invalidate as _invalidate_harness
        _invalidate_harness(str(workspace))
    except Exception:
        pass
    _git_commit(root, f"rsi: rollback harness to {target or 'previous'}",
                allow_empty=True)
    return done


def harness_diff(root: Path, target: str = "") -> str:
    """返回当前 harness 相对 target 的统一 diff（git 提交或备份目录）。"""
    root = Path(root)
    target = (target or "").strip()
    if (root / ".git").is_dir():
        rev = target or "HEAD~1"
        try:
            proc = _git(root, "diff", rev, "--", ".")
            if proc.returncode == 0:
                return proc.stdout[:8000]
        except (OSError, subprocess.SubprocessError):
            pass
    if target.startswith(root.name + ".bak-") or target.startswith(".bak-"):
        backup = root.parent / (
            target if target.startswith(root.name) else f"{root.name}{target}")
        if backup.is_dir():
            lines: List[str] = []
            current = {p.relative_to(root).as_posix(): p for p in root.rglob("*")
                       if p.is_file() and ".git" not in p.parts}
            previous = {p.relative_to(backup).as_posix(): p
                        for p in backup.rglob("*") if p.is_file()}
            for rel in sorted(set(current) | set(previous)):
                a = (previous.get(rel).read_text(encoding="utf-8", errors="replace")
                     if previous.get(rel) else "")
                b = (current.get(rel).read_text(encoding="utf-8", errors="replace")
                     if current.get(rel) else "")
                lines.extend(difflib.unified_diff(
                    a.splitlines(), b.splitlines(),
                    fromfile=f"a/{rel}", tofile=f"b/{rel}", lineterm=""))
            return "\n".join(lines)[:8000]
    return "(无可用 diff；该版本可能没有 git 提交或备份内容)"


def _restore_tree(backup: Path, root: Path) -> None:
    """用备份完整覆盖 harness（保留 .git），删除备份中不存在的多余文件。"""
    # 只覆盖不删除会让新版本独有的提示词/规则在回滚后残留，造成新旧混用。
    for dst in list(root.iterdir()):
        if dst.name == ".git":
            continue
        if not (backup / dst.name).exists():
            try:
                if dst.is_dir():
                    shutil.rmtree(dst)
                else:
                    dst.unlink()
            except OSError:
                pass
    for src in backup.iterdir():
        if src.name == ".git":
            continue
        dst = root / src.name
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)


def _mirror_skills(harness_root: Path, runtime_root: Path) -> None:
    """兼容旧调用点；实际实现收敛在 surface，回放与采纳共用同一函数。"""
    surface.mirror_skills(harness_root, runtime_root)


def _git_commit(root: Path, message: str,
                allow_empty: bool = False) -> None:
    """harness 目录内 git 提交；git 不可用/未初始化时静默跳过（有 .bak 兜底）。

    ``allow_empty`` 供回滚使用：reset 后工作树与目标提交一致、没有 diff，
    但「回滚过」本身必须留在历史里（否则用户看不到自己回退到哪）。
    """
    try:
        if not (root / ".git").is_dir():
            subprocess.run(["git", "init", "-q"], cwd=root, check=False,
                           capture_output=True, timeout=20)
        subprocess.run(["git", "add", "-A"], cwd=root, check=False,
                       capture_output=True, timeout=20)
        cmd = ["git", "-c", "user.name=base-agent",
               "-c", "user.email=agent@local",
               "commit", "-q", "-m", message]
        if allow_empty:
            cmd.insert(-2, "--allow-empty")
        subprocess.run(cmd, cwd=root, check=False,
                       capture_output=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        pass


def _task_id(task_text: str) -> str:
    import hashlib
    return hashlib.sha1(re_normalize(task_text).encode()).hexdigest()[:12]


def re_normalize(text: str) -> str:
    return " ".join((text or "").split())[:200]
