"""RSI 成本台账：回放/编辑会话的 token 与耗时记账。

对应设计文档第 5 节护栏 3：k 预算封顶、超限终止、auto 模式限频的判定依据。
"""
from __future__ import annotations

import os
from contextlib import contextmanager

try:  # Windows 无 fcntl：退化为进程内锁（类级 Lock 仍生效）
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class LedgerEntry:
    label: str
    kind: str          # rollout | session
    tokens: int = 0
    wall_s: float = 0.0
    ok: bool = True
    error: str = ""


@contextmanager
def _cross_process_lock(path: str):
    """跨进程文件锁：多实例/回放子进程的限额与单飞不能互相覆盖。"""
    if fcntl is None:
        yield
        return
    lock_path = f"{path}.lock"
    try:
        os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)
        with open(lock_path, "a+") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        # 文件锁不可用时仍由类级 threading.Lock 保证进程内一致。
        yield


class Ledger:
    """一次任务级递归改进的成本台账（进程内对象，落盘在改进记录里）。"""

    def __init__(self, task_id: str, k: int = 1, mode: str = "k1"):
        self.task_id = task_id
        self.k = k
        self.mode = mode
        self.entries: List[LedgerEntry] = []
        self._t0 = time.monotonic()

    def rollout(self, label: str, tokens: int = 0, wall_s: float = 0.0,
                ok: bool = True, error: str = "") -> None:
        self.entries.append(LedgerEntry(label, "rollout", int(tokens),
                                        float(wall_s), bool(ok), str(error)))

    def session(self, label: str, tokens: int = 0, wall_s: float = 0.0,
                ok: bool = True, error: str = "") -> None:
        self.entries.append(LedgerEntry(label, "session", int(tokens),
                                        float(wall_s), bool(ok), str(error)))

    @property
    def total_tokens(self) -> int:
        return sum(e.tokens for e in self.entries)

    @property
    def total_wall_s(self) -> float:
        return sum(e.wall_s for e in self.entries)

    @property
    def elapsed_s(self) -> float:
        return time.monotonic() - self._t0

    def over_budget(self, token_budget: int, wall_budget_s: float) -> bool:
        """是否越过成本上限（超限即终止，防无限递归烧钱）。"""
        if token_budget > 0 and self.total_tokens > token_budget:
            return True
        if wall_budget_s > 0 and self.elapsed_s > wall_budget_s:
            return True
        return False

    def to_dict(self) -> Dict:
        return {
            "task_id": self.task_id,
            "k": self.k,
            "mode": self.mode,
            "total_tokens": self.total_tokens,
            "total_wall_s": round(self.total_wall_s, 2),
            "elapsed_s": round(self.elapsed_s, 2),
            "entries": [
                {"label": e.label, "kind": e.kind, "tokens": e.tokens,
                 "wall_s": round(e.wall_s, 2), "ok": e.ok, "error": e.error[:200]}
                for e in self.entries
            ],
        }


@dataclass
class DailyBudget:
    """auto 模式限频：按日期的改进次数计数（持久化到 harness/.rsi_state.json）。

    ``allow()`` 与 ``record()`` 必须互斥：auto 后台改进与用户显式指令可能并发
    进入，两者各自「读盘 → 判断 → 写盘」会互相覆盖（两条线程都读到 count=2，
    各写 3，第二次改进实际被漏记），限频因此失效。锁用类级——同一个状态文件
    可能被多个 DailyBudget 实例（不同 RSIManager）共享。
    """

    path: str
    day: str = ""
    count: int = 0
    # 每任务每日去重也落盘，避免进程重启后同一任务重复触发。
    tasks: Dict[str, str] = field(default_factory=dict, repr=False)
    _dirty: bool = field(default=False, repr=False)

    _lock = threading.Lock()

    def _load(self) -> None:
        import json
        import os
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
            self.day = str(data.get("day", ""))
            self.count = int(data.get("count", 0))
            raw_tasks = data.get("tasks")
            self.tasks = ({str(k): str(v) for k, v in raw_tasks.items()}
                          if isinstance(raw_tasks, dict) else {})
        except (OSError, ValueError, TypeError):
            self.day = ""
            self.count = 0
            self.tasks = {}

    def _persist(self) -> None:
        from ..atomic_io import atomic_write_json
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            atomic_write_json(self.path, {
                "day": self.day, "count": self.count, "tasks": self.tasks})
        except OSError:
            pass

    def allow(self, max_per_day: int) -> bool:
        """检查并**原子预留**一个名额，防止长任务期间并发请求全部通过。"""
        import datetime
        with self._lock, _cross_process_lock(self.path):
            today = datetime.date.today().isoformat()
            self._load()  # 每次取磁盘最新值，避免多实例各自持有旧 count
            if self.day != today:
                self.day = today
                self.count = 0
            if self.count >= max(0, int(max_per_day)):
                return False
            self.count += 1
            self._persist()
            return True

    def record(self) -> None:
        """兼容旧调用点：名额已在 allow() 预留，这里不再重复计数。"""
        return None

    def task_done(self, key: str) -> bool:
        """该任务指纹今天是否已跑过（跨进程有效）。"""
        import datetime
        if not key:
            return False
        with self._lock, _cross_process_lock(self.path):
            today = datetime.date.today().isoformat()
            self._load()
            if self.day != today:
                self.day = today
                self.count = 0
                self.tasks = {}
            return self.tasks.get(key) == today

    def mark_task(self, key: str) -> None:
        """落盘标记某任务今天已跑过。"""
        import datetime
        if not key:
            return
        with self._lock, _cross_process_lock(self.path):
            today = datetime.date.today().isoformat()
            self._load()
            if self.day != today:
                self.day = today
                self.count = 0
                self.tasks = {}
            self.tasks[key] = today
            self._persist()
