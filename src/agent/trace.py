"""结构化 trace：把一次任务的关键控制流事件写成 JSONL。

为什么需要：`_log` 只把字符串丢给 UI（且要开环境变量才落盘），事后复盘一次
失败任务只能翻气泡；harness 的任何改动（提示、压缩阈值、护栏）也没有客观
指标判断是变好还是变坏。这里提供**可聚合**的事件流：

    {"ts": 1796613292.1, "event": "tool", "name": "shell_run", "wall_s": 0.42,
     "ok": false, "out_len": 0, "error": "exit 1", "turn": 3, "run": 12}

设计约束：
    - 绝不抛异常：trace 是旁路，写失败不能影响主流程；
    - 线程安全：主对话线程 + 后台 aux/RSI 线程会并发写；
    - 按日 + 按大小轮转，单文件上限 8MB，最多保留 5 个历史文件；
    - 可关闭（config.trace_enabled=False 或 BASE_AGENT_TRACE=0）。
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

_MAX_BYTES = 8 * 1024 * 1024
_KEEP_ROTATIONS = 5
_ENV_DISABLE = "BASE_AGENT_TRACE"

_tracers: Dict[str, "Tracer"] = {}
_tracers_lock = threading.Lock()


class Tracer:
    """一个工作区一个 trace 文件（按日期分文件）。"""

    def __init__(self, directory: str, enabled: bool = True) -> None:
        self.dir = Path(directory)
        self.enabled = bool(enabled) and os.environ.get(_ENV_DISABLE, "1") != "0"
        self._lock = threading.Lock()
        self._fh = None
        self._path: Optional[Path] = None
        self._run_id = 0
        self._dropped = 0

    # ------------------------------------------------------------------
    def new_run(self) -> int:
        """开一次新的用户轮次，返回 run_id（用于把事件串起来）。"""
        with self._lock:
            self._run_id += 1
            return self._run_id

    @property
    def run_id(self) -> int:
        return self._run_id

    @property
    def dropped(self) -> int:
        return self._dropped

    def path(self) -> Optional[Path]:
        return self._path

    # ------------------------------------------------------------------
    def _target(self) -> Path:
        day = time.strftime("%Y-%m-%d")
        return self.dir / f"trace-{day}.jsonl"

    def _open(self) -> None:
        if self._fh is not None:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self._target()
        try:
            if path.exists() and path.stat().st_size >= _MAX_BYTES:
                self._rotate(path)
            self._fh = open(path, "a", encoding="utf-8")
            self._path = path
        except OSError:
            self._fh = None

    def _rotate(self, path: Path) -> None:
        for i in range(_KEEP_ROTATIONS - 1, 0, -1):
            src = path.with_suffix(f".jsonl.{i}")
            dst = path.with_suffix(f".jsonl.{i + 1}")
            if src.exists():
                try:
                    os.replace(src, dst)
                except OSError:
                    pass
        try:
            os.replace(path, path.with_suffix(".jsonl.1"))
        except OSError:
            pass
        # 超出保留数的旧文件直接删
        stale = path.with_suffix(f".jsonl.{_KEEP_ROTATIONS + 1}")
        if stale.exists():
            try:
                stale.unlink()
            except OSError:
                pass

    # ------------------------------------------------------------------
    def emit(self, event: str, **fields: Any) -> None:
        """写一条事件。任何失败都静默吞掉（旁路不许影响主流程）。"""
        if not self.enabled:
            return
        try:
            rec: Dict[str, Any] = {
                "ts": round(time.time(), 3),
                "event": event,
                "run": self._run_id,
                "tid": threading.get_ident(),
            }
            for k, v in fields.items():
                if v is None:
                    continue
                if isinstance(v, (str, int, float, bool)):
                    rec[k] = v
                else:
                    rec[k] = str(v)[:400]
            line = json.dumps(rec, ensure_ascii=False, default=str)
        except Exception:
            return
        with self._lock:
            try:
                # 长驻进程跨午夜：换到当天文件，不再往昨天文件追加。
                target = self._target()
                if self._fh is not None and self._path != target:
                    try:
                        self._fh.close()
                    except Exception:
                        pass
                    self._fh = None
                    self._path = None
                self._open()
                if self._fh is None:
                    self._dropped += 1
                    return
                self._fh.write(line + "\n")
                self._fh.flush()
            except Exception:
                self._dropped += 1
                try:
                    if self._fh is not None:
                        self._fh.close()
                except Exception:
                    pass
                self._fh = None

    def close(self) -> None:
        with self._lock:
            try:
                if self._fh is not None:
                    self._fh.close()
            except Exception:
                pass
            self._fh = None


class _NullTracer(Tracer):
    """禁用时的替身：接口一致、零 IO。"""

    def __init__(self) -> None:
        super().__init__(".", enabled=False)

    def emit(self, event: str, **fields: Any) -> None:  # noqa: D102
        return

    def new_run(self) -> int:  # noqa: D102
        return 0


def get_tracer(workspace: str, enabled: bool = True) -> Tracer:
    """按工作区取（并缓存）tracer；禁用时返回零开销替身。"""
    if not enabled or os.environ.get(_ENV_DISABLE, "1") == "0":
        return _NullTracer()
    key = str(workspace or ".")
    with _tracers_lock:
        t = _tracers.get(key)
        if t is None:
            t = Tracer(str(Path(key) / "logs"), enabled=True)
            _tracers[key] = t
        return t


def close_all() -> None:
    """退出时关闭全部缓存 tracer 的文件句柄。"""
    with _tracers_lock:
        tracers = list(_tracers.values())
        _tracers.clear()
    for t in tracers:
        try:
            t.close()
        except Exception:
            pass
