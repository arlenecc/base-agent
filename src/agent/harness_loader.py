"""harness 目录加载器：把可编辑面的常驻文件合并进系统提示。

P0 基础改造：agent.py 的 `_system_prompt` 内置三段（HEAD/MEMORY/TAIL）保持
不变作为**默认**；工作区 harness 目录若存在以下文件，则按序追加：

    harness/systemprompt.md   角色/流程补充
    harness/guardrails.md     硬约束
    harness/tool_guidance.md  工具使用指引

文件缺失/为空 = 无附加（行为与现在完全一致）。合并结果整体受
``ALWAYS_ON_MAX`` 字符上限约束，防止 RSI 或手写内容吃掉内核 system 配额。
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

from .rsi import surface

# 追加进系统提示前的总字符上限（= surface.ALWAYS_ON_MAX，两处同源）
MAX_APPEND_CHARS = surface.ALWAYS_ON_MAX

# 进程级缓存：按 always-on **文件**的 (mtime_ns,size) 失效。旧实现只看目录
# mtime，用户用 write_text 原地改 systemprompt.md/guardrails.md 时不会更新，
# 改动直到进程重启才生效。
_cache_lock = threading.Lock()
_cache: Dict[str, Tuple[tuple, str]] = {}


def _signature(root: Path) -> tuple:
    return tuple(
        (name, p.stat().st_mtime_ns, p.stat().st_size)
        if p.is_file() else (name, 0, 0)
        for name in surface.ALWAYS_ON
        for p in (root / name,)
    )


def invalidate(workspace: str) -> None:
    """显失效缓存（RSI 采纳后调用，避免依赖文件系统事件时序）。"""
    with _cache_lock:
        _cache.pop(str(Path(workspace) / "harness"), None)


def harness_append(workspace: str) -> str:
    """工作区 harness 常驻文件的合并文本（空 harness → 空串）。"""
    root = Path(workspace) / "harness"
    if not root.is_dir():
        return ""
    key = str(root)
    sig = _signature(root)
    with _cache_lock:
        hit = _cache.get(key)
        if hit and hit[0] == sig:
            return hit[1]
        text = _load_append(root)
        _cache[key] = (sig, text)
        return text


def _load_append(root: Path) -> str:
    parts = []
    total = 0
    for name in surface.ALWAYS_ON:
        p = root / name
        try:
            content = p.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if not content:
            continue
        if total + len(content) > MAX_APPEND_CHARS:
            content = content[:max(0, MAX_APPEND_CHARS - total)]
        if not content:
            break
        parts.append(content)
        total += len(content)
    return "\n\n".join(parts)


def merge_system_prompt(base: str, workspace: str) -> str:
    """内置系统提示 + harness 常驻追加（空 harness 时原样返回 base）。"""
    extra = harness_append(workspace)
    if not extra:
        return base
    return base + "\n\n# Harness（可编辑面常驻内容，见 workspace/harness/）\n" + extra
