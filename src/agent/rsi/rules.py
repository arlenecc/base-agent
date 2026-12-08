"""声明式中间件规则引擎（C8 的可编辑形式，P3）。

对应设计文档第 3 节 C8：harness/rules.json 提供「模型跳不过」的规则，
由 output_processor 等钩子在工具循环**之外**执行。规则只能声明：

    {"rules": [
      {"when": {"command_re": "...", "error_re": "...", "tool": "..."},
       "then": {"append_hint": "纯文本提示（注入工具结果）"}}
    ]}

规则引擎绝不执行代码（对齐 Harness2 插件 schema 校验的「hooks 只能是
command 形态」精神，这里更严格：只有文本提示）。集成点：output_processor
在渲染前调用 ``apply_rule_hints``，把命中的提示追加进 hint。
"""
from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import surface

# 规则条数/提示长度上限（surface.validate 也校验，这里运行时兜底）
_MAX_RULES = 20
_MAX_HINT = 400


@dataclass
class Rule:
    command_re: Optional[re.Pattern] = None
    error_re: Optional[re.Pattern] = None
    tool: str = ""
    append_hint: str = ""

    def match(self, tool: str, command: str, stdout: str, stderr: str,
              exit_code: Optional[int]) -> bool:
        if self.tool and self.tool != tool:
            return False
        if self.command_re and not self.command_re.search(command or ""):
            return False
        if self.error_re:
            text = (stderr or "") + "\n" + (stdout or "")
            if not self.error_re.search(text):
                return False
        return True


@dataclass
class Rules:
    rules: List[Rule] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not self.rules

    def hints(self, tool: str, command: str, stdout: str, stderr: str,
              exit_code: Optional[int]) -> List[str]:
        out: List[str] = []
        for r in self.rules:
            try:
                if r.match(tool, command, stdout, stderr, exit_code):
                    out.append(r.append_hint)
            except re.error:
                continue
        return out


def parse_rules(src: str) -> Rules:
    """解析 rules.json 文本。非法/超限规则静默丢弃（规则是增强不是红线）。"""
    rules: List[Rule] = []
    try:
        doc = json.loads(src)
    except (json.JSONDecodeError, ValueError):
        return Rules()
    if not isinstance(doc, dict):
        return Rules()
    for item in list(doc.get("rules") or [])[:_MAX_RULES]:
        if not isinstance(item, dict):
            continue
        when = item.get("when") or {}
        then = item.get("then") or {}
        hint = str(then.get("append_hint", "") or "").strip()[:_MAX_HINT]
        if not hint:
            continue
        try:
            rules.append(Rule(
                command_re=(re.compile(str(when["command_re"]), re.I)
                            if when.get("command_re") else None),
                error_re=(re.compile(str(when["error_re"]), re.I)
                          if when.get("error_re") else None),
                tool=str(when.get("tool", "") or "").strip(),
                append_hint=hint,
            ))
        except re.error:
            continue
    return Rules(rules=rules)


# 进程级缓存：harness 目录路径 -> (mtime, Rules)。规则文件小、改得少，
# 每次工具调用读盘不可取；mtime 变了自动重载（与 skill_hint 的缓存策略一致）。
_cache_lock = threading.Lock()
_cache: Dict[str, Tuple[float, Rules]] = {}


def get_rules(workspace: str) -> Rules:
    """取当前工作区的生效规则。harness 目录/rules.json 不存在 → 空规则。"""
    path = Path(workspace) / "harness" / "rules.json"
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return Rules()
    key = str(path)
    with _cache_lock:
        hit = _cache.get(key)
        if hit and abs(hit[0] - mtime) < 0.01:
            return hit[1]
        try:
            rules = parse_rules(path.read_text(encoding="utf-8"))
        except OSError:
            rules = Rules()
        _cache[key] = (mtime, rules)
        return rules


def apply_rule_hints(workspace: str, tool: str, command: str, stdout: str,
                     stderr: str, exit_code: Optional[int]) -> List[str]:
    """output_processor 集成点：返回应追加进 hint 的规则提示列表。"""
    try:
        rules = get_rules(workspace)
    except Exception:
        return []
    if rules.empty:
        return []
    try:
        return rules.hints(tool, command, stdout, stderr, exit_code)
    except Exception:
        return []
