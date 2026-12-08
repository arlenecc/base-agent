"""工具输出后处理器：全量落盘 + 分类针对性压缩 + 结构化返回。

设计目标：shell_run / code_run 的海量输出不再原样进上下文，而是：
  1. 全量写入 <workspace>/logs/<YYYY-MM-DD>.log，每段带唯一 log_id；
  2. 规范化（ANSI/\r 进度条/控制字符）；
  3. 分类（DATA/LOG/EFFECT/GIT_DATA/unknown）+ 类型专用提取；
  4. 显著性锚点窗口 + 模板折叠去重 + 通用兜底；
  5. 结构化渲染（exit_code/log_id/行数/省略标记/hint）。

所有函数纯 Python、无外部依赖，可独立单测。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

logger = __import__("logging").getLogger(__name__)

# ---------------------------------------------------------------------------
# 命令分类词典（用户提供的参考集，按生态扩展）
# ---------------------------------------------------------------------------

DATA_COMMANDS = {
    "ls", "dir", "vdir", "tree", "pwd", "echo", "printf", "cat", "bat",
    "head", "tail", "nl", "wc", "stat", "file", "find", "fd", "grep", "rg",
    "ag", "ack", "jq", "yq", "env", "printenv", "which", "whereis", "type",
    "readlink", "realpath", "basename", "dirname", "date", "whoami", "id",
    "uname", "hostname", "df", "du", "ps", "md5sum", "sha256sum",
}
LOG_COMMANDS = {
    "pytest", "jest", "vitest", "cargo", "go", "make", "cmake", "ninja",
    "gcc", "clang", "tsc", "webpack", "vite", "eslint", "ruff", "mypy",
    "clippy", "npm", "pnpm", "yarn", "pip", "poetry", "mvn", "gradle",
    "docker", "kubectl", "terraform", "ansible",
}
EFFECT_COMMANDS = {
    "mkdir", "touch", "rm", "cp", "mv", "chmod", "chown", "ln", "cd",
    "export", "source", "true",
}
GIT_DATA_COMMANDS = {
    "status", "diff", "log", "show", "branch", "tag", "ls-files", "blame",
    "remote", "config",
}
# LOG 类命令的「数据查询」子命令：输出是查询结果（列表/明细/配置），不是
# 构建/测试日志。必须按数据型 head+tail 处理——若走日志的 exit=0 激进压缩
# 只留摘要+尾部，开头的查询结果（如 pip list 里按字母序排在前面的包名）
# 会被整段丢掉，模型会误判「包不存在」之类。
LOG_DATA_SUBCOMMANDS = {
    "pip": {"list", "freeze", "show", "config", "cache", "index", "inspect"},
    "npm": {"ls", "list", "view", "info", "config", "outdated", "root", "bin", "pkg"},
    "pnpm": {"ls", "list", "view", "info", "config", "outdated"},
    "yarn": {"list", "info", "config", "outdated"},
    "docker": {"ps", "images", "inspect", "stats", "logs"},
    "kubectl": {"get", "describe", "top", "explain"},
    "go": {"list", "env", "version", "doc"},
    "cargo": {"tree", "search", "metadata", "pkgid"},
    "terraform": {"state", "output", "providers"},
}
# 数据型工具（code_run 里调用）通过内容特征识别，见 _classify_by_genre

# 显著性锚点
CRITICAL = re.compile(
    r"(Traceback \(most recent call last\)|Exception|Error:|error\[E\d+\]|error:"
    r"|fatal error:|FAILED|--- FAIL:|panicked at|AssertionError|Segmentation fault"
    r"|Killed|OutOfMemory|Permission denied|No such file|command not found"
    r"|undefined reference|cannot find|ModuleNotFoundError|warning:|WARNING:|WARN\b"
    r"|FATAL|fatal:|panic:|PANIC|assert|Assertion|OOM|out of memory"
    r"|timed out|timeout|SIGKILL|core dumped|segmentation fault)", re.I)
SUMMARY = re.compile(
    r"(^\s*=+ .*(passed|failed|error).* =+\s*$|^test result:|^\s*Tests:\s"
    # Go 测试摘要行形如 "ok  package/path  0.12s"：要求路径含 / 或 . 且带耗时，
    # 避免把普通英文正文 "ok line" 误判成摘要（会耗尽锚点预算挤掉真错误）。
    r"|^(ok|FAIL)\s+[\w./-]+[/.\w-]+\s+\d+(?:\.\d+)?[mµu]?s"
    r"|\b\d+ (passed|failed|skipped|warnings?|errors?)\b"
    r"|^(BUILD SUCCESS|BUILD FAILURE|Finished|Done in|Compiled)"
    # 包管理器安装统计（exit=0 激进压缩时「装了多少包、耗时多少」必须留）：
    # pip "Successfully installed a-1.0 b-2.0"、npm "added 120 packages in 3.2s"、
    # pip 的 "Installing collected packages:" 头行。
    r"|^Successfully installed\b"
    r"|\badded \d+ packages? in \d+(?:\.\d+)?s\b"
    r"|^Installing collected packages:)", re.M)
# 强错误锚点：CRITICAL 去掉 warn 系。用于「UNKNOWN 命令该走数据型还是
# 日志型」的路由决策——数据表的 status 列常有 "warn" 值，会被 CRITICAL 的
# WARN\b(re.I) 误判成密集错误锚点，把表格逼进日志保守压缩（只留头尾 21 行，
# 丢光 90% 数据）。warn 属于弱信号，不参与该决策；真错误（Error/Failed/
# Exception/panic）仍有效。npm 等日志命令不受影响（它们走命令名分类）。
CRIT_HARD = re.compile(
    r"(Traceback \(most recent call last\)|Exception|Error:|error\[E\d+\]|error:"
    r"|fatal error:|FAILED|--- FAIL:|panicked at|AssertionError|Segmentation fault"
    r"|Killed|OutOfMemory|Permission denied|No such file|command not found"
    r"|undefined reference|cannot find|ModuleNotFoundError"
    r"|FATAL|fatal:|panic:|PANIC|OOM|out of memory"
    r"|timed out|timeout|SIGKILL|core dumped|segmentation fault)", re.I)
LIBFRAME = re.compile(
    r"(site-packages|dist-packages|/usr/lib/python|node_modules"
    r"|/rustc/|\.cargo/registry|/go/pkg/mod"
    r"|/agent/tools/code_run\.py|/agent/tools/shell_run\.py)")

GENRES = [
    ("traceback", r"Traceback \(most recent call last\):"),
    ("jvm", r"Exception in thread|^\s+at [\w.$]+\([\w.]+:\d+\)"),
    ("pytest", r"=+ test session starts|=+ \d+ (failed|passed)"),
    ("cargo", r"^test result: |^error\[E\d+\]|panicked at"),
    ("gotest", r"^--- FAIL:|^FAIL\s+\S+|^ok\s+\S+\s"),
    ("jest", r"Tests:\s+\d+ (failed|passed)"),
    ("compile", r"^\S+:\d+:\d+: (error|warning):"),
    ("diff", r"^diff --git |^@@ -\d+"),
    # 注意：json 不放进 GENRES —— 老实现用 re.M 的 ``^\s*[\{\[]`` 匹配任意
    # 行首的 [ 或 {，process_output 注入的 ``[stderr]`` 分隔行首是 ``[``，
    # 导致**任何带 stderr 的输出**都被判成 json → 走 extract_data，绕过
    # 日志提取器（错误锚点/行号/genre 增强全部失效）。json 判定改为
    # classify_genre 里的「首个非空行」显式检查。
    ("log", r"^\d{4}-\d{2}-\d{2}|^(INFO|WARN|DEBUG|ERROR|TRACE)\b"),
]
GENRES_COMPILED = [(n, re.compile(p, re.M)) for n, p in GENRES]

# 默认预算：内核 l1_trim 默认 max_tool_chars=6000，这里给渲染头/分隔标记
# 预留约 600 字符，保证「处理完 + 结构化头」整体不超过内核预算，避免
# 内核 l0/l1 再做无语义 head/tail 二次截断（那会腰斩错误锚点）。
_DEFAULT_BUDGET = 5200
_NO_COMPRESS_THRESHOLD = 5000   # 总输出 ≤5000 字直接返回
_HEAD_BUDGET = 1500             # extract_log 锚点预算里为头尾窗口预留的量
_CONTEXT_LINES = 3
# 常见终止信号（负退出码 → 名称），render_error 显式告知 killed/OOM。
_SIGNAL_NAMES = {9: "SIGKILL", 15: "SIGTERM", 6: "SIGABRT", 11: "SIGSEGV", 8: "SIGFPE"}

# 日志落盘锁（同一进程内多工具线程并发写同一文件）
_LOG_LOCK = threading.Lock()

# ANSI / 控制字符
_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# 模板聚类：把数字、路径、hex、时间戳替换成占位符
_TEMPLATE_RE = re.compile(
    r"(0x[0-9a-fA-F]+|\b\d+(?:\.\d+)?\b|/[^\s:/]+(?:/[^\s:/]*)+|\b[0-9a-fA-F]{8,}\b"
    r"|\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})")


# ---------------------------------------------------------------------------
# 1. 规范化
# ---------------------------------------------------------------------------

def normalize(text: str) -> str:
    """去 ANSI 转义码、处理 \r 进度条覆盖、控制字符。"""
    if not text:
        return ""
    s = _ANSI_RE.sub("", text)
    # \r 覆盖：逐段处理——\r 前的内容若被 \r 后内容覆盖（行内），保留最后一段；
    # 常见进度条 "Downloading 10%\rDownloading 50%\rDone" → "Done"
    out_lines = []
    for line in s.split("\n"):
        if "\r" in line:
            parts = line.split("\r")
            # 取最后一个非空片段；若最后为空取倒数第二个（避免全丢）
            last = next((p for p in reversed(parts) if p.strip()), parts[-1])
            line = last
        out_lines.append(_CTRL_RE.sub("", line))
    return "\n".join(out_lines)


# ---------------------------------------------------------------------------
# 2. 分类
# ---------------------------------------------------------------------------

def classify_command(command: str, exit_code: Optional[int] = None) -> str:
    """按命令名分类：DATA / LOG / EFFECT / GIT_DATA / UNKNOWN。"""
    cmd = (command or "").strip()
    # 取第一个有效 token（去掉环境变量前缀、sudo 等），并记下它的下标：
    # 子命令是「该 token 之后的那个」，不能用固定的 tokens[1]——`FOO=1
    # git diff` / `sudo pip list` 里 tokens[1] 是命令本身而不是子命令。
    tokens = cmd.split()
    first = ""
    first_idx = -1
    for i, tok in enumerate(tokens):
        if "=" in tok and not tok.startswith("/"):
            continue   # FOO=bar 前缀
        if tok in ("sudo", "env", "time", "command", "nohup"):
            continue
        first = os.path.basename(tok).lower()
        first_idx = i
        break
    sub = tokens[first_idx + 1].lower() if first_idx >= 0 and first_idx + 1 < len(tokens) else ""
    # git 子命令
    if first == "git":
        return "GIT_DATA" if sub in GIT_DATA_COMMANDS else "UNKNOWN"
    if first in DATA_COMMANDS:
        return "DATA"
    if first in LOG_COMMANDS:
        if first in LOG_DATA_SUBCOMMANDS and sub in LOG_DATA_SUBCOMMANDS[first]:
            return "DATA"
        return "LOG"
    if first in EFFECT_COMMANDS:
        return "EFFECT"
    return "UNKNOWN"


def classify_genre(text: str, kind: str) -> str:
    """按内容特征识别 genre（traceback/pytest/cargo/json/...）。"""
    # json 只看「首个非空行」是否以 { / [ 开头：整段输出本身是 JSON 文档。
    # 必须排除 process_output 注入的 ``[stderr]`` 分隔行（行首也是 [）。
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    if first.startswith(("{", "[")) and first != "[stderr]":
        return "json"
    if kind == "DATA":
        return "data"
    for name, pat in GENRES_COMPILED:
        if pat.search(text):
            return name
    return kind.lower()


# ---------------------------------------------------------------------------
# 3. 提取器
# ---------------------------------------------------------------------------

def _anchors_with_context(lines: List[str], budget: int,
                          context: int = _CONTEXT_LINES) -> List[Tuple[int, str]]:
    """找显著性锚点行 + 上下各 context 行，按预算返回 (行号, 行)。"""
    hits = []
    for i, line in enumerate(lines):
        if CRITICAL.search(line) or SUMMARY.search(line):
            hits.append(i)
    picked: Dict[int, str] = {}
    used = 0
    for i in hits:
        chunk = []
        for j in range(max(0, i - context), min(len(lines), i + context + 1)):
            if j not in picked:
                chunk.append((j, lines[j]))
        full = False
        for j, ln in chunk:
            cost = len(ln) + 1
            if used + cost > budget:
                full = True
                break
            picked[j] = ln
            used += cost
        if full or used >= budget:
            break
    return sorted(picked.items())


def extract_log(text: str, genre: str, exit_code: Optional[int],
                budget: int) -> Tuple[str, str]:
    """日志型提取：按 genre 保留关键区块 + 锚点窗口。返回 (摘要, hint)。"""
    lines = text.splitlines()
    anchor_budget = max(1000, budget - 2 * _HEAD_BUDGET)
    anchored = _anchors_with_context(lines, anchor_budget)
    anchored_idx = {i for i, _ in anchored}

    hint_parts: List[str] = []
    # stderr 区域（process_output 注入的 [stderr] 分隔行之后）
    stderr_start = 0
    if "[stderr]" in lines:
        stderr_start = lines.index("[stderr]") + 1

    # 退出码驱动。注意：exit=0 不代表输出无错（命令可能 `|| true` 吞掉错误码），
    # 若检测到较密集的 CRITICAL 锚点则降级为保守模式，避免把错误压没。
    critical_count = sum(1 for ln in lines if CRITICAL.search(ln))
    conservative = not (exit_code == 0 and critical_count <= 2)
    if not conservative:
        # 成功：激进压缩——摘要行 + 锚点 + 头部窗口 + 最后几行。
        # 头部窗口必须保留：UNKNOWN/数据型命令输出（表格、列表）没有摘要行，
        # 只留尾部会把表头与前半结果整段丢掉（模型无法判断「开头是什么」）。
        summary_lines = [(i, ln) for i, ln in enumerate(lines) if SUMMARY.search(ln)]
        head_n = min(10, len(lines))
        tail_n = min(40, len(lines), max(8, budget // 150))
        tail_start = len(lines) - tail_n
        idxs = sorted({i for i, _ in summary_lines} | anchored_idx |
                      set(range(head_n)) |
                      set(range(tail_start, len(lines))))
        hint_parts.append(
            f"exit=0 激进压缩：摘要 {len(summary_lines)} 行 + 头 {head_n} 行 + 末尾 {tail_n} 行")
    else:
        # 失败/吞码：保守压缩。头尾窗口按 budget 动态扩展（原固定 15 行
        # 在 budget=5200 时只产出几百字，过度压缩会丢上下文）。
        # 每行按约 60 字符估算，头尾各占 budget 的 1/4 左右，余量给锚点。
        per_side = max(15, min(80, budget // 240))
        head_n = min(per_side, len(lines))
        tail_n = min(per_side, len(lines))
        idxs = sorted(set(range(head_n)) | anchored_idx |
                      set(range(max(0, len(lines) - tail_n), len(lines))))
        if exit_code == 0:
            hint_parts.append(
                f"exit=0 但检测到 {critical_count} 处错误锚点，按失败保守压缩（可能被吞码）；头尾各 {head_n} 行")
        else:
            hint_parts.append(
                f"exit={exit_code} 保守压缩：错误锚点 ±{_CONTEXT_LINES} 行 + 头尾各 {head_n} 行")

    # genre 专用增强
    if genre == "pytest":
        fail_idx = {i for i, ln in enumerate(lines)
                    if re.search(r"(FAILURES|FAILED|ERRORS|E\s+\S)", ln)}
        idxs = sorted(set(idxs) | fail_idx)
        hint_parts.append("pytest：保留 FAILURES/失败用例详情")
    elif genre == "jest":
        fail_idx = {i for i, ln in enumerate(lines)
                    if re.search(r"(●|✕|Expected|Received|\bat \S+ \(|FAIL\b)", ln)}
        idxs = sorted(set(idxs) | fail_idx)
        hint_parts.append("jest：保留失败用例详情")
    elif genre in ("cargo", "compile", "gotest"):
        err_idx = {i for i, ln in enumerate(lines)
                   if re.search(r"(error\[E\d+\]|:\d+:\d+: error:|fatal error:)", ln, re.I)}
        idxs = sorted(set(idxs) | err_idx)
        hint_parts.append(f"{genre}：保留错误 + 首个错误上下文")
    elif genre == "traceback":
        # 折叠 site-packages 帧：锚点里排除库帧
        idxs = [i for i in idxs if not LIBFRAME.search(lines[i])]
        hint_parts.append("traceback：折叠 site-packages/node_modules 库帧")
    # 下载/构建进度行：按内容特征折叠（不依赖 genre 名，pip/npm/UNKNOWN 均生效）
    # 保留最后一条作为"最终状态"，其余进度行丢弃。
    progress_idx = [i for i, ln in enumerate(lines)
                    if re.search(r"(Downloading|Collecting|%\|)", ln)]
    if len(progress_idx) > 2:
        drop = set(progress_idx[:-1])   # 最后一条进度保留（通常是完成行）
        idxs = [i for i in idxs if i not in drop]
        hint_parts.append(f"折叠 {len(drop)} 行下载/进度噪声")

    # 失败/吞码时 stderr 优先：需求要求「stderr 几乎全保留」。stderr 区域给
    # ≤budget/2 的专项额度，从最新行往前补足（锚点行必保）。渲染时对非
    # stderr 行按「预算 - 该额度」截停，保证 stderr 行按行序排在最后也不会
    # 被前面的 stdout 头/锚点挤掉。
    stderr_reserve = 0
    if conservative and stderr_start and stderr_start < len(lines):
        stderr_reserve = min(
            budget // 2,
            sum(len(lines[i]) + 1 for i in range(stderr_start, len(lines))))
        keep = {i for i in idxs if i >= stderr_start}
        used_s = sum(len(lines[i]) + 1 for i in keep)
        for i in range(len(lines) - 1, stderr_start - 1, -1):
            if i in keep:
                continue
            cost = len(lines[i]) + 1
            if used_s + cost > stderr_reserve:
                break   # 更新的行都放不下，更旧的更放不下
            keep.add(i)
            used_s += cost
        idxs = sorted(set(idxs) | keep)
        hint_parts.append(f"失败：stderr 优先保留 {len(keep)} 行（额度 ≤budget/2）")

    # 按预算组装（保留行号）
    rendered: List[str] = []
    used = 0
    last_i = -1
    for i in idxs:
        if i < 0 or i >= len(lines):
            continue
        prefix = ""
        if i > last_i + 1:
            prefix = f"  … [省略 {i - last_i - 1} 行] …\n"
        ln = f"{i + 1:>5}: {lines[i]}"
        is_err = bool(stderr_start) and i >= stderr_start
        reserve = stderr_reserve if not is_err else 0
        cost = len(prefix) + len(ln) + 1
        if used + cost > budget - reserve:
            if not is_err or used + len(ln) + 1 > budget:
                break
            prefix = ""   # 预算只够裸行：去掉省略标记硬塞
            cost = len(ln) + 1
        rendered.append(prefix + ln)
        used += cost
        last_i = i
    return "\n".join(rendered), "；".join(hint_parts)


def _extract_json_data(text: str, budget: int) -> Tuple[str, str]:
    """大 JSON：保留 schema 概览 + 头尾样本 + 统计，而非粗暴 head/tail。"""
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        # JSON Lines / 被日志包裹的 JSON：尝试逐行解析
        objs = []
        for ln in text.splitlines():
            ln = ln.strip()
            # 跳过 process_output 注入的 [stderr] 分隔行（行首也是 [）
            if ln == "[stderr]" or not ln.startswith(("{", "[")):
                continue
            try:
                objs.append(json.loads(ln))
            except ValueError:
                pass
        if not objs:
            return "", ""
        data = objs

    def _shape(v, depth=0) -> str:
        if depth > 2:
            return type(v).__name__
        if isinstance(v, dict):
            keys = list(v.keys())[:8]
            return "{" + ", ".join(f"{k}:{_shape(v[k], depth+1)}" for k in keys) + "}"
        if isinstance(v, list):
            return f"list[{len(v)}] of {_shape(v[0], depth+1) if v else 'empty'}"
        return type(v).__name__

    parts = [f"[JSON 概览] shape={_shape(data)}", f"长度={len(text)} 字符"]
    if isinstance(data, list):
        parts.append(f"记录数={len(data)}")
        sample = json.dumps(data[:2], ensure_ascii=False, indent=1)
        tail_s = json.dumps(data[-1:], ensure_ascii=False, indent=1)
    elif isinstance(data, dict):
        sample = json.dumps(data, ensure_ascii=False, indent=1)
        tail_s = ""
    else:
        sample = json.dumps(data, ensure_ascii=False)
        tail_s = ""
    room = budget - sum(len(p) for p in parts) - 60
    if room > 0:
        parts.append("--- 样本 ---")
        if len(sample) + len(tail_s) <= room:
            parts.append(sample)
        else:
            half = room // 2
            parts.append(sample[:half] + "\n… [样本截断] …\n" +
                          (tail_s or sample[-half:]))
        if tail_s and len(sample) + len(tail_s) > room:
            parts.append("--- 尾部样本（见上拼接） ---")
    return "\n".join(parts), "JSON 数据型：schema/shape + 样本 + 统计（非语义删减）"


def extract_data(text: str, genre: str, budget: int) -> Tuple[str, str]:
    """数据型：紧凑化不删减；大 JSON 走 schema+样本专项，其它 head/tail。"""
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    compact = "\n".join(lines)
    if len(compact) <= budget:
        return compact, "数据型：完整保留（仅紧凑化空行/行尾空白）"
    first = next((ln.strip() for ln in lines), "")
    if genre == "json" or (first.startswith(("{", "[")) and first != "[stderr]"):
        js, hint = _extract_json_data(compact, budget)
        if js:
            return js, hint
    # 超预算 head+tail：按**整行**切分（旧实现按字符切 1500+1500，会把行
    # 拦腰砍断产生无法解读的碎片，如 "sion" / "line 0022 xxxx"），且头尾
    # 预算按传入 budget 比例分配（旧实现固定 1500+1500，预算小时仍超限、
    # 预算大时又过度丢弃）。head/tail 覆盖全部内容时直接完整返回。
    marker = "… [数据型输出超过预算，中间省略] …"
    side = max(200, (budget - len(marker) - 10) // 2)
    head, head_used = [], 0
    for ln in lines:
        if head_used + len(ln) + 1 > side:
            break
        head.append(ln)
        head_used += len(ln) + 1
    tail, tail_used = [], 0
    for ln in reversed(lines):
        if tail_used + len(ln) + 1 > side:
            break
        tail.append(ln)
        tail_used += len(ln) + 1
    tail.reverse()
    if len(head) + len(tail) >= len(lines):
        return compact, "数据型：完整保留（仅紧凑化空行/行尾空白）"
    omitted = len(lines) - len(head) - len(tail)
    return (f"{chr(10).join(head)}\n{marker}\n{chr(10).join(tail)}",
            f"数据型：超预算，head {len(head)} 行 + tail {len(tail)} 行"
            f"（省略 {omitted} 行，按整行切分，无删减）")


def condense_traceback(tb: str, max_chars: int = 4000) -> str:
    """Traceback 专用压缩：保留异常类型/消息 + 用户代码帧，折叠库帧。

    根因常在首个用户帧与最后一条异常消息，site-packages 等第三方栈一般是噪声。
    """
    lines = tb.splitlines()
    if not lines:
        return tb
    kept: List[tuple] = []
    lib_skipped = 0
    skip_source = False
    for i, ln in enumerate(lines):
        stripped = ln.strip()
        if LIBFRAME.search(ln):
            lib_skipped += 1
            skip_source = True   # 连带跳过该帧的源码上下文行
            continue
        # 库帧后的源码行/波浪线（缩进，非 File/异常行）也属于噪声
        if skip_source and stripped and not stripped.startswith("File ") \
                and not re.match(r"^\w*(Error|Exception|Warning|Killed|Break):", stripped):
            continue
        skip_source = False
        kept.append((i, ln))
    # 异常行（最后几行）永远保留，但工具自身包装帧除外
    tail_start = max(0, len(lines) - 6)
    for i in range(tail_start, len(lines)):
        if not any(k == i for k, _ in kept) and not LIBFRAME.search(lines[i]):
            kept.append((i, lines[i]))
    kept.sort()
    out = []
    prev = -1
    for i, ln in kept:
        if i > prev + 1:
            out.append(f"  … [省略库帧 {i-prev-1} 行] …")
        out.append(ln)
        prev = i
    # 二次清洗：去掉「省略库帧」标记后紧跟的孤立源码行/波浪线
    cleaned = []
    after_skip_note = False
    for ln in out:
        if ln.startswith("  … [省略库帧"):
            after_skip_note = True
            cleaned.append(ln)
            continue
        if after_skip_note:
            s = ln.strip()
            if s.startswith("File ") or re.match(r"^\w*(Error|Exception|Warning):", s):
                after_skip_note = False
            else:
                continue   # 库帧的源码上下文行，丢弃
        cleaned.append(ln)
    result = "\n".join(cleaned)
    if lib_skipped:
        result += f"\n[折叠 {lib_skipped} 个库帧；完整栈见日志 log_id]"
    if len(result) > max_chars:
        result = result[:max_chars // 2] + "\n… [中间截断] …\n" + result[-max_chars // 2:]
    return result


def extract_effect(text: str, stderr_text: str,
                   exit_code: Optional[int]) -> Tuple[str, str]:
    """操作型：成功→确认（短输出顺带保留）；失败→全量 stderr。"""
    if exit_code == 0:
        t = (text + (f"\n[stderr]\n{stderr_text}" if stderr_text else "")).strip()
        # 短输出（如 mkdir -v 列出创建项）是有效信息，不丢；
        # 长输出多为噪声，压成一行确认。
        if t and len(t) <= 200:
            return f"操作成功：{t}", "操作型：成功，保留短输出"
        return "操作成功（exit=0）", "操作型：成功，长输出折叠为确认行"
    # 失败：全量 stderr（stderr 为空才回退 stdout）。后续仍受 budget 兜底。
    out = stderr_text.strip() or text.strip()
    return out, "操作型：失败，保留全量 stderr"


# ---------------------------------------------------------------------------
# 4. 折叠去重（连续相同行 + 模板聚类，Drain 风格简化版）
# ---------------------------------------------------------------------------


def fold_duplicates(lines: List[str], template: bool = True) -> Tuple[List[str], int]:
    """连续相同行折叠为 ×N；模板相同（仅数字/路径/时间戳不同）的相邻行也折叠。

    ``template=False`` 时只折叠**逐字节相同**的行——数据型输出（表格、数值、
    git 输出）禁止模板折叠，否则两条不同数据会被压成一条 ×N（信息破坏）。
    模板折叠对 CRITICAL 锚点行豁免：显著性错误行保持逐条可辨（哪一项失败
    是诊断关键），仅对通过项/INFO 噪声/进度行生效。
    """
    if not lines:
        return [], 0
    out: List[str] = []
    i = 0
    saved = 0
    while i < len(lines):
        line = lines[i]
        tmpl = _TEMPLATE_RE.sub("<*>", line)
        can_template = template and not CRITICAL.search(line)
        j = i + 1
        while j < len(lines):
            nxt = lines[j]
            if nxt == line:
                j += 1
            elif (can_template and not CRITICAL.search(nxt)
                  and _TEMPLATE_RE.sub("<*>", nxt) == tmpl):
                j += 1
            else:
                break
        count = j - i
        if count == 1:
            out.append(line)
        else:
            out.append(f"{line}  [重复 ×{count}]")
            saved += count - 1
        i = j
    return out, saved


# ---------------------------------------------------------------------------
# 5. 通用兜底
# ---------------------------------------------------------------------------

def fallback_extract(text: str, budget: int) -> Tuple[str, str]:
    """head + tail + 锚点窗口，总量控制在预算内。

    头尾预算按传入 budget 比例分配（旧实现固定 1500+1500：预算小时 tail
    被 head+锚点挤掉、预算大时又浪费），渲染前先给尾部预留额度，保证
    「结尾的错误摘要」在任何预算下都在。
    """
    lines = text.splitlines()
    n = len(lines)
    side = max(250, budget // 3)
    anchor_budget = max(400, budget - 2 * side - 300)

    head = lines[:20]
    while head and sum(len(x) + 1 for x in head) > side:
        head.pop()
    tail = lines[-20:]
    while tail and sum(len(x) + 1 for x in tail) > side:
        tail.pop(0)
    anchored = _anchors_with_context(lines, anchor_budget)

    # 合并去重（head/tail 优先）
    picked: Dict[int, str] = {}
    for i, ln in enumerate(head):
        picked[i] = ln
    for k, ln in enumerate(tail):
        picked.setdefault(n - len(tail) + k, ln)
    for i, ln in anchored:
        picked.setdefault(i, ln)

    tail_start = n - len(tail)
    tail_reserve = sum(len(x) + 1 for x in tail) + 24   # 尾块 + 一个省略标记
    rendered = []
    used = 0
    prev = -1
    for i in sorted(picked):
        ln = f"{i+1:>5}: {picked[i]}"
        is_tail = i >= tail_start
        reserve = 0 if is_tail else tail_reserve
        gap = 0
        if i > prev + 1:
            gap = len(f"  … [省略 {i-prev-1} 行] …") + 1
        if used + gap + len(ln) + 1 > budget - reserve:
            if not is_tail:
                break
            if used + len(ln) + 1 > budget:
                break
            gap = 0
        if gap:
            rendered.append(f"  … [省略 {i-prev-1} 行] …")
            used += gap
        rendered.append(ln)
        used += len(ln) + 1
        prev = i
    return "\n".join(rendered), (
        f"通用兜底：head {len(head)} 行 + tail {len(tail)} 行 + 锚点 {len(anchored)} 处")


# ---------------------------------------------------------------------------
# 6. 全量日志落盘
# ---------------------------------------------------------------------------

def write_full_log(workspace: str, log_id: str, command: str,
                   stdout: str, stderr: str, exit_code: Optional[int],
                   elapsed: float, kind: str = "shell") -> Optional[str]:
    """把全量输出写入 <workspace>/logs/<YYYY-MM-DD>.log，每段带 log_id。

    返回日志文件相对路径（如 logs/2026-11-30.log），失败返回 None。
    """
    if not workspace:
        return None
    try:
        today = datetime.now().strftime("%Y-%m-%d")
        logs_dir = os.path.join(workspace, "logs")
        os.makedirs(logs_dir, exist_ok=True)
        path = os.path.join(logs_dir, f"{today}.log")
        header = (
            f"\n===== log_id={log_id} kind={kind} "
            f"ts={datetime.now().isoformat(timespec='seconds')} "
            f"exit={exit_code} elapsed={elapsed:.3f}s =====\n"
            f"$ {command[:500]}\n"
            f"--- stdout ({len(stdout)} chars) ---\n{stdout}\n"
            f"--- stderr ({len(stderr)} chars) ---\n{stderr}\n"
            f"===== end log_id={log_id} =====\n"
        )
        with _LOG_LOCK:
            with open(path, "a", encoding="utf-8") as f:
                f.write(header)
        return f"logs/{today}.log"
    except Exception as e:
        logger.warning("写入全量日志失败: %s", e)
        return None


def make_log_id(command: str, stdout: str, stderr: str) -> str:
    """生成短 log_id（内容 hash + 时间，便于 grep 定位）。"""
    seed = f"{command[:200]}|{len(stdout)}|{len(stderr)}|{time.time_ns()}"
    return hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# 7. 统一入口
# ---------------------------------------------------------------------------

def process_output(
    workspace: str,
    command: str,
    stdout: str,
    stderr: str,
    exit_code: Optional[int],
    elapsed: float,
    kind: str = "shell",
    budget: int = _DEFAULT_BUDGET,
) -> Dict[str, Any]:
    """主入口：全链路处理，返回结构化 dict。

    返回字段：exit_code / stdout / stderr / lines / log_id / hint / dropped / log_path
    """
    stdout, stderr = stdout or "", stderr or ""
    full_out = stdout + ("\n[stderr]\n" + stderr if stderr else "")
    log_id = make_log_id(command, stdout, stderr)
    log_path = write_full_log(workspace, log_id, command, stdout, stderr,
                              exit_code, elapsed, kind)

    # 规范化
    clean_out = normalize(stdout)
    clean_err = normalize(stderr)
    combined = clean_out + ("\n[stderr]\n" + clean_err if clean_err else "")
    total_lines = len(combined.splitlines())

    # P3 集成：harness/rules.json 声明式规则命中的提示（错误签名/命令模式）。
    # 规则文件缺失 → 空列表，零开销；规则引擎不执行任何代码。
    rule_hints: List[str] = []
    try:
        from ..rsi.rules import apply_rule_hints
        rule_hints = apply_rule_hints(workspace, kind, command,
                                      clean_out, clean_err, exit_code)
    except Exception:  # pragma: no cover - 规则引擎故障不影响输出处理
        rule_hints = []

    meta: Dict[str, Any] = {
        "exit_code": exit_code,
        "log_id": log_id,
        "log_path": log_path,
        "lines": {"total": total_lines},
        "hint": "",
        "dropped": False,
        "elapsed": elapsed,
    }

    # 短输出直接返回（不压缩）。阈值同时受 budget 约束：调用方显式调小
    # budget 时（如测试/低预算场景），不能因为固定 5000 阈值绕过压缩。
    no_compress_at = min(_NO_COMPRESS_THRESHOLD, budget)
    if len(combined) <= no_compress_at:
        meta.update({
            "stdout": clean_out,
            "stderr": clean_err,
            "compressed": False,
        })
        meta["hint"] = (
            f"完整输出（{len(combined)} 字 / {total_lines} 行），未压缩。"
            + (f"全量日志 log_id={log_id}（{log_path}）" if log_path else ""))
        if rule_hints:
            meta["hint"] += "；[rules] " + "；".join(rule_hints[:3])
        return meta

    # 分类
    kind_cls = classify_command(command, exit_code)
    genre = classify_genre(combined, kind_cls)
    meta["class"] = kind_cls
    meta["genre"] = genre

    # 类型专用提取。内容特征优先于命令名：code_run 的大 JSON / 数据输出
    # 命令名是 <code_run>（UNKNOWN），必须按内容识别为 DATA 走数据提取器，
    # 否则整段单行 JSON 会被日志提取器丢成空串。
    # allow_template：数据型正文禁止模板折叠（见 fold_duplicates 注释）。
    allow_template = True
    if kind_cls == "DATA" or genre in ("json", "data"):
        body, hint = extract_data(combined, genre, budget)
        allow_template = False
    elif kind_cls == "EFFECT":
        body, hint = extract_effect(clean_out, clean_err, exit_code)
    elif kind_cls == "GIT_DATA":
        # GIT_DATA 优先完整保留；超预算时也按数据型 head/tail
        # （不做日志型激进抽取，避免误删 diff 内容）。
        body, hint = extract_data(combined, genre, budget)
        hint = "git 数据：" + hint
        allow_template = False
    elif kind_cls == "UNKNOWN" and genre == "unknown":
        # 命令未知且内容不像日志（无时间戳/级别/测试/编译特征）：大概率是
        # 脚本打印的数据（表格/列表/数值）。无密集**强错误**信号时按数据型
        # head+tail（表头 + 首尾结果都保留），避免 exit=0 激进压缩只留尾部、
        # 丢掉表头与前半结果；检测到多处强错误锚点（可能被 `|| true` 吞码）
        # 则走日志保守压缩保锚点。用 CRIT_HARD 而非 CRITICAL：数据表的
        # "warn" 状态列不算错误信号。
        crit = sum(1 for ln in combined.splitlines() if CRIT_HARD.search(ln))
        if exit_code == 0 and crit <= 3:
            body, hint = extract_data(combined, genre, budget)
            hint = "内容特征非日志，按数据型处理：" + hint
            allow_template = False
        else:
            body, hint = extract_log(combined, genre, exit_code, budget)
    else:
        body, hint = extract_log(combined, genre, exit_code, budget)

    # 折叠去重（对提取结果再跑一遍）
    if len(body) > budget // 2:
        folded, saved = fold_duplicates(body.splitlines(), template=allow_template)
        if saved > 0:
            body = "\n".join(folded)
            hint += f"；重复/噪声折叠 {saved} 行"

    # 通用兜底：仍超预算 → head/tail/锚点
    if len(body) > budget:
        body, fb_hint = fallback_extract(combined, budget)
        hint += f"；{fb_hint}"

    # 失败时 stderr 保底：若 stderr 的错误锚点没进正文，强制附一段，
    # 避免保守压缩承诺「stderr 全保留」却实际被 head/tail 截掉。
    if exit_code not in (0, None) and clean_err:
        err_lines = clean_err.splitlines()
        critical_idx = [i for i, ln in enumerate(err_lines) if CRITICAL.search(ln)]
        if critical_idx:
            shown = set()
            for i in critical_idx:
                shown.update(range(max(0, i - 1), min(len(err_lines), i + 2)))
            must = "\n".join(err_lines[i] for i in sorted(shown))
            # extract_log 渲染带行号前缀，直接子串匹配会误判「不在正文」而
            # 重复附加；先剥掉行号再比。
            body_plain = re.sub(r"^\s*\d+:\s?", "", body, flags=re.M)
            if must and must[:200] not in body_plain:
                # 附加量受正文剩余空间约束：正文 + 保底块整体仍 ≤ budget，
                # 避免渲染后超过内核 max_tool_chars（6000）触发无语义的
                # 二次 head/tail 腰斩。
                room = budget - len(body) - 40
                if room > 200:
                    body += "\n[stderr 错误锚点·保底]\n" + must[:room]
                    hint += "；失败：stderr 错误锚点已强制保全"

    meta.update({
        "stdout": body,
        "stderr": "",       # 已合并进 stdout 正文
        "compressed": True,
        "dropped": True,
        "hint": hint + (f"；全量日志 log_id={log_id}（{log_path}）" if log_path else ""),
    })
    # 结构化返回的行数统计：total（原始）+ kept（进上下文的），让模型对
    # 「看到了多少」有明确认知。
    meta["lines"]["kept"] = len(body.splitlines())
    # P3：rules.json 命中的声明式提示（压缩路径同样追加）
    if rule_hints:
        meta["hint"] += "；[rules] " + "；".join(rule_hints[:3])
    return meta


def render_for_model(meta: Dict[str, Any]) -> str:
    """把结构化结果渲染成进入上下文的文本（带显式省略标记 + 行号 + hint）。

    头部刻意压到 1~2 行短文案：内核的 l1_trim 可能在预算紧张时把结果压到
    600 字符，头部越长正文（错误锚点）被腰斩的风险越大。hint 只留核心策略，
    完整路径用 basename（仍可从 logs/ 下按日期+log_id 找回）。
    """
    exit_code = meta.get("exit_code")
    lines = meta.get("lines", {}).get("total", 0)
    log_id = meta.get("log_id", "")
    body = meta.get("stdout", "") or "(no output)"
    stderr = meta.get("stderr", "")
    if stderr and not meta.get("compressed"):
        body = body + "\n[stderr]\n" + stderr

    # 极简头部（一行）：状态 + 耗时 + 规模 + 回查 id
    elapsed = meta.get("elapsed")
    head = (f"[out] exit={exit_code}"
            + (f" {elapsed:.1f}s" if isinstance(elapsed, (int, float)) else "")
            + f" {lines}L id={log_id}"
            + (" 已压缩" if meta.get("compressed") else "") + "\n")

    # hint 只保留策略短语，去掉长路径（basename 已足够定位）
    hint = meta.get("hint", "")
    if hint:
        hint = re.sub(r"（[^）]*/([^/]+)）", r"（\1）", hint)   # 路径→文件名
        hint = hint[:120]                                        # 硬上限
        head += f"[hint] {hint}\n"
    return head + body + "\n[end]"


def render_error(meta: Dict[str, Any]) -> str:
    """失败时的 error 字段（给内核回灌用），区分真实退出码/超时/取消/信号。

    被信号杀死（-9 SIGKILL 等）必须显式告知：模型容易把「killed/OOM」
    误判成代码逻辑错误，反复重试同一条命令。
    """
    code = meta.get("exit_code")
    if code == -1:
        label = "命令超时（timeout/killed，非代码逻辑错误）"
    elif code == -2:
        label = "用户取消（killed）"
    elif isinstance(code, int) and code < 0:
        sig = _SIGNAL_NAMES.get(-code, f"signal {-code}")
        label = f"进程被信号终止（{sig}，可能 OOM/killed，非代码逻辑错误）"
    else:
        label = f"Exit code {code}"
    return f"{label}（log_id={meta.get('log_id')}，详情见输出）"
