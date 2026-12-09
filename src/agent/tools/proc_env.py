"""工具子进程的环境变量脱敏。

`code_run` / `shell_run` 执行的命令继承整个进程环境；一旦模型被网页/文档内容
注入，`env` / `os.environ` 就能把主机上的 API key、token 原样打印或外发。
这里给子进程一份「去掉密钥类变量」的环境。

限制（必须知道）：
- 只覆盖**子进程**。code_run 的普通模式在进程内执行，用户代码仍能读到
  `os.environ`；需要强隔离时用 isolated=true（本模块同样作用于其子进程）。
- 按变量名启发式过滤，可能误伤（如 `SSH_AUTH_SOCK` 也会被剔除）。需要
  透传时把 `config.scrub_tool_env` 设为 False。
"""
from __future__ import annotations

import os
import re
from typing import Dict

# 名称命中即剔除：常见密钥/凭据/会话变量。
_SENSITIVE = re.compile(
    r"(API_?KEY|ACCESS_?KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL|"
    r"PRIVATE_?KEY|COOKIE|SESSION|AUTH)",
    re.IGNORECASE,
)
# 沙箱/IDE 中继变量本身带 SESSION/AUTH 字样，剔除后 shell_run 的 broker
# 策略检查会失败。这里必须是**精确键名白名单**，不能用前缀匹配，否则
# CODEBUDDY_API_KEY / SANDBOX_TOKEN 之类凭据会绕过脱敏。
_INFRA_ALLOW = frozenset({
    "CODEBUDDY_SANDBOX_BROKER_SESSION_ID",
    "CODEBUDDY_SANDBOX_FILE_TOKEN_OPERATION_COMMAND",
    "CODEBUDDY_SESSION_ID",
    "CODEBUDDY_IDE_SESSION",
    "SANDBOX_IPC_TRACE_SESSION",
    "CLAUDE_SESSION_ID",
    "SSH_AUTH_SOCK",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy",
})


def tool_env(base: Dict[str, str] | None = None) -> Dict[str, str]:
    """返回给工具子进程用的环境变量（剔除密钥类键，仅保留必要中继变量）。"""
    src = os.environ if base is None else base
    out: Dict[str, str] = {}
    for key, value in src.items():
        k = str(key)
        if k in _INFRA_ALLOW:
            out[k] = value
        elif not _SENSITIVE.search(k):
            out[k] = value
    return out
