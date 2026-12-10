"""OpenAI-compatible streaming chat client.

Supports:
- listing models (GET /v1/models)
- streaming chat completions with tool_calls and reasoning_content (deepseek-style)
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional

import httpx

# ---------------------------------------------------------------------------
# 瞬时失败重试（HTTP 路径）
#
# 本地后端在内核里已有 retry/retry_tool/retry_summary 事件，网络路径原先只要
# 撞上 429/5xx/断流就把整轮判成 ERROR 退出——用户看到的是一句难懂的报错，
# 而这类失败重发一次就好。这里补上对等能力：
#   * 仅在**还没向下游 yield 过任何事件**时重试（拼两段输出比失败更糟）；
#   * 429/5xx/网关类状态码与传输层错误可重试，4xx 一律不重试（请求本身错）；
#   * 尊重 Retry-After，指数退避 + 抖动，避免多客户端同相撞限流；
#   * 退避期间轮询取消探针，用户点「终止对话」立即放弃。
# ---------------------------------------------------------------------------
_MAX_STREAM_RETRIES = 3
_RETRY_BASE_DELAY = 1.0
_RETRY_MAX_DELAY = 30.0
_RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


def _strip_raw_content(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """剥掉双视图历史的第二视图（raw_content）后再发往远端。

    ``raw_content`` 只服务本地 MLX 后端（用它重建 KV 前缀）。远端 API 不认识
    这个键：严格实现会 400，宽松实现也会白烧一份 token（raw 通常比正文长）。
    绝大多数历史本来就没有该字段 → 原样返回，零拷贝开销。
    """
    if not any(isinstance(m, dict) and "raw_content" in m for m in messages):
        return messages
    return [
        {k: v for k, v in m.items() if k != "raw_content"} if isinstance(m, dict) else m
        for m in messages
    ]


@dataclass
class StreamEvent:
    """A single parsed streaming event.

    type:
        "content"   - a delta of the visible assistant reply (content field)
        "reasoning" - a delta of the model's reasoning (reasoning_content field)
        "done"      - emitted once at the end; carries accumulated tool_calls + usage
    """

    type: str
    content: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    usage: Dict[str, int] = field(default_factory=dict)
    # 模型**原始输出**（含 think 标签与工具调用 XML），只在 done 事件携带。
    # 仅本地 MLX 后端填它：后端要用它把历史 assistant 消息重建回「生成时的
    # 逐 token 序列」，跨轮 KV 缓存的前缀才对得上（见 local/llm.py）。
    # HTTP 后端恒为 ""，历史沿用旧形状（只有 content），零影响。
    raw_content: str = ""
    # 服务端没有发出 [DONE] 就关闭流：内容可能被截断，内核据此重试/提示。
    truncated: bool = False


class LLMError(RuntimeError):
    """LLM 调用失败。

    ``status``    HTTP 状态码（非 HTTP 失败为 None）
    ``retryable`` 是否属于「重发一次可能成功」的瞬时失败
    ``retry_after`` 服务端 Retry-After（秒），仅可重试时有意义
    ``retried``  客户端内部已经退避重试过几次（调用方据此避免叠加第二层重试）
    """

    def __init__(self, message: str, *, status: Optional[int] = None,
                 retryable: bool = False, retry_after: Optional[float] = None,
                 retried: int = 0):
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after
        self.retried = retried


def _parse_retry_after(value: Optional[str]) -> Optional[float]:
    """解析 Retry-After 的「秒数」形式；HTTP-date 形式不解析（退避兜底）。"""
    if not value:
        return None
    try:
        return max(0.0, float(str(value).strip()))
    except (TypeError, ValueError):
        return None


def _retry_delay(attempt: int, retry_after: Optional[float] = None) -> float:
    """第 ``attempt`` 次重试前应等待的秒数（1-based）。"""
    if retry_after is not None:
        return min(retry_after, _RETRY_MAX_DELAY)
    delay = _RETRY_BASE_DELAY * (2 ** (attempt - 1))
    # 抖动：多个客户端同时撞 429 时，避免同相重试把服务端再打一次。
    return min(delay * (0.75 + 0.5 * random.random()), _RETRY_MAX_DELAY)


def _tool_call_index(tc: Dict[str, Any], state: List[int]) -> int:
    """归一化 tool_call 的 ``index`` 为 int。

    少数兼容服务把 index 发成字符串（或并发多工具时省略）。原样当 key 会让
    两个后果二选一：同一次回复的多个 tool_call 因 key 不同而被合并进同一
    slot，或末尾 ``sorted(tool_acc)`` 抛 ``TypeError: '<' not supported
    between instances of 'str' and 'int'``。统一转 int，转不了按 0 归并。

    省略 index 时（``state`` = [next_seq, last_slot]）：
    * 带 ``id`` 或 ``function.name`` 的 delta 视为**新调用** → 分配递增
      index（旧实现一律归 0，同一 delta 里多个无 index 调用的 arguments
      被拼进同一 slot，产出非法 JSON）；
    * 只有 ``function.arguments`` 的 delta 视为**参数片段** → 归并到上一
      个 slot（连续流式输出的常态）。
    """
    raw = tc.get("index")
    if raw is None or raw == "":
        fn = tc.get("function", {}) or {}
        if tc.get("id") or fn.get("name"):
            idx = state[0]
            state[0] += 1
        else:
            idx = state[1]
        state[1] = idx
        return idx
    try:
        idx = int(raw)
    except (TypeError, ValueError):
        idx = 0
    state[1] = idx
    return idx


class LLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 120.0,
        max_tokens: int = 32768,
        top_p: float = 1.0,
        min_p: float = 0.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.min_p = min_p
        self.top_k = top_k
        self.repetition_penalty = repetition_penalty
        # 退避重试期间轮询的取消探针（UI「终止对话」）。内核在调用前注入；
        # 留空表示不响应取消（单测 / 脚本调用）。
        self.cancel_check: Optional[Callable[[], bool]] = None
        # Use a structured timeout so that streaming reads have a per-chunk
        # deadline.  A plain `timeout=float` applies only to the *whole*
        # request (and, for streaming, once the first byte arrives, an idle
        # server that stalls mid-generation would block `iter_lines()`
        # FOREVER — the "reply stops halfway and never resumes" symptom).
        # `read` here is the max gap between chunks; local models can take
        # tens of seconds on a hard reasoning step, so we use a generous but
        # finite bound to fail fast instead of hanging the UI.
        if isinstance(timeout, httpx.Timeout):
            self._http: httpx.Client = httpx.Client(timeout=timeout)
        else:
            read_timeout = max(timeout, 60.0)
            self._http: httpx.Client = httpx.Client(
                timeout=httpx.Timeout(connect=timeout, read=read_timeout,
                                      write=timeout, pool=timeout)
            )

    # ------------------------------------------------------------------
    # set http (used by tests; also lets the UI inject a configured client)
    # ------------------------------------------------------------------
    def _set_http(self, client: Any) -> None:  # pragma: no cover - test helper
        self._http = client

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    # ------------------------------------------------------------------
    # list models
    # ------------------------------------------------------------------
    def list_models(self) -> List[str]:
        url = f"{self.base_url}/models"
        resp = self._http.get(url, headers=self._headers())
        try:
            if resp.status_code >= 400:
                raise LLMError(f"list_models failed: HTTP {resp.status_code} {resp.text[:200]}")
            data = resp.json()
        finally:
            resp.close()
        items = data.get("data", []) if isinstance(data, dict) else data
        ids = [it["id"] for it in items if isinstance(it, dict) and it.get("id")]
        return sorted(ids)

    # ------------------------------------------------------------------
    # chat (streaming)
    # ------------------------------------------------------------------
    def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.7,
        # 与 LocalLLMClient.chat_stream 同接口：网络后端 KV 缓存在服务端，
        # 本参数仅占位兼容，不影响行为。
        kv_group: str = "main",
        # 以下两个参数与 LocalLLMClient 同签名：HTTP 路径的 enable_thinking
        # 仅占位（思考开关由服务端模型决定），max_tokens 覆盖实例默认值。
        enable_thinking: Optional[bool] = None,
        max_tokens: Optional[int] = None,
    ) -> Iterator[StreamEvent]:
        url = f"{self.base_url}/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": _strip_raw_content(messages),
            "temperature": temperature,
            "max_tokens": (int(max_tokens) if max_tokens is not None
                           else self.max_tokens),
            "top_p": self.top_p,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.min_p > 0:
            payload["min_p"] = self.min_p
        if self.top_k > 0:
            payload["top_k"] = self.top_k
        if self.repetition_penalty != 1.0:
            payload["repetition_penalty"] = self.repetition_penalty
        if tools:
            payload["tools"] = tools

        attempt = 0

        while True:
            # 每次重试都是一次全新的请求：累加器必须归零，否则上一轮的半截
            # tool_call / usage 会污染重试结果。
            tool_acc: Dict[int, Dict[str, Any]] = {}
            final_usage: Dict[str, int] = {}
            # 无 index 兼容路径的状态：[next_seq, last_slot]，见 _tool_call_index
            _tc_state: List[int] = [0, 0]
            # 一旦向下游 yield 过事件就不能重试：重发会把两段输出拼在一起。
            emitted = False
            done_received = False
            try:
                with self._http.stream("POST", url, headers=self._headers(),
                                       content=json.dumps(payload)) as resp:
                    if resp.status_code >= 400:
                        try:
                            body = resp.read().decode("utf-8", errors="replace")
                        except Exception:
                            body = ""
                        status = resp.status_code
                        raise LLMError(
                            f"chat_stream failed: HTTP {status} {body[:300]}",
                            status=status,
                            retryable=status in _RETRYABLE_STATUS,
                            retry_after=_parse_retry_after(
                                resp.headers.get("Retry-After")),
                            retried=attempt)

                    for raw in resp.iter_lines():
                        if not raw:
                            continue
                        line = (raw.decode("utf-8", errors="replace")
                                if isinstance(raw, (bytes, bytearray)) else raw)
                        if not line.startswith("data:"):
                            continue
                        data = line[len("data:"):].strip()
                        if data == "[DONE]":
                            done_received = True
                            break
                        try:
                            obj = json.loads(data)
                        except json.JSONDecodeError:
                            continue

                        if obj.get("usage"):
                            final_usage = obj["usage"]

                        choices = obj.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        delta = choice.get("delta", {}) or {}

                        rc = delta.get("reasoning_content")
                        if rc:
                            emitted = True
                            yield StreamEvent("reasoning", content=rc)

                        ct = delta.get("content")
                        if ct:
                            emitted = True
                            yield StreamEvent("content", content=ct)

                        for tc in delta.get("tool_calls", []) or []:
                            idx = _tool_call_index(tc, _tc_state)
                            slot = tool_acc.setdefault(
                                idx, {"id": "", "type": "function",
                                      "function": {"name": "", "arguments": ""}})
                            if tc.get("id"):
                                slot["id"] = tc["id"]
                            if tc.get("type"):
                                slot["type"] = tc["type"]
                            fn = tc.get("function", {}) or {}
                            if fn.get("name"):
                                slot["function"]["name"] += fn["name"]
                            if fn.get("arguments"):
                                slot["function"]["arguments"] += fn["arguments"]
                break
            except httpx.HTTPError as e:
                # 网络中断（ReadTimeout / ConnectError / RemoteProtocolError）在
                # iter_lines 中途抛出的是 httpx.* 而不是 LLMError——调用方只捕
                # LLMError 时会漏判真实断网，错误冒泡成难懂的原始异常。统一归一，
                # 保留原文。传输层失败一律视为瞬时（可重试）。
                err = LLMError(f"chat_stream 网络错误: {type(e).__name__}: {e}",
                               retryable=True, retried=attempt)
                if (emitted or attempt >= _MAX_STREAM_RETRIES
                        or not self._sleep_before_retry(attempt + 1)):
                    raise err from e
                attempt += 1
            except LLMError as e:
                if (emitted or not e.retryable
                        or attempt >= _MAX_STREAM_RETRIES
                        or not self._sleep_before_retry(attempt + 1, e.retry_after)):
                    raise
                attempt += 1

        # sorted() 要求 key 可比：_tool_call_index 已保证全为 int。
        yield StreamEvent("done",
                          tool_calls=[tool_acc[k] for k in sorted(tool_acc)],
                          usage=final_usage,
                          truncated=not done_received)

    def _sleep_before_retry(self, attempt: int,
                            retry_after: Optional[float] = None) -> bool:
        """退避等待；返回 False 表示期间被取消，应放弃重试。"""
        delay = _retry_delay(attempt, retry_after)
        check = self.cancel_check
        deadline = time.monotonic() + delay
        while True:
            if callable(check) and check():
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return True
            time.sleep(min(0.1, remaining))

    # ------------------------------------------------------------------
    def close(self) -> None:
        try:
            self._http.close()
        except Exception:
            pass


class FallbackLLM:
    """主模型可重试失败时自动切换一次备用模型的包装器。

    切换条件必须同时满足：
      * 异常是 ``LLMError`` 且 ``retryable=True``（429/5xx/断流）；
      * **尚未向下游 yield 过任何事件**——已经输出半段内容再切换会把两段
        输出拼在一起，用户看到的是错乱回答，因此宁可抛错。

    除此之外的所有属性/方法都透传给主客户端（``__getattr__``），对内核与
    UI 来说它和普通 client 没有区别。``cancel_check`` 用属性转发到两个
    客户端，保证「终止对话」在备用模型上同样生效。
    """

    def __init__(self, primary: Any, fallback: Any,
                 on_switch: Optional[Callable[[str], None]] = None):
        self.primary = primary
        self.fallback = fallback
        self.on_switch = on_switch

    def __getattr__(self, name: str) -> Any:
        # primary/fallback/on_switch 是实例属性；这里只处理未定义的其余属性。
        if name in ("primary", "fallback", "on_switch"):
            raise AttributeError(name)
        return getattr(self.primary, name)

    @property
    def cancel_check(self) -> Optional[Callable[[], bool]]:
        return getattr(self.primary, "cancel_check", None)

    @cancel_check.setter
    def cancel_check(self, fn: Optional[Callable[[], bool]]) -> None:
        for client in (self.primary, self.fallback):
            try:
                client.cancel_check = fn
            except Exception:
                pass

    def chat_stream(self, *args: Any, **kwargs: Any) -> Iterator[StreamEvent]:
        emitted = False
        reason = "retryable_error"
        try:
            for ev in self.primary.chat_stream(*args, **kwargs):
                emitted = True
                yield ev
            return
        except LLMError as e:
            # 已经输出过内容 / 非瞬时失败：不能切换，原样上抛。
            if emitted or not e.retryable:
                raise
            reason = str(getattr(e, "status", "") or "retryable_error")
        if callable(self.on_switch):
            try:
                self.on_switch(reason)
            except Exception:
                pass
        yield from self.fallback.chat_stream(*args, **kwargs)

    def close(self) -> None:
        """关闭两个客户端；主客户端重复 close 是幂等的。"""
        for client in (self.primary, self.fallback):
            try:
                client.close()
            except Exception:
                pass
