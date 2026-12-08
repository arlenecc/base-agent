"""本地 LLM 后端：MLX / ONNX / GGUF。

对外暴露的 ``LocalLLMClient`` 与 ``llm_client.LLMClient`` **同接口**：
``chat_stream(messages, tools, temperature) -> Iterator[StreamEvent]`` +
``close()``。内核（kernel/loop.py）与 Agent 只依赖这个鸭子类型，因此主模型
可以在「网络 API」与「应用内本地加载」之间切换而不改任何调用方。

三种后端：
    mlx   — mlx-lm：``load`` + ``stream_generate``，采样参数走
             ``make_sampler`` / ``make_logits_processors``。
    gguf  — llama-cpp-python：``create_chat_completion(stream=True)``，
             返回的就是 OpenAI 兼容 chunk，转换成本模块的 StreamEvent。
    onnx — onnxruntime 直接跑导出的 decoder（带 KV cache），采样用 numpy
            自己实现（temperature / top_p / top_k / repetition penalty）。
"""
from __future__ import annotations

import json
import logging
import hashlib
import os
import re
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

logger = logging.getLogger(__name__)

# StreamEvent 数据类与 LLMClient 同源，保证内核解析一致。
from ..llm_client import StreamEvent  # noqa: E402


def _stable_hash(obj: Any) -> bytes:
    """把 messages/tools 等结构压成稳定指纹（用于 prompt 渲染缓存）。"""
    try:
        raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)
    except Exception:
        raw = repr(obj)
    return hashlib.sha1(raw.encode("utf-8", "ignore")).digest()


def _kv_diag(group, cached, prompt, reuse, suffix, ttft, total,
             common, thread_mismatch, first_cached, first_prompt,
             div_cached, div_prompt):
    """诊断：每轮 KV 复用情况写到 /tmp/base-agent-kv.log，排查「时快时慢」。

    UI 日志桥接的 Filter 只放行 RAG 模块，且 root 级别是 WARNING，故 KV 行
    到不了界面/主日志。单独落盘，事后可直接读取各轮复用与首字延迟。
    """
    try:
        import datetime as _dt
        with open(os.path.join("/tmp", "base-agent-kv.log"), "a",
                  encoding="utf-8") as _f:
            _f.write(
                "%s group=%-4s cached=%d prompt=%d reuse=%d suffix=%d "
                "common=%d thread_mismatch=%s ttft=%.2fs total=%.2fs\n"
                "    cached[0:16]=%r\n    prompt[0:16]=%r\n"
                "    >>> fork@%d cached:~%r\n    >>> fork@%d prompt:~%r\n" % (
                    _dt.datetime.now().strftime("%H:%M:%S"), group, cached,
                    prompt, reuse, suffix, common, thread_mismatch, ttft,
                    total, first_cached, first_prompt, common, div_cached,
                    common, div_prompt))
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 工具调用解析：把模型输出的文本转成 OpenAI 风格 tool_calls
# ---------------------------------------------------------------------------

_TOOL_CALL_BLOCK_RE = re.compile(
    r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE
)
# Qwen XML: <function=name><parameter=k>v</parameter>...</function>
_QWEEN_FUNC_RE = re.compile(
    r"<function=([^>]+)>(.*?)</function>", re.DOTALL | re.IGNORECASE
)
_QWEEN_PARAM_RE = re.compile(
    r"<parameter=([^>]+)>(.*?)</parameter>", re.DOTALL | re.IGNORECASE
)
# 非 Qwen 写法：<function name="tool">...</function>
_FUNC_NAME_ATTR_RE = re.compile(
    r"<function\s+name=[\"']?([^\"'\s>]+)[\"']?\s*>(.*?)</function>",
    re.DOTALL | re.IGNORECASE,
)


def _escape_control_chars_in_strings(text: str) -> str:
    """把 JSON 字符串字面量里的裸换行/制表符转义。

    本地小模型写多行 file content 时经常直接输出真实换行（非法 JSON），
    json.loads 失败后整个工具调用被丢弃——表现为「只输出了调用工具但没执行」。
    """
    out = []
    in_str = False
    escaped = False
    for ch in text:
        if in_str:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == "\\":
                out.append(ch)
                escaped = True
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
        else:
            if ch == '"':
                in_str = True
            out.append(ch)
    return "".join(out)


def _strip_trailing_commas(text: str) -> str:
    """去掉 JSON 对象/数组的尾逗号（只处理字符串外的逗号，不碰内容）。"""
    out = []
    in_str = False
    escaped = False
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
                out.append(ch)
            elif ch == ",":
                j = i + 1
                while j < n and text[j] in " \t\r\n":
                    j += 1
                if not (j < n and text[j] in "}]"):
                    out.append(ch)     # 不是尾逗号才保留
            else:
                out.append(ch)
        i += 1
    return "".join(out)


def _iter_json_values(text: str, limit: int = 200):
    """从夹杂自然语言的文本里依次提取 JSON 值（对象/数组）。

    裸 JSON 常被模型包在解释文字里（"好的，调用如下：{...} 请稍等"）。旧
    ``_JSON_CALL_RE`` 用 ``[^{}]*`` 匹配，arguments 里再嵌套对象就截断成非法
    JSON，调用被整体丢弃——表现为「只输出了调用工具但没执行」。这里改用
    ``raw_decode`` 从每个 ``{``/``[`` 起点尝试，支持任意嵌套与前后噪声。
    """
    repaired = _strip_trailing_commas(_escape_control_chars_in_strings(text))
    dec = json.JSONDecoder()
    i, n = 0, len(repaired)
    attempts = 0
    while i < n and attempts < limit:
        j = min((k for k in (repaired.find("{", i), repaired.find("[", i))
                 if k >= 0), default=-1)
        if j < 0:
            return
        attempts += 1
        try:
            obj, end = dec.raw_decode(repaired, j)
        except json.JSONDecodeError:
            i = j + 1
            continue
        yield obj
        i = end


def _loads_json_tolerant(text: str):
    """json.loads 的容错版：代码围栏、控制字符、尾逗号、前后噪声、Python 字面量。"""
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    repaired = _strip_trailing_commas(_escape_control_chars_in_strings(s))
    try:
        return json.loads(repaired)
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    # 前后夹杂解释文字 / 围栏里有额外行：取第一个完整 JSON 值。
    for obj in _iter_json_values(repaired):
        return obj
    # 少数本地模型直接输出 Python dict repr（单引号）。
    import ast
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError) as e:
        raise ValueError(str(e)) from e

# 残留的孤立 think 标签字面量（模型偶发不配对输出）——从正文里剔除。
# 兼容长写法 <thinking>/</thinking>（部分模型/模板使用）；只认短写法会
# 让长写法整段漏过拆分、被当成正文文本渲染成「空思考块」。
_STRAY_THINK_RE = re.compile(r"</?think(?:ing)?>")


def _new_tool_call_id(n: int) -> str:
    return f"local_call_{n}"


def _registered_tool_names(tools: Any) -> List[str]:
    """从 OpenAI 风格 tools schema 取出工具名。

    供「标签名即工具名」的文本调用识别使用；传 None/畸形数据时返回空列表，
    不抛异常（工具 schema 来自内核，可能含非标准条目）。
    """
    names: List[str] = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            names.append(str(fn["name"]))
        elif t.get("name"):
            names.append(str(t["name"]))
    return names


# ---------------------------------------------------------------------------
# 双视图历史：raw_content → 忠实于生成的 prompt 序列
# ---------------------------------------------------------------------------

# assistant 轮次在 ChatML 里的起始标记。模板在它之后预置 think 片段
# （enable_thinking=True 时 "<think>\n"，False 时空 think 块）。
_ASSISTANT_MARK = "<|im_start|>assistant\n"

# 跨轮 KV 缓存的 token 上限。缓存随会话线性增长（每层每 token 都要留 KV），
# 超过就整体重建，避免长会话把内存吃穿。
_KV_MAX_TOKENS = 32768


# KV 前缀复用适用的调用组：
#   * "main"：主对话（跨轮复用 system+历史，避免每句全量预填充）；
#   * "kg"  ：构建期抽取等**稳定前缀批量任务**（同一任务里 system+任务说明
#             不变，只有切片正文变化）——每次只 prefill 变化的正文段。
#             只用于辅助模型实例（BuildKGWorker 临时构建、结束即 close），
#             与主对话不是同一个 LocalLLMClient，绝不共享/覆盖主缓存。
#   * "aux" ：一次性辅助调用（关键词/摘要等 prompt 每轮都变），不持久化。
_PERSIST_KV_GROUPS = ("main", "kg")


def _persist_kv_group(kv_group: str) -> bool:
    return kv_group in _PERSIST_KV_GROUPS


def _kv_reuse_enabled(kv_group: str, kv_reuse: bool) -> bool:
    """该次调用是否启用持久 KV 复用。

    ``kg``（构建期抽取）是**任务内的稳定前缀复用**，与对话的「跨轮复用」
    两回事：辅助模型默认关闭 kv_reuse（aux_local_llm_kv_reuse=False），但抽取
    每片仍必须只 prefill 正文段，因此 kg 不受该开关约束。
    """
    return _persist_kv_group(kv_group) and (bool(kv_reuse) or kv_group == "kg")


def _assistant_prompt_prefix(prompt: str) -> str:
    """取模板在最后一个 assistant 起始标记后预置的片段。

    这段属于「生成序列」的头部：生成时它就在 prompt 里（不是模型吐出来的），
    所以重建历史时必须一并带上，否则前缀会差这几个 token 而对不上。
    """
    idx = prompt.rfind(_ASSISTANT_MARK)
    if idx < 0:
        return ""
    return prompt[idx + len(_ASSISTANT_MARK):]


def _tool_call_arguments_to_mapping(
        tool_calls: Any) -> Optional[List[Dict[str, Any]]]:
    """把 OpenAI 风格的 ``arguments`` JSON 字符串转成模板需要的 mapping。

    Qwen 系 chat template 用 ``tool_call.arguments|items`` 逐个渲染参数；
    session 历史按 OpenAI 规范把 arguments 存成 JSON 字符串，直接渲染会抛
    ``Can only get item pairs from a mapping``。仅本地模板需要这个转换，
    HTTP 请求仍保留字符串。解析失败时保持原样，不当场改变既有行为。
    """
    if not isinstance(tool_calls, list):
        return None
    out: List[Dict[str, Any]] = []
    changed = False
    for tc in tool_calls:
        if not isinstance(tc, dict):
            out.append(tc)
            continue
        fn = tc.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
            try:
                parsed = json.loads(fn["arguments"])
            except (TypeError, ValueError):
                parsed = None
            if isinstance(parsed, dict):
                tc = dict(tc)
                fn = dict(fn)
                fn["arguments"] = parsed
                tc["function"] = fn
                changed = True
        out.append(tc)
    return out if changed else None


def _rebuild_raw_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """把带 ``raw_content`` 的 assistant 消息重建为「忠实于生成」的形状。

    Qwen 模板有个暗门：``message.reasoning_content`` 是**字符串**时跳过自动
    拆分（否则它会把 content 里的 ``<think>…</think>`` 摘走）；而历史 assistant
    分支直出 content。于是把 raw 放进 content、再塞一个字符串 reasoning_content，
    模板就会原样吐出 raw——含 think 标签与工具调用 XML，与生成时的 token 序列
    逐 token 一致（真实 tokenizer 实测 2600/2600 对齐）。

    带 raw_content 的 assistant 必须**摘掉**结构化 ``tool_calls``：原始工具调用
    XML 已在 raw 里，模板再按 tool_calls 渲一遍会重复，且 arguments 是 JSON
    字符串时会触发 Jinja ``items`` 过滤器的 TypeError。没有 raw_content 的消息
    （HTTP 后端历史、user/tool 消息）仍原样返回，只把 tool_calls.arguments
    从 JSON 字符串转成 mapping 以适配本地模板。
    """
    if not messages:
        return messages
    out: List[Dict[str, Any]] = []
    changed = False
    for m in messages:
        raw = m.get("raw_content") if isinstance(m, dict) else None
        if (isinstance(m, dict) and m.get("role") == "assistant"
                and isinstance(raw, str) and raw):
            nm = dict(m)
            nm["content"] = raw
            nm["reasoning_content"] = ""
            nm.pop("raw_content", None)
            nm.pop("tool_calls", None)
            out.append(nm)
            changed = True
        else:
            normalized = (
                _tool_call_arguments_to_mapping(m.get("tool_calls"))
                if isinstance(m, dict) else None)
            if normalized is not None:
                nm = dict(m)
                nm["tool_calls"] = normalized
                out.append(nm)
                changed = True
            else:
                out.append(m)
    return out if changed else messages


def parse_tool_calls(text: str,
                     known_tool_names: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """从模型输出里抽取工具调用，返回 OpenAI 风格的 tool_calls 列表。

    支持四种常见格式：
      1. Qwen XML   ``<tool_call><function=name><parameter=k>v</parameter></function></tool_call>``
      2. Hermes JSON ``<tool_call>{"name":...,"arguments":{...}}</tool_call>``
      3. 裸 JSON     ``{"name":...,"arguments":{...}}`` 或 ``[{...}]``
      4. 「标签名即工具名」 ``<update_plan>{"op":"create",...}</update_plan>``
         —— 仅当调用方显式传入 ``known_tool_names``（已注册工具名）时启用，
         且只在上述三种都没解析出结果时才尝试。默认 None 时行为与旧版完全
         一致，对其它模型/后端零影响。
    """
    calls: List[Dict[str, Any]] = []
    seen_xml = False

    def _append_obj(obj: Any, explicit: bool = True) -> None:
        """收录工具调用对象。

        ``explicit=False`` 用于**裸 JSON 扫描**：文本里任何 JSON 都可能只是
        示例数据（如 {"name": "Alice"}），必须同时出现 arguments/args/
        parameters 才算调用，避免把普通答案误派发成工具调用。
        """
        items = obj if isinstance(obj, list) else [obj]
        for item in items:
            if not isinstance(item, dict):
                continue
            # {"tool_calls": [...]}（OpenAI 响应形状）
            nested = item.get("tool_calls")
            if isinstance(nested, list):
                _append_obj(nested, explicit=explicit)
                continue
            fn = item.get("function")
            if isinstance(fn, dict) and (fn.get("name") or fn.get("tool")):
                # {"function": {"name":..., "arguments":...}}（OpenAI 消息形状）
                item = {"name": fn.get("name") or fn.get("tool"),
                        "arguments": fn.get("arguments", fn.get("args", {}))}
            elif isinstance(fn, str) and fn.strip():
                # {"function": "file_tools", "parameters": {...}}
                item = {"name": fn,
                        "arguments": item.get("parameters",
                                             item.get("arguments", {}))}
            name = item.get("name") or item.get("tool")
            if not name:
                continue
            if not explicit and not any(
                    k in item for k in ("arguments", "args", "parameters")):
                continue
            calls.append(_dict_to_tool_call(item, len(calls)))

    def _append_func(name: str, body: str) -> None:
        args: Dict[str, Any] = {}
        for pk, pv in _QWEEN_PARAM_RE.findall(body):
            args[pk.strip()] = pv.strip()
        if not args:
            # <function=name>{json}</function>（非 parameter 子标签）也要认
            try:
                parsed = _loads_json_tolerant(body)
                if isinstance(parsed, dict):
                    args = parsed
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
        calls.append({
            "id": _new_tool_call_id(len(calls)),
            "type": "function",
            "function": {"name": name.strip(),
                         "arguments": json.dumps(args, ensure_ascii=False)},
        })

    # 1) Qwen XML（<tool_call> 包裹）+ 裸 <function=...>
    for block in _TOOL_CALL_BLOCK_RE.findall(text):
        for fn_name, fn_body in _QWEEN_FUNC_RE.findall(block):
            _append_func(fn_name, fn_body)
            seen_xml = True
        for fn_name, fn_body in _FUNC_NAME_ATTR_RE.findall(block):
            _append_func(fn_name, fn_body)
            seen_xml = True
    if not seen_xml:
        # 模型漏了 <tool_call> 包裹，只输出 <function=name>...</function>
        for fn_name, fn_body in _QWEEN_FUNC_RE.findall(text):
            _append_func(fn_name, fn_body)
            seen_xml = True
        for fn_name, fn_body in _FUNC_NAME_ATTR_RE.findall(text):
            _append_func(fn_name, fn_body)
            seen_xml = True

    # 2) Hermes JSON 嵌在 <tool_call> 里（容错：代码围栏/裸换行/尾逗号）
    for block in _TOOL_CALL_BLOCK_RE.findall(text):
        if seen_xml and _QWEEN_FUNC_RE.search(block):
            continue
        try:
            _append_obj(_loads_json_tolerant(block))
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    # 2b) 未闭合的 <tool_call>（模型被 max_tokens 截断 / 漏闭合）：从最后一个
    #     开始标签解析到文本末尾。旧实现只认闭合标签，内容被 _ToolCallSplitter
    #     抑制后 parse 也为空 → 内核按空回复重试 3 次退出。
    if not calls:
        lower = text.lower()
        idx = lower.rfind("<tool_call>")
        if idx >= 0:
            tail = text[idx + len("<tool_call>"):]
            tail = re.sub(r"</tool_call>\s*$", "", tail, flags=re.IGNORECASE)
            for fn_name, fn_body in _QWEEN_FUNC_RE.findall(tail):
                _append_func(fn_name, fn_body)
            if not calls:
                try:
                    _append_obj(_loads_json_tolerant(tail))
                except (json.JSONDecodeError, TypeError, ValueError):
                    pass

    # 3) 裸 JSON（不在任何 <tool_call> 标签内也要抓）
    #    整段扫描 JSON 值而不是正则截取：arguments 里嵌套对象/多行内容时
    #    ```{...}``` 与自然语言包裹都不会再截断。
    if not calls:
        for obj in _iter_json_values(text):
            _append_obj(obj, explicit=False)

    # 4) 「标签名即工具名」文本块。本地小模型没走标准 function-call 协议时，
    #    常把调用写成 <update_plan>{...}</update_plan>（无 <tool_call> 包裹、
    #    JSON 里也没有 "name"）——上面三种都抓不到，工具不会执行，计划面板
    #    因此永远不刷新。这里按**已注册工具名**白名单精确匹配，避免把任意
    #    XML 文本误判成工具调用；标签名必须匹配才解析，且 JSON 必须是对象。
    if not calls and known_tool_names:
        for name in known_tool_names:
            if not name or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                continue
            block_re = re.compile(
                r"<\s*" + re.escape(name) + r"\s*>(.*?)<\s*/\s*"
                + re.escape(name) + r"\s*>",
                re.DOTALL | re.IGNORECASE)
            for m in block_re.finditer(text):
                body = m.group(1).strip()
                if not body.startswith("{"):
                    continue
                try:
                    obj = _loads_json_tolerant(body)
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
                if isinstance(obj, dict):
                    _append_obj({"name": name, "arguments": obj})

    # 去重：同一调用可能同时命中「块内 XML」「裸 XML」「裸 JSON」多条路径。
    unique: List[Dict[str, Any]] = []
    seen: set = set()
    for c in calls:
        fn = c.get("function") or {}
        key = (fn.get("name", ""), fn.get("arguments", ""))
        if key in seen:
            continue
        seen.add(key)
        unique.append(c)
    return unique


def _dict_to_tool_call(obj: Any, idx: int) -> Dict[str, Any]:
    """把 {'name':..., 'arguments':...} 规整成 OpenAI 风格 tool_call 槽位。"""
    name = str(obj.get("name") or obj.get("tool") or "").strip().strip("\"'")
    # 部分模板会写成 functions.file_tools / namespace 形式，注册表只认短名。
    if name.startswith("functions."):
        name = name[len("functions."):]
    raw = obj.get("arguments", obj.get("args", obj.get("parameters", {})))
    if isinstance(raw, str):
        try:
            args = raw if raw.strip().startswith(("{", "[")) else json.dumps(
                {"value": raw}, ensure_ascii=False)
        except Exception:
            args = raw
    else:
        args = json.dumps(raw, ensure_ascii=False)
    return {
        "id": _new_tool_call_id(idx),
        "type": "function",
        "function": {"name": name, "arguments": args},
    }


# ---------------------------------------------------------------------------
# think 标签增量拆分：把流式 delta 分为 reasoning / content
# ---------------------------------------------------------------------------

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
# 同时兼容长写法 <thinking>/</thinking>（部分模型/模板使用）。只认短写法会
# 让长写法整段漏过拆分、被当成正文文本渲染成「空思考块」。
_THINK_OPEN_TAGS = (_THINK_OPEN, "<thinking>")
_THINK_CLOSE_TAGS = (_THINK_CLOSE, "</thinking>")
_TAG_PREFIX_LEN = max(len(t) for t in _THINK_OPEN_TAGS + _THINK_CLOSE_TAGS) - 1


def _find_any_think_tag(buf: str, i: int):
    """从 i 起找最近的 think 开/闭标签，返回 (pos, is_open, tag_len)。

    同时识别短写法 ``<think>``/``</think>`` 与长写法 ``<thinking>``/``</thinking>``。
    没有完整标签返回 (None, False, 0)。
    """
    best = None
    best_open = False
    best_len = 0
    for t in _THINK_OPEN_TAGS:
        p = buf.find(t, i)
        if p != -1 and (best is None or p < best):
            best, best_open, best_len = p, True, len(t)
    for t in _THINK_CLOSE_TAGS:
        p = buf.find(t, i)
        if p != -1 and (best is None or p < best):
            best, best_open, best_len = p, False, len(t)
    return best, best_open, best_len


def _prompt_endswith_think_open(prompt: str) -> bool:
    """生成提示是否以 think 开标签结尾（已被预填进提示，模型从推理正文起步）。

    同时匹配短写法 ``<think>`` 与长写法 ``<thinking>``。
    """
    p = (prompt or "").rstrip()
    return p.endswith(_THINK_OPEN) or p.endswith("<thinking>")


class _ThinkSplitter:
    """增量地把文本流拆成 (kind, segment) 对，处理跨 chunk 的 ``<`` 标签边界。

    流式 delta 可能把标签（``<`` / ``</``）切碎（例如 ``<``、``<t``、``<thi``…）。
    每个 feed 只「安全地」消费到最后一个**不足以构成半截标签**的位置，剩余尾部
    留在 buffer 等下一个 delta——避免把半截标签当 content 发出、也避免漏判边界。
    """

    def __init__(self, start_in_think: bool = False) -> None:
        # Qwen3 系模板在 add_generation_prompt 时把 <think> 预填进生成提示，
        # 模型输出直接以推理正文开始、只含闭合标签——需以「已在 think 内」起步。
        self._in_think = bool(start_in_think)
        self._buf = ""

    def feed(self, delta: str) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        self._buf += delta
        i = 0
        n = len(self._buf)
        while i < n:
            k, is_open, tag_len = _find_any_think_tag(self._buf, i)
            if k is None:
                # 无完整标签：只消费到安全边界，保留可能的半截标签尾部给下次
                safe = n - _TAG_PREFIX_LEN
                if safe <= i:
                    break
                seg = self._buf[i:safe]
                if seg and seg.strip():
                    out.append(("reasoning" if self._in_think else "content", seg))
                i = safe
                break
            # 发出 [i, k)：上一个标签之后到本标签之前的内容。纯空白不发出，
            # 否则孤立/stray 标签之间的空白会被渲染成「空思考块」。
            seg = self._buf[i:k]
            if seg and seg.strip():
                out.append(("reasoning" if self._in_think else "content", seg))
            # 标签方向不符（已在 think 内又遇 <think>，或不在 think 内又遇
            # </think>/</thinking>）视为孤立标签：吃掉且不翻转状态；方向相符
            # 才切换。这样模型偶发的重复/错位 think 标签不会产出空推理段。
            if is_open:
                if not self._in_think:
                    self._in_think = True
            else:
                if self._in_think:
                    self._in_think = False
            i = k + tag_len
            continue
        self._buf = self._buf[i:]
        return out

    def flush(self) -> List[Tuple[str, str]]:
        buf, self._buf = self._buf, ""
        # 末尾残留纯空白不发出，避免冒出空思考块。
        if not buf or not buf.strip():
            return []
        # 末尾半截 think 标签（如 "...推理中<thi"）剥掉，避免乱码；仅当尾部片段
        # 是某已知标签的前缀（且不含 '>'）才判定为半截标签，避免误删正文里的 "<"。
        lt = buf.rfind("<")
        if lt != -1:
            tail = buf[lt:]
            if ">" not in tail and any(
                t.startswith(tail) for t in _THINK_OPEN_TAGS + _THINK_CLOSE_TAGS
            ):
                buf = buf[:lt]
                if not buf or not buf.strip():
                    return []
        # 注：流结束仍在 think 内（模型漏输 </think:6124c78e> 闭合标签）时，整段已作为
        # reasoning 在 feed 中逐段发出，此处缓冲仅余末段残片；是否把漏闭合的内容
        # 当正文回收交给内核 no-tool 路径的兜底处理（见 loop.py），避免这里只回
        # 收残片、反而让 content 非空、掩盖真正的兜底。
        return [("reasoning" if self._in_think else "content", buf)]


# ---------------------------------------------------------------------------
# 工具调用块增量剔除：把正文流里的 <tool_call>…


_TOOL_OPEN = "<" + "tool_call>"
_TOOL_CLOSE = "<" + "/tool_call>"


class _ToolCallSplitter:
    """增量剔除 content 流里的工具调用块（tool_call 标签对内）。"""

    def __init__(self) -> None:
        self._in_tool = False
        self._buf = ""

    def feed(self, delta: str) -> List[str]:
        out: List[str] = []
        self._buf += delta
        i, n = 0, len(self._buf)
        while i < n:
            tag = _TOOL_CLOSE if self._in_tool else _TOOL_OPEN
            if self._buf.startswith(tag, i):
                self._in_tool = not self._in_tool
                i += len(tag)
                continue
            k = self._buf.find(tag, i)
            if k != -1:
                if not self._in_tool:
                    seg = self._buf[i:k]
                    if seg:
                        out.append(seg)
                i = k
                continue
            safe = n - (len(tag) - 1)
            if safe <= i:
                break
            if not self._in_tool:
                seg = self._buf[i:safe]
                if seg:
                    out.append(seg)
            i = safe
            break
        self._buf = self._buf[i:]
        return out

    def flush(self) -> str:
        buf, self._buf = self._buf, ""
        if not buf or self._in_tool:
            return ""
        return buf


class _SummarySpanRouter:
    """识别 content 流里的 summary 协议区间并分流。

    yield ("content", text) —— 非摘要正文 + **完整标签区间**（content 通道
    保留完整 ``<summary>…</summary>`` 给内核 l2_summary / has_summary_tag）；
    yield ("summary", inner) —— 摘要**内文**（另发一份 reasoning 事件，让
    「模型自摘要」显示在思考面板）。
    跨 chunk 的部分标签按「消费到安全边界 + 尾部重扫」处理，任意切分都不会
    错切或泄漏。
    """

    _OPEN = "<summary>"
    _CLOSE = "</summary>"

    def __init__(self) -> None:
        self._inside = False
        self._span_buf = ""      # 跨 feed 累计的完整区间（含标签）
        self._buf = ""

    def feed(self, delta: str):
        self._buf += delta
        i, n = 0, len(self._buf)
        while i < n:
            if self._inside:
                j = self._buf.find(self._CLOSE, i)
                if j >= 0:
                    self._span_buf += self._buf[i:j + len(self._CLOSE)]
                    yield ("summary", self._buf[i:j])
                    yield ("content", self._span_buf)
                    self._span_buf = ""
                    i = j + len(self._CLOSE)
                    self._inside = False
                    continue
                safe = n - (len(self._CLOSE) - 1)
                if safe <= i:
                    break
                self._span_buf += self._buf[i:safe]
                yield ("summary", self._buf[i:safe])    # 内文流式外发
                i = safe
                break
            if self._buf.startswith(self._CLOSE, i):
                i += len(self._CLOSE)
                continue
            j = self._buf.find(self._OPEN, i)
            jc = self._buf.find(self._CLOSE, i)
            if jc != -1 and (j == -1 or jc < j):
                yield ("content", self._buf[i:jc])
                i = jc + len(self._CLOSE)
                continue
            if j != -1:
                yield ("content", self._buf[i:j])
                self._span_buf = self._OPEN
                self._inside = True
                i = j + len(self._OPEN)
                continue
            # 无完整标签：消费到两种标签共用的安全边界，尾部留待重扫
            safe = n - (max(len(self._OPEN), len(self._CLOSE)) - 1)
            if safe <= i:
                break
            yield ("content", self._buf[i:safe])
            i = safe
            break
        self._buf = self._buf[i:]

    def flush(self):
        buf, self._buf = self._buf, ""
        if buf:
            # 回合结束仍未闭合 → 不是协议标签，按正文还给 content 通道
            yield ("content", (self._span_buf + buf) if self._inside else buf)
            self._span_buf = ""


# ---------------------------------------------------------------------------
# 本地 LLM 客户端
# ---------------------------------------------------------------------------


class LocalLLMClient:
    """本地 LLM 客户端（LLMClient 的并行可选项）。

    默认后端 mlx-lm（Apple Silicon 原生）。构造时只存参数，模型懒加载于
    首次 ``chat_stream``（加载 ~GB 级权重不该阻塞 UI 线程）。
    """

    def __init__(
        self,
        path: str,
        backend: str = "mlx",
        max_tokens: int = 32768,
        temperature: float = 0.7,
        top_p: float = 0.95,
        min_p: float = 0.05,
        top_k: int = 20,
        repetition_penalty: float = 1.0,
        dtype: str = "float16",
        enable_thinking: bool = True,
        num_draft_tokens: int = 0,
        prefill_step_size: int = 0,
        kv_reuse: bool = True,
        kv_quant: bool = True,
        flash_attn: bool = True,
        mmproj: str = "",
        tokenizer_path: str = "",
        n_ctx: int = 0,
        n_batch: int = 512,
        n_ubatch: int = 512,
    ):
        # 跨轮 KV / 前缀复用开关（MLX 与 GGUF 都遵守，默认开）。
        # 关闭后每轮整体重建（全量预填充）——用于排查前缀错位导致的乱码，
        # 或在显存/上下文特别紧张时以时间换空间。
        # None 必须当默认值 True：配置被手工写成 null 时 bool(None)=False 会把
        # 复用静默关掉（表现为「每句都慢」）。
        self._kv_reuse = True if kv_reuse is None else bool(kv_reuse)
        # KV cache INT8 量化开关（省显存，质量近乎无损）。None 同样当 True。
        # MLX 仅在模型默认缓存是标准 KV 缓存时生效（线性注意力模型无意义，
        # 自动退回默认）；GGUF 始终生效。
        self._kv_quant = True if kv_quant is None else bool(kv_quant)
        # KV 量化是否真正生效（部分构建/模型不支持时降级为 False，仅作状态记录）。
        self._kv_quant_applied = self._kv_quant
        # Flash attention：默认开（跨设备通用，长上下文/显存受限收益明显；GGUF
        # 上实测 Metal compute buffer -19%）。None 同样按默认 True。
        self._flash_attn = True if flash_attn is None else bool(flash_attn)
        # 实际是否生效：GGUF 加载可能因构建/量化组合不支持而逐级降级；MLX
        # 由 mlx_lm 原生使用融合 SDPA，加载时探测后回填。
        self._flash_attn_applied = self._flash_attn
        # gguf 视觉塔（mmproj）路径与 onnx 分词器路径（均可选，留空走默认）。
        # mmproj 传给 llama.cpp 的 clip_model_path（多模态 GGUF 才需要）；
        # tokenizer_path 覆盖 ONNX 的 AutoTokenizer 加载位置（缺则随模型目录）。
        self._mmproj = (mmproj or "").strip()
        self._tokenizer_path = (tokenizer_path or "").strip()
        # 量化参数：8-bit、group 64（与 llama.cpp 的 q8_0 同档，质量损失可忽略）。
        self._kv_quant_bits = 8
        self._kv_quant_group = 64
        self._path = path
        # 后端标识归一化：配置可能被手工编辑成 UI 显示名（"mlx-lm"）或 llama.cpp
        # 旧称（"llama_cpp"）——不归一化会在 _ensure_model 抛「未知 LLM 后端」，
        # 主模型直接加载失败。归一化在构造时完成，后续分支一律认规范值。
        from .backends import VALID_BACKENDS, normalize_backend
        norm = normalize_backend(backend)
        if norm is None:
            raise ValueError(
                f"未知 LLM 后端: {backend!r}（合法值: {', '.join(VALID_BACKENDS)}；"
                f"配置窗口下拉的「MLX-LM」等是显示名，存档值应为 mlx）"
            )
        if str(backend).strip().lower() not in ("", norm) and str(backend) != norm:
            logger.info("LLM: 后端标识 %r 已归一化为 %r", backend, norm)
        self._backend = norm
        self._max_tokens = int(max_tokens)
        self._temperature = float(temperature)
        self._top_p = float(top_p)
        self._min_p = float(min_p)
        self._top_k = int(top_k)
        self._repetition_penalty = float(repetition_penalty)
        self._dtype = dtype
        # Qwen3 系模板的 enable_thinking：False 时模板注入空 think 块，模型
        # 直接作答（首字延迟大幅降低，复杂推理质量换速度）。
        self._enable_thinking = bool(enable_thinking)
        self._num_draft_tokens = int(num_draft_tokens)
        self._prefill_step_size = int(prefill_step_size)
        # GGUF 上下文/批处理参数：n_ctx=0 → 按 max_tokens 自动推导；
        # n_batch/n_ubatch 直接透传给 llama.cpp（默认 512）。
        self._n_ctx = max(0, int(n_ctx or 0))
        self._n_batch = max(1, int(n_batch or 512))
        self._n_ubatch = max(1, int(n_ubatch or 512))
        # 投机解码实际状态（"off" / "active" / "unavailable:原因"），供日志与
        # UI 观测「配置了但当前模型不支持」的情况。
        self._spec_decode_status = "off"
        # 稳定的 prompt 渲染缓存（同一历史重试时避免重复 Jinja/tokenize）。
        # 仅保留最近几条，避免长会话把渲染结果常驻内存。
        self._prompt_cache: "OrderedDict[Any, Any]" = OrderedDict()
        self._prompt_cache_limit = 4
        # GGUF：aux 调用冲掉主 KV 后，不再用后台线程立刻重放（会与下一轮
        # 主对话抢锁/堆积线程），改为记录待恢复状态，下一次主对话真正到来
        # 且新 prompt 仍以旧序列为前缀时，再一次性恢复。
        self._gguf_pending_restore: Optional[Tuple[List[int], List[List[int]]]] = None
        # GGUF 部分 KV 裁剪能力探测结果（None=未探测；False=底层不支持）。
        self._gguf_trim_supported: Optional[bool] = None
        # /tmp 诊断日志默认关闭（BASE_AGENT_KV_DIAG=1 打开）；常规运行只保留
        # 结构化 logger 行，避免每轮多次 decode 与磁盘写。
        self._kv_diag_enabled = os.environ.get(
            "BASE_AGENT_KV_DIAG", "").strip().lower() in ("1", "true", "yes", "on")
        # 投机解码草稿源：指向已加载的辅助模型 client（复用其权重，不另起草稿）。
        # 惰性取值——真正生成时才取 draft_source._model（此时必然已加载），避免
        # 「加载时 _model 尚为 None」的时序坑；None 表示不启用投机解码。
        self._draft_source = None
        self._model = None
        self._tokenizer = None
        self._session = None
        self._load_lock = threading.Lock()
        # 串行化同实例的生成调用：MLX/GGUF 模型对同一实例并发 generate 不安全。
        # 主模型与辅助模型是各自独立的 LocalLLMClient 实例，因此这把锁互不阻塞
        # 二者，只防止辅助模型被「RAG 精简线程」与「事实抽取线程」等并发调用。
        # 必须是 RLock：非 MLX 后端的 batch_chat 兜底路径会先持锁、再逐条调用
        # chat_stream（chat_stream 内部还要再取同一把锁）——普通 Lock 会让同一
        # 线程二次加锁永久自死锁（GGUF 辅助模型上表现为构建/逐章摘要全卡住）。
        self._gen_lock = threading.RLock()
        # 本轮已生成原文（内部列表引用，不复制）。内核因单次生成超长提前
        # close() 流时拿不到 done 事件，用它取回文本做工具调用兜底解析。
        self._partial_raw_parts: List[str] = []
        # 跨轮 KV 缓存（仅 MLX 路径）：多轮对话复用 system+历史 的 KV 状态，
        # 每轮只预填充本轮新增 token（对齐 Ollama 的 prompt cache 行为）。
        self._mlx_cache = None
        self._cache_token_ids: List[int] = []
        # 模板在 assistant 内容后追加的结束 token（如 Qwen 的 <|im_end|>）。
        # 生成被 max_tokens 截断时，模型没吐这个 token；下一轮模板却会补上，
        # 导致「缓存少 1 token」→ ArraysCache 无法裁剪 → 全量重建。这里探测
        # 一次并缓存，截断轮结束时把该 token 显式 eval 进 KV。
        self._mlx_end_ids: Optional[List[int]] = None
        # 每轮真实生成 token（与 messages 中的 assistant 顺序一一对应）：
        # (gen_ids, 是否因截断而缺少结束 token)。仅截断轮需要用它把历史
        # assistant 内容替换成真实 token，避免 decode→encode 的边界漂移。
        self._mlx_gen_history: List[Tuple[List[int], bool]] = []
        # GGUF（llama.cpp）的跨轮前缀状态：当前已 eval 进上下文的 token 序列。
        # llama.cpp 的 KV 缓存在 C++ context 里（不是线程局部），但**不能裁剪**
        # ——本 build 的 kv_cache_seq_rm 不支持（llama-cpp-python 会打印
        # "partial kv removal not supported" 并退回全量重算）。因此这里只能做
        # 「严格扩展则复用、分叉/回退则 reset 全量」的 append-only 复用。
        self._gguf_ids: List[int] = []
        # 每轮「真实生成 token 序列」（client 自己采样得到，绝非 detokenize 后
        # 再 tokenize 的不可逆产物）。按历史 assistant 顺序存放，供下一轮把重渲染
        # 出来的历史 assistant 内容区段替换回真实 token，使 form① 严格前缀命中、
        # KV 缓存跨轮复用。与 self._gguf_ids 同步清空。
        self._gguf_gen_history: List[List[int]] = []
        # 思考类模板边界修正：(bot_token, hist_tail, gen_tail)，见
        # _gguf_detect_boundary_fix；None 表示无需修正（如 ChatML）。
        self._gguf_boundary_fix = None
        # 与 llama.cpp 内部同款构造的 chat formatter（取 prompt 原文用）。
        self._gguf_fmt = None
        # 创建该缓存的线程 ID。MLX 的 GPU stream 是**线程局部**的：cache 里的
        # 数组绑定创建线程的 stream，换线程复用会直接
        # RuntimeError: There is no Stream(gpu, N) in current thread。
        self._kv_thread: Optional[int] = None
        self._loaded = False
        # ONNX 后端的 KV 缓存（past_key_values.*）：__init__ 必须显式初始化——
        # 旧实现只在 _stream_onnx 循环内懒创建，首轮读 self._past 直接
        # AttributeError，整个 ONNX 后端不可用。
        self._past: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    def _ensure_model(self) -> None:
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            if self._backend == "mlx":
                self._load_mlx()
            elif self._backend == "gguf":
                self._load_gguf()
            elif self._backend == "onnx":
                self._load_onnx()
            else:
                raise ValueError(f"未知 LLM 后端: {self._backend!r}")
            # 模型（重）加载后旧 KV 缓存全部失效
            self._mlx_cache = None
            self._cache_token_ids = []
            self._mlx_end_ids = None
            self._mlx_gen_history = []
            self._prompt_cache.clear()
            self._gguf_pending_restore = None
            self._gguf_trim_supported = None
            self._loaded = True

    def _make_prompt_cache(self):
        """构造 MLX 的 prompt cache；开启 KV 量化时按层改用 ``QuantizedKVCache``。

        仅替换**标准 KV 层**（``KVCache``）：``RotatingKVCache`` 保留原类型
        （量化版没有滑动窗口语义），线性注意力层的 ``ArraysCache`` 也没有
        KV 可量化。这样混合模型（Qwen3.5 等）的全注意力层同样能省显存，
        又不会破坏其它层的缓存类型。任何异常都退回 ``make_prompt_cache``。
        """
        from mlx_lm.models.cache import (
            make_prompt_cache, QuantizedKVCache, KVCache, RotatingKVCache)
        if self._backend != "mlx" or not self._kv_quant:
            return make_prompt_cache(self._model)
        try:
            default = make_prompt_cache(self._model)
            if not default:
                return default
            # 按层判断，而不是只看 default[0]：
            #   * 标准 KVCache → 替换为 QuantizedKVCache；
            #   * RotatingKVCache → 原样保留（QuantizedKVCache 不带滑动窗口
            #     语义，直接替换会改变模型行为）；
            #   * ArraysCache / CacheList 等线性注意力状态 → 原样保留。
            # 混合模型（Qwen3.5：每 4 层 1 层全注意力）因此也能量化全注意力
            # 层，同时不会把线性注意力状态错误地换成 KV 缓存。
            cache: List[Any] = []
            n_kv = n_rot = n_other = 0
            for c in default:
                if isinstance(c, RotatingKVCache):
                    cache.append(c)
                    n_rot += 1
                elif isinstance(c, KVCache):
                    cache.append(QuantizedKVCache(
                        group_size=self._kv_quant_group,
                        bits=self._kv_quant_bits))
                    n_kv += 1
                else:
                    cache.append(c)
                    n_other += 1
            if n_kv == 0:
                logger.info(
                    "LLM: 模型没有标准 KV 层（旋转=%d / 其它=%d），跳过 KV 量化",
                    n_rot, n_other)
                return default
            logger.info(
                "LLM: KV cache 启用 INT%d 量化（group=%d；标准 KV %d 层，"
                "旋转 %d 层保留，其它 %d 层保留）",
                self._kv_quant_bits, self._kv_quant_group, n_kv,
                n_rot, n_other)
            return cache
        except Exception as e:  # 量化缓存构造失败 → 退回默认，不影响生成
            logger.warning("LLM: KV 量化缓存构造失败，退回默认: %s", e)
            return make_prompt_cache(self._model)

    # ------------------------------------------------------------------
    # prompt 渲染缓存：同一段历史的重试/回滚重发不再重复 Jinja + tokenize
    # ------------------------------------------------------------------
    def _prompt_cache_get(self, key: Any) -> Optional[Any]:
        try:
            val = self._prompt_cache.get(key)
            if val is not None:
                self._prompt_cache.move_to_end(key)
            return val
        except Exception:
            return None

    def _prompt_cache_put(self, key: Any, value: Any) -> None:
        try:
            self._prompt_cache[key] = value
            while len(self._prompt_cache) > self._prompt_cache_limit:
                self._prompt_cache.popitem(last=False)
        except Exception:
            pass

    def _render_mlx_prompt(self, messages, tools, eff_think: bool):
        """渲染 MLX chat prompt + token ids（带小容量缓存）。"""
        key = ("mlx", _stable_hash(messages), _stable_hash(tools or []),
               bool(eff_think))
        hit = self._prompt_cache_get(key)
        if hit is not None:
            return hit
        tok = self._tokenizer
        try:
            prompt = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                tools=tools if tools else None,
                enable_thinking=eff_think,
            )
        except Exception:
            prompt = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
        ids = tok.encode(prompt)
        self._prompt_cache_put(key, (prompt, ids))
        return prompt, ids

    def _mlx_assistant_end_ids(self) -> List[int]:
        """探测模板在 assistant 内容后追加的结束 token（如 ``<|im_end|>``）。

        用一条最小对话渲染后取「assistant 内容之后、下一个分隔符之前」的
        非空白 token。只在首次调用时探测并缓存；探测失败回退到 tokenizer
        的 eos_token_id（Qwen 系即 ``<|im_end|>``）。
        """
        if self._mlx_end_ids is not None:
            return self._mlx_end_ids
        tok = self._tokenizer
        try:
            marker = "ZZASSTZZ"
            text = tok.apply_chat_template(
                [{"role": "user", "content": "u"},
                 {"role": "assistant", "content": marker}],
                tokenize=False, add_generation_prompt=False)
            pos = text.rfind(marker)
            if pos < 0:
                raise ValueError("assistant marker not found in chat prompt")
            full = tok.encode(text)
            before = tok.encode(text[:pos + len(marker)])
            if full[:len(before)] != before:
                raise ValueError("token prefix mismatch around assistant marker")
            end_ids: List[int] = []
            for t in full[len(before):]:
                if str(tok.decode([t])).strip():
                    end_ids.append(int(t))
                elif end_ids:
                    break
            self._mlx_end_ids = end_ids
            if end_ids:
                logger.info(
                    "LLM: assistant 结束 token ids=%s（截断轮补齐 KV 用）",
                    end_ids)
            return end_ids
        except Exception as e:
            eos = getattr(tok, "eos_token_id", None)
            ids = [int(eos)] if isinstance(eos, int) else []
            self._mlx_end_ids = ids
            logger.debug(
                "LLM: assistant 结束 token 探测失败，回退 eos=%s: %s", ids, e)
            return ids

    def _mlx_splice_assistant_ids(self, ids_full: List[int], prompt: str,
                                  messages, gen_history) -> Optional[List[int]]:
        """把**截断轮**的历史 assistant 内容替换成真实生成 token。

        正常结束的轮次仍走 raw_content 文本重建（现有双视图路径已验证）；
        只有被 max_tokens 截断的轮次，decode→encode 可能在最后一个 token
        边界漂移，导致缓存与下一轮 prompt 差几个 token、ArraysCache 无法
        trim。这里把这些轮次的 assistant 内容段直接换成生成时的 gen_ids。
        """
        hist = [m for m in messages
                if isinstance(m, dict) and m.get("role") == "assistant"]
        H = len(hist)
        if H == 0 or len(gen_history) != H:
            return None
        if not any(x is not None for x in gen_history):
            return None
        tok = self._tokenizer
        try:
            hdr = tok.encode(_ASSISTANT_MARK)
            end_ids = self._mlx_assistant_end_ids()
            if not hdr or not end_ids:
                return None
            end_id = int(end_ids[0])
            gp = _assistant_prompt_prefix(prompt)
            gp_ids = tok.encode(gp) if gp else []
            n = len(ids_full)
            positions = []
            for i in range(0, n - len(hdr) + 1):
                if ids_full[i:i + len(hdr)] == hdr:
                    positions.append(i)
            if len(positions) < H + 1:
                return None
            out = list(ids_full)
            for k in range(H - 1, -1, -1):
                if gen_history[k] is None:
                    continue
                start = positions[k] + len(hdr)
                e = start
                while e < n and ids_full[e] != end_id:
                    e += 1
                if e >= n:
                    return None
                out[start:e] = list(gp_ids) + list(gen_history[k])
            return out
        except Exception as e:
            logger.debug("MLX 截断轮 splice 跳过: %s", e)
            return None

    def _load_mlx(self) -> None:
        if not os.path.isdir(self._path):
            raise FileNotFoundError(f"本地 LLM 模型目录不存在: {self._path}")
        try:
            from mlx_lm import load
        except Exception as e:
            raise RuntimeError(
                "MLX LLM 后端不可用：未安装 mlx-lm。\n"
                "安装：pip install mlx-lm\n"
                f"原始错误: {type(e).__name__}: {e}"
            ) from e
        # fix_mistral_regex=True：Qwen3.5 系 tokenizer 的 pre-tokenizer 正则
        # 用的是 Mistral 风格 `\p{...}` 类，transformers 的 tiktoken/rust 后端
        # 不认，启动时刷一条 "incorrect regex pattern ... will lead to
        # incorrect tokenization" 警告——分词结果确实会偏差（中英混合、代码
        # 场景尤明显）。mlx_lm.load 的 tokenizer_config 会透传给
        # AutoTokenizer.from_pretrained，这里显式修掉；老版本 transformers
        # 不认识该参数时退回默认加载（功能不降级）。
        # MLX 侧本就默认使用 flash attention：mlx_lm 的
        # models.base.scaled_dot_product_attention 无条件调用
        # mx.fast.scaled_dot_product_attention（融合 SDPA kernel），load() 没有
        # flash_attn 开关。这里做能力探测并记录状态，便于 UI/日志确认；
        # 注意开启 KV 量化时会改走 quantized_scaled_dot_product_attention。
        try:
            import mlx.core as mx
            self._flash_attn_applied = callable(
                getattr(getattr(mx, "fast", None),
                        "scaled_dot_product_attention", None))
        except Exception:
            self._flash_attn_applied = False
        if self._flash_attn_applied:
            logger.info("LLM: MLX 使用融合 SDPA（flash attention，mlx-lm 默认启用）")
        else:
            logger.warning(
                "LLM: 当前 MLX 缺少 mx.fast.scaled_dot_product_attention，"
                "注意力将走通用实现")
        try:
            self._model, self._tokenizer = load(
                self._path, trust_remote_code=True,
                tokenizer_config={"fix_mistral_regex": True})
        except TypeError:
            self._model, self._tokenizer = load(
                self._path, trust_remote_code=True)

    def _load_gguf(self) -> None:
        raw = (self._path or "").strip()
        gguf = os.path.expanduser(raw)
        is_dir = bool(gguf) and os.path.isdir(gguf)
        if is_dir:
            for f in sorted(os.listdir(gguf)):
                if f.endswith(".gguf"):
                    gguf = os.path.join(gguf, f)
                    break
        # 路径校验：旧实现把「不存在的路径 / 目录里没有 .gguf / 填了 MLX 目录」
        # 直接喂给 llama.cpp，只报一句 Failed to load model from file: xxx——
        # 用户完全看不出是路径问题（MLX/ONNX 路径都有明确报错，GGUF 却没有）。
        # 顺带支持 ~ 路径（配置里填 ~/Downloads/x.gguf 是最自然的写法）。
        if not gguf or not os.path.isfile(gguf):
            hint = "（该目录下没有 .gguf 文件）" if is_dir else ""
            raise FileNotFoundError(
                f"未找到 GGUF 权重: {raw or '(空路径)'}{hint}。"
                "请把「本地路径」指向 .gguf 文件本身或其所在目录。"
            )
        try:
            from llama_cpp import Llama
        except Exception as e:
            raise RuntimeError(
                "GGUF LLM 后端不可用：未安装 llama-cpp-python。\n"
                f"原始错误: {type(e).__name__}: {e}"
            ) from e
        # n_ctx 优先级：显式配置 local_llm_n_ctx > 由 max_tokens 推导。
        # 旧实现硬编码 4096，而 max_tokens 默认 32768——llama.cpp 的生成受
        # 上下文长度限制，长上下文场景下生成早停/报错，max_tokens 形同虚设
        # 且静默发生。推导值预留 1k 给 prompt 余量，下限 8192。
        # 显式 n_ctx 让「只做多轮对话」的用户不必为 32k 生成上限预留 33k KV。
        if self._n_ctx > 0:
            n_ctx = max(2048, min(self._n_ctx, 131072))
        else:
            n_ctx = max(8192, min(self._max_tokens + 1024, 131072))
        if n_ctx < self._max_tokens:
            logger.warning(
                "GGUF: n_ctx=%d 小于 max_tokens=%d，生成长度会在上下文上限"
                "提前停止（可调大 local_llm_n_ctx 或调小 max_tokens）",
                n_ctx, self._max_tokens)
        n_batch = max(1, int(self._n_batch))
        n_ubatch = min(max(1, int(self._n_ubatch)), n_batch)
        # Flash attention 默认启用：长上下文与显存受限设备收益明显（Metal 上
        # compute buffer 实测 612→493 MiB，-19%）。但不同 llama.cpp 构建/后端
        # 对 FA 与量化 KV 的支持并不一致——尤其 type_k/type_v=q8_0 必须与
        # flash_attn=True 配套，否则 "Failed to create llama_context"。所以按
        # 「能力从强到保守」逐级尝试，任何一级成功即用，绝不让开关把加载搞挂。
        common: Dict[str, Any] = dict(
            model_path=gguf, n_ctx=n_ctx, n_gpu_layers=-1, verbose=False,
            n_batch=n_batch, n_ubatch=n_ubatch)
        # mmproj 视觉塔（多模态 GGUF 才需要）：仅当用户显式配置时加入——
        # 纯文本 GGUF 传了反而会被 llama.cpp 拒绝。降级时必须保留它。
        if self._mmproj:
            common["clip_model_path"] = self._mmproj
        try:
            from llama_cpp import GGML_TYPE_Q8_0  # 部分版本在顶层暴露
        except Exception:
            GGML_TYPE_Q8_0 = getattr(__import__("llama_cpp"), "GGML_TYPE_Q8_0", 8)

        attempts: List[tuple] = []
        if self._kv_quant:
            attempts.append((True, self._flash_attn))     # 量化 KV + FA
        attempts.append((False, self._flash_attn))        # f16 KV + FA
        if self._flash_attn:
            attempts.append((False, False))               # 最保守：都不启用
        unique: List[tuple] = []
        for combo in attempts:
            if combo not in unique:
                unique.append(combo)
        attempts = unique

        last_err: Optional[Exception] = None
        self._model = None
        for use_kv, use_fa in attempts:
            kw = dict(common)
            if use_kv:
                kw["type_k"] = GGML_TYPE_Q8_0
                kw["type_v"] = GGML_TYPE_Q8_0
            if use_fa:
                kw["flash_attn"] = True
            try:
                self._model = Llama(**kw)
            except Exception as e:
                last_err = e
                self._model = None
                continue
            self._kv_quant_applied = use_kv
            self._flash_attn_applied = use_fa
            logger.info(
                "LLM: GGUF 上下文已就绪（KV=%s, flash_attn=%s, n_ctx=%d, "
                "n_batch=%d, n_ubatch=%d）",
                "q8_0" if use_kv else "f16", "on" if use_fa else "off",
                n_ctx, n_batch, n_ubatch)
            if (use_kv, use_fa) != (self._kv_quant, self._flash_attn):
                logger.warning(
                    "LLM: 当前构建不支持所请求组合，已自动降级为 KV=%s / "
                    "flash_attn=%s（功能不受影响）",
                    "q8_0" if use_kv else "f16", "on" if use_fa else "off")
            break
        if self._model is None:
            raise RuntimeError(
                f"GGUF 模型加载失败: {os.path.basename(gguf)}"
                f"（{type(last_err).__name__}: {last_err}）。常见原因：文件损坏或不是 "
                "GGUF 格式、量化类型不被当前 llama-cpp-python 构建支持（PTQ/IQ 等"
                "特殊量化需对应定制构建）、或显存不足（n_gpu_layers=-1 全量 "
                "offload，可换更小量化或减小 max_tokens）。可在配置里关闭 "
                "local_llm_flash_attn / local_llm_kv_quantize 后再试。"
            ) from last_err
        # GGUF 的对话模板由 llama.cpp 内建处理（create_chat_completion），
        # 不需要 HF tokenizer；预填/校验等路径对非 mlx 后端均提前返回。
        self._tokenizer = None
        self._gguf_ids = []
        self._gguf_gen_history = []
        # add_generation_prompt 是**构造期**参数（Jinja2ChatFormatter 会在
        # render 时自带它，调用时再传会 TypeError），因此构造两个：
        # _gguf_fmt 用于生成（带 assistant 起始标记），_gguf_fmt_sys 用于
        # 预填系统提示（不带 → 真实首句 prompt 才是它的严格扩展）。
        self._gguf_fmt = self._build_gguf_chat_formatter(add_generation_prompt=True)
        self._gguf_fmt_sys = self._build_gguf_chat_formatter(add_generation_prompt=False)

    # ------------------------------------------------------------------
    # GGUF：与 llama.cpp 同款的 chat formatter（取 prompt 原文以支持前缀复用）
    # ------------------------------------------------------------------

    class _PlainTextChatFormatter:
        """无内嵌 chat_template 时的兜底：确定性纯文本对话格式。

        仅用于 ``tokenizer.chat_template`` 缺失的 GGUF（i1/q4 等量化常把模板
        丢掉）。行为等价于此前 ``create_chat_completion`` 的“无模板裸拼”——该模型
        本就以裸文本方式应答——但它产出**确定性**的 token 序列，使 ``_gguf_render``
        能正常渲染、``_stream_gguf_reuse`` 能启用跨轮 KV 复用（否则 formatter 为
        None → 每轮全量重算，见 ``_stream_gguf`` 调度）。
        """

        def __init__(self, add_generation_prompt: bool = True):
            self.add_generation_prompt = add_generation_prompt

        def __call__(self, *, messages, tools=None, **kwargs):
            chunks: List[str] = []
            for m in messages or []:
                role = (m.get("role") or "").lower()
                content = m.get("content") or ""
                if role == "system":
                    chunks.append(content)
                elif role == "user":
                    chunks.append(f"User: {content}")
                elif role == "assistant":
                    chunks.append(f"Assistant: {content}")
                else:
                    chunks.append(f"{role}: {content}")
            prompt = "\n\n".join(c for c in chunks if c != "")
            if self.add_generation_prompt:
                prompt = f"{prompt}\n\nAssistant: "
            return {"prompt": prompt}

    @staticmethod
    def _gguf_detect_boundary_fix(fmt, model):
        """检测思考类模板「生成提示尾 token」与「历史 assistant 渲染前缀尾 token」。

        仅当边界错位属于「思考开/闭标签」这种**已知且安全**的情形时才返回修正参数；
        否则返回 ``None``（不做任何改动），确保 ChatML 等**正常模板完全不受影响**。

        背景：Qwen3 系自定义模板把生成提示写成 ``<|Bot|><think>``、历史渲染写成
        ``<|Bot|></think>``——两者只差一个 token，导致每遇到一个 assistant 消息前缀就
        分叉、KV 复用整段失效。把历史前缀的 ``</think>`` 修正成 ``<think>`` 后跨轮前缀
        严格扩展（思考行为不变，生成仍走 ``<think>`` 提示）。

        安全护栏（防止误伤其它正常模型，分两层）：
          1. 若生成提示尾与历史前缀尾是同一个 token（如 ChatML 的
             ``<|im_start|>assistant`` 之后接同一继续 token），直接 None，零改动；
          2. 即便二者不同，也仅在二者的**解码文本构成「思考开/闭标签对」**
             （生成侧是 ``<think>`` 开标签、历史侧是 ``</think>`` 闭标签）时才修正。
             其它任何模板的边界错位都不触碰——既不会把正常模型的历史前缀改坏，
             也不会因为误判而破坏非思考类模型的生成。
        """
        u, a = "ZZUSERZZ", "ZZASSTZZ"
        try:
            r1 = fmt(messages=[{"role": "system", "content": "S"},
                               {"role": "user", "content": u}],
                     tools=None).prompt
            r2 = fmt(messages=[{"role": "system", "content": "S"},
                               {"role": "user", "content": u},
                               {"role": "assistant", "content": a}],
                     tools=None).prompt
        except Exception:
            return None
        gp = r1.split(u)[-1]                  # 生成提示（user 标记之后）
        ap = r2.split(a)[0].split(u)[-1]      # 历史 assistant 渲染前缀
        try:
            gp_ids = model.tokenize(gp.encode(), add_bos=False, special=True)
            ap_ids = model.tokenize(ap.encode(), add_bos=False, special=True)
        except Exception:
            return None
        n = 0
        while n < len(gp_ids) and n < len(ap_ids) and gp_ids[n] == ap_ids[n]:
            n += 1
        if n == 0 or n >= len(gp_ids) or n >= len(ap_ids):
            return None
        bot, gen_tail, hist_tail = gp_ids[n - 1], gp_ids[n], ap_ids[n]
        if gen_tail == hist_tail:
            return None
        # 护栏②：边界 token 解码后必须构成「思考开/闭标签对」才修正。
        # 生成侧必须是开标签（模型从 <think> 继续推理），历史侧必须是闭标签，
        # 方向不能反——否则会把历史前缀改成错误形态。非 think 类模板一律 None。
        try:
            gen_txt = model.detokenize([gen_tail]).decode("utf-8", "ignore")
            hist_txt = model.detokenize([hist_tail]).decode("utf-8", "ignore")
        except Exception:
            return None
        gen_open = "<think" in gen_txt.lower()
        hist_close = "</think" in hist_txt.lower()
        if not (gen_open and hist_close):
            return None
        return (bot, hist_tail, gen_tail)

    @staticmethod
    def _gguf_patch_boundary(ids, bot, hist, gen):
        """把渲染 token 流里所有的 ``[bot, hist]``（历史 assistant 前缀）改成
        ``[bot, gen]``，使其与生成时实际喂入的 token 一致，跨轮前缀得以严格扩展。
        ``[bot, hist]`` 仅出现在历史边界（生成提示本身是 ``[bot, gen]``），故不会误伤
        模型内容里自带的 ``</think>``。
        """
        if not ids or hist == gen:
            return ids
        out = list(ids)
        for i in range(len(out) - 1):
            if out[i] == bot and out[i + 1] == hist:
                out[i + 1] = gen
        return out

    def _build_gguf_chat_formatter(self, add_generation_prompt: bool = True):
        """构造与 llama-cpp-python 内部**同款**的 chat formatter。

        照抄 llama.py 里 ``_chat_handlers`` 的构造参数（template / eos / bos /
        stop_token_ids 均取自 GGUF metadata），这样我们自己渲染出的 prompt 与
        ``create_chat_completion`` 走的是同一份 Jinja 模板、同一套特殊 token，
        前缀复用时逐 token 对得上；行为（含工具调用块）也与旧路径一致。

        构造失败返回 None → 调用方退回 ``create_chat_completion`` 旧路径
        （无前缀复用，功能不受影响）。
        """
        if self._backend != "gguf" or self._model is None:
            return None
        try:
            from llama_cpp.llama_chat_format import Jinja2ChatFormatter
            meta = getattr(self._model, "metadata", {}) or {}
            tmpl = meta.get("tokenizer.chat_template")
            if not tmpl:
                # 模型内嵌对话模板缺失：GGUF 量化常丢 chat_template。退回确定性
                # 纯文本格式——行为与此前 create_chat_completion 的“无模板裸拼”一致
                # （该模型本就以裸文本方式应答），但能启用跨轮 KV 复用。
                logger.warning(
                    "GGUF 模型缺少内嵌 chat_template，改用纯文本兜底格式"
                    "（跨轮 KV 复用仍可用；建议换用带 chat_template 的 GGUF 以获得最佳效果）")
                return LocalLLMClient._PlainTextChatFormatter(
                    add_generation_prompt=add_generation_prompt)
            eos = meta.get("tokenizer.ggml.eos_token") or "</s>"
            bos = meta.get("tokenizer.ggml.bos_token") or "<s>"
            try:
                eos_id = self._model.token_eos()
            except Exception:
                eos_id = None
            stop_ids = [eos_id] if eos_id is not None else None
            # 探测模板「生成提示尾 token」与「历史 assistant 渲染前缀尾 token」是否一致。
            # 思考类模板（Qwen3 系自定义）常把二者写成 <think> / </think>，差一个 token
            # → 每轮 assistant 处前缀分叉、KV 复用整段失效。修正方案：渲染后把历史前缀
            # 的尾 token 改回生成提示用的尾 token（思考行为不变），使跨轮前缀严格扩展。
            base = Jinja2ChatFormatter(template=tmpl, eos_token=eos,
                                      bos_token=bos, stop_token_ids=stop_ids,
                                      add_generation_prompt=add_generation_prompt)
            if self._gguf_boundary_fix is None:
                probe = Jinja2ChatFormatter(template=tmpl, eos_token=eos,
                                           bos_token=bos, stop_token_ids=stop_ids,
                                           add_generation_prompt=True)
                fix = self._gguf_detect_boundary_fix(probe, self._model)
                if fix is not None:
                    logger.warning(
                        "GGUF 模板生成提示与历史渲染边界不一致（思考类模板），"
                        "已启用边界 token 修正以启用跨轮 KV 复用（思考行为不变）")
                self._gguf_boundary_fix = fix
            return base
        except Exception as e:
            logger.warning("GGUF chat formatter 不可用（降级为无前缀复用）: %s", e)
            return None

    def _preload_gguf_system(self, system_prompt: str, tools=None) -> None:
        """GGUF：把系统提示 token eval 进上下文（首句只需 eval 用户段）。

        渲染**不带** generation prompt 的系统段——真实首句 prompt = 该序列 +
        用户段 + assistant 起始标记，是严格扩展；若带上 generation prompt，
        真实 prompt 会在 <think> 处分叉（无法裁剪）→ 复用失效。
        """
        if not self._kv_reuse:
            return
        with self._gen_lock:
            self._ensure_model()
            if self._model is None or self._gguf_fmt is None:
                return
            if self._gguf_ids:
                return      # 已预填/已在用 → 不重复 eval
            try:
                _prompt, ids = self._gguf_render(
                    [{"role": "system", "content": system_prompt}], tools,
                    add_generation_prompt=False,
                    enable_thinking=self._enable_thinking)
                if not ids:
                    return
                # 先清空上下文：warm_up 走 aux 旧路径（create_chat_completion(reset=True)）
                # 可能在同实例上留下不一致状态，直接 eval 会触发 llama_decode -3。预填本
                # 就应从干净上下文重建系统前缀，reset 无害且保证健壮。
                try:
                    self._model.reset()
                except Exception:
                    pass
                self._model.eval(ids)
                self._gguf_ids = list(ids)
                self._gguf_gen_history = []
                self._gguf_pending_restore = None
                logger.info("LLM: GGUF 系统提示已预填（%d token）", len(ids))
            except Exception as e:
                logger.warning("GGUF 系统提示预填失败(忽略): %s", e)
                self._gguf_ids = []
                self._gguf_gen_history = []
                self._gguf_pending_restore = None

    def _gguf_render(self, messages, tools=None, add_generation_prompt: bool = True,
                     enable_thinking: Optional[bool] = None):
        """渲染 GGUF chat prompt → ``(prompt_text, token_ids)``；不可用返回 (None, None)。

        tokenize 参数与 llama-cpp-python ``_create_completion`` 完全一致
        （``add_bos=False, special=True``），否则复用时前缀对不上。

        ``enable_thinking`` 会透传给 Jinja 模板（Qwen3 系模板支持）；模板不
        支持该变量时自动回退到不带参数的渲染，不让一个可选参数把整轮搞挂。
        渲染结果按 messages/tools 指纹做小容量缓存，回滚重发时省掉一次
        Jinja + 全量 tokenize。
        """
        fmt = (self._gguf_fmt if add_generation_prompt else self._gguf_fmt_sys)
        if fmt is None or self._model is None:
            return None, None
        key = ("gguf", bool(add_generation_prompt),
               None if enable_thinking is None else bool(enable_thinking),
               _stable_hash(messages), _stable_hash(tools or []))
        hit = self._prompt_cache_get(key)
        if hit is not None:
            return hit
        try:
            # 注意：add_generation_prompt 已在构造期决定，这里不能再传
            # （否则 jinja2 render 报 duplicate keyword）。
            try:
                if enable_thinking is None:
                    resp = fmt(messages=messages, tools=tools or None)
                else:
                    resp = fmt(messages=messages, tools=tools or None,
                               enable_thinking=bool(enable_thinking))
            except Exception:
                # 模板不支持 enable_thinking / 严格 undefined → 退回基础渲染。
                resp = fmt(messages=messages, tools=tools or None)
            # ChatFormatterResponse 是 TypedDict（dict），不同版本也可能是
            # dataclass —— 两种都取一遍。
            prompt = None
            if isinstance(resp, dict):
                prompt = resp.get("prompt")
            else:
                prompt = getattr(resp, "prompt", None)
            if not isinstance(prompt, str) or not prompt:
                return None, None
            ids = list(self._model.tokenize(prompt.encode("utf-8"),
                                            add_bos=False, special=True))
            # 思考类模板边界修正：把历史 assistant 前缀尾 token 改回生成提示用的尾
            # token，使跨轮前缀严格扩展（详见 _gguf_detect_boundary_fix）。
            fix = self._gguf_boundary_fix
            if fix is not None:
                ids = LocalLLMClient._gguf_patch_boundary(
                    ids, fix[0], fix[1], fix[2])
            self._prompt_cache_put(key, (prompt, ids))
            return prompt, ids
        except Exception as e:
            logger.debug("GGUF prompt 渲染失败（降级为无前缀复用）: %s", e)
            return None, None

    def _gguf_splice_assistant_ids(self, ids_full, prompt, messages, gen_history):
        """把全量渲染 ``ids_full`` 中「历史 assistant 内容」区段替换为真实生成 token。

        根因：GGUF（llama.cpp）的 detokenize→tokenize 不可逆（subword 合并，如
        「搜索」+「资料」→「搜索资料」），且 Qwen 模板重渲染历史 assistant 时会把
        其头部思考前缀（<think>...）剥离。两者都导致下轮 prompt 在 assistant 处
        与上一轮真实 token 序列分叉，form① 严格前缀永远命中不了、每轮全量重算。

        这里不依赖字符串 round-trip：直接用本轮真实 gen_ids（client 自己采样得到）
        替换历史 assistant 内容区段，使 ids 成为 cached 的严格扩展。

        返回拼接后的 ids；若无法安全拼接（历史条数不匹配 / 找不到区段 / tokenize
        异常）返回 None，调用方退回全量重算（不降级、不损坏）。
        """
        hist = [m for m in messages
                if isinstance(m, dict) and m.get("role") == "assistant"]
        H = len(hist)
        if H == 0 or len(gen_history) != H:
            return None
        try:
            im_start = self._model.tokenize(b"<|im_start|>", add_bos=False, special=True)
            im_end = self._model.tokenize(b"<|im_end|>", add_bos=False, special=True)
            hdr = self._model.tokenize(b"<|im_start|>assistant\n",
                                      add_bos=False, special=True)
        except Exception:
            return None
        if not im_start or not im_end or not hdr:
            return None
        im_end_id = im_end[0]
        hdr_len = len(hdr)
        # gen_prefix 固定头部（思考模板预置片段），重渲染时常被剥离，这里重新补回。
        gp = _assistant_prompt_prefix(prompt)
        gp_ids = (self._model.tokenize(gp.encode("utf-8"), add_bos=False, special=True)
                  if gp else [])
        # 找所有 <|im_start|>assistant\n 位置：历史 H 个 + 末尾生成提示 1 个。
        n = len(ids_full)
        positions = []
        for i in range(0, n - hdr_len + 1):
            if ids_full[i:i + hdr_len] == hdr:
                positions.append(i)
        if len(positions) < H + 1:
            return None  # 区段数不匹配，无法安全替换
        out = list(ids_full)
        # 从后往前替换，避免索引偏移影响未处理区段。
        for k in range(H - 1, -1, -1):
            p = positions[k]
            content_start = p + hdr_len
            e = content_start
            while e < n and ids_full[e] != im_end_id:
                e += 1
            if e >= n:
                return None
            out[content_start:e] = list(gp_ids) + list(gen_history[k])
        return out

    def _load_onnx(self) -> None:
        # ONNX Runtime 的注意力融合由其内部 EP 决定，我们没有 flash_attn 开关；
        # 状态字段据实标为未由本层启用，避免 UI/日志误报。
        self._flash_attn_applied = False
        onnx_path = self._path
        if os.path.isdir(self._path):
            cand = [os.path.join(self._path, n) for n in ("model.onnx", "model_quantized.onnx")]
            onnx_path = next((c for c in cand if os.path.exists(c)), "")
        if not onnx_path or not os.path.exists(onnx_path):
            raise FileNotFoundError(f"未找到 LLM ONNX 权重: {self._path}")
        try:
            import onnxruntime as ort
            from transformers import AutoTokenizer
        except Exception as e:
            raise RuntimeError(
                "ONNX LLM 后端不可用：需要 onnxruntime 与 transformers。\n"
                f"原始错误: {type(e).__name__}: {e}"
            ) from e
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            onnx_path, sess_options=so, providers=["CPUExecutionProvider"]
        )
        # trust_remote_code=True：带自定义 tokenizer 代码的模型目录（如 jina 系）
        # 否则会弹交互式确认——GUI 里没有 stdin，input() 直接 EOFError/卡死。
        # 与 MLX 路径（load(..., trust_remote_code=True)）保持一致的取舍。
        # tokenizer_path 优先：当 ONNX 权重目录不含 tokenizer 文件时，可单独指定。
        if self._tokenizer_path:
            tok_src = self._tokenizer_path
            logger.info("LLM: ONNX 使用独立 tokenizer 路径: %s", tok_src)
        else:
            tok_src = (self._path if os.path.isdir(self._path)
                       else os.path.dirname(self._path))
        self._tokenizer = AutoTokenizer.from_pretrained(
            tok_src, trust_remote_code=True,
        )

    def chat_constrained(
        self,
        messages: List[Dict[str, Any]],
        schema: Any,
        max_tokens: Optional[int] = None,
    ) -> Any:
        """用 Outlines 按 ``schema``（pydantic 模型 / JSON schema）约束解码。

        复用本实例已加载的 MLX 权重与 tokenizer，不额外加载模型；约束保证
        输出严格符合 schema（无需事后解析/重试）。仅 MLX 后端可用；其它后端
        抛 RuntimeError 由调用方降级到自由生成。

        返回 pydantic 模型实例或 dict（取决于 schema 类型）。
        """
        if self._backend != "mlx":
            raise RuntimeError(
                f"Outlines 约束解码仅支持 MLX 后端，当前为 {self._backend}")
        try:
            from outlines import Generator, from_mlxlm, json_schema
        except ImportError as e:
            raise RuntimeError(
                "Outlines 未安装（pip install outlines）") from e
        self._ensure_model()
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("MLX 模型未加载，无法约束解码")

        # 用与 chat_stream 相同的 chat 模板渲染 prompt（关闭思考，结构化输出）
        prompt, _ids = self._render_mlx_prompt(messages, None, False)
        model = from_mlxlm(self._model, self._tokenizer)
        # pydantic 类须显式包成 JsonSchema；直接传类在 1.x 会被当普通类型处理。
        from pydantic import BaseModel
        output_type = json_schema(schema) if (
            isinstance(schema, type) and issubclass(schema, BaseModel)) else schema
        generator = Generator(model, output_type=output_type)
        with self._gen_lock:
            return generator(
                prompt,
                max_tokens=max_tokens or self._max_tokens,
            )

    # ------------------------------------------------------------------
    def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.7,
        # 调用级思考开关覆盖：默认 None 走客户端构造时的 _enable_thinking；
        # 显式传 False 可强制单次调用关闭思考（如 RAG 文档摘要等不需要推理的
        # 轻量子任务），不受 aux 客户端如何构造的影响。
        enable_thinking: Optional[bool] = None,
        # KV 缓存调用组：主对话用 "main"（持久、跨轮复用，避免每句全量预填充）；
        # 辅助调用（知识图谱抽取 / RAG 重排 / 技能检索 / 工具描述 / 预热）用
        # "aux"（一次性本地缓存，不写实例状态）。两者共享同一模型权重但缓存
        # 隔离，aux 调用再也不会冲掉主对话的 KV 缓存。
        kv_group: str = "main",
        # 调用级生成长度覆盖：默认 None 走客户端构造时的 max_tokens；预热等轻量
        # 场景可传很小的值（只触发首轮前向/编译，不产出整段回答）。
        max_tokens: Optional[int] = None,
    ) -> Iterator[StreamEvent]:
        self._ensure_model()
        self._partial_raw_parts = []
        # 双视图历史的第二视图只有本地复用型后端读得懂（MLX 的 KV 前缀、
        # GGUF 的 append-only 上下文、ONNX 的 past 续算都要它把 assistant
        # 消息还原成生成时的逐 token 序列）。三个本地后端都会先
        # _rebuild_raw_messages 再渲染，因此这里保留该键。
        if self._backend not in ("mlx", "gguf", "onnx"):
            messages = [
                {k: v for k, v in m.items() if k != "raw_content"}
                if isinstance(m, dict) else m
                for m in messages
            ]
        # 串行化同实例的生成（MLX/GGUF 并发不安全）；主/辅实例各自独立互不阻塞。
        with self._gen_lock:
            if self._backend == "mlx":
                yield from self._stream_mlx(messages, tools, temperature, kv_group, enable_thinking, max_tokens)
            elif self._backend == "gguf":
                yield from self._stream_gguf(messages, tools, temperature, kv_group, enable_thinking, max_tokens)
            else:
                yield from self._stream_onnx(messages, tools, temperature, kv_group, enable_thinking, max_tokens)

    def last_partial_text(self) -> str:
        """本轮已生成的原文（含被 content 通道抑制的 <tool_call> 块）。

        内核因「单次生成超长」提前 close() 流时收不到 done 事件，工具调用
        解析结果会一并丢失——用它取回已生成文本做兜底解析，避免「调用已经
        生成却没执行」按空回复重试 3 次退出。
        """
        try:
            return "".join(self._partial_raw_parts or [])
        except Exception:
            return ""

    # ------------------------------------------------------------------
    # 批量生成（Batching 模式）：辅助模型高吞吐场景（长文 map-reduce 多分片、
    # 知识图谱批量抽取等）。单模型连续批处理，共享预填充、并行解码，远快于 N
    # 次串行 chat_stream，且仅加载一份权重（不需要多实例）。
    # ------------------------------------------------------------------
    def batch_chat(
        self,
        messages_list: List[List[Dict[str, Any]]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.7,
        max_tokens: int = 256,
        enable_thinking: Optional[bool] = None,
        batch_size: int = 5,
        kv_group: str = "aux",
    ) -> List[str]:
        """一次调用处理多个独立 prompt，返回与各 prompt 顺序一致的文本列表。

        仅 MLX 后端走真正的批量前向（mlx_lm 连续批处理）；其它后端退化为逐条
        串行 chat_stream，保证可用。模板的 enable_thinking 默认随客户端，可显式
        覆盖（文档摘要传 False）。``batch_size`` 为并发上限：单次
        ``batch_generate`` 最多送 ``batch_size`` 片，且内部
        completion/prefill batch size 亦以此为顶（同一时刻最多 ``batch_size`` 条
        序列在跑），用于约束峰值 KV 显存、避免占用过多内存。
        """
        self._ensure_model()
        if not messages_list:
            return []
        # 同实例串行化：避免与 chat_stream / 其它生成争用同一模型权重。
        with self._gen_lock:
            # 单条 + kg 组（构建期抽取）必须走 chat_stream：batch_generate
            # 每批都是**全新前向**，没有跨轮 prefix cache；逐片抽取若走这里，
            # 每片都要全量预填充 system+任务说明，前缀复用完全失效。
            # 只放行 "kg"：主对话（main）的调用语义保持不变（其 KV 优化只
            # 服务于对话流畅度，不因构建任务改变）；批量（>1 条）仍走连续
            # 批处理，吞吐优先。
            if len(messages_list) == 1 and kv_group == "kg":
                return [self._batch_collect_one(
                    messages_list[0], tools, temperature, max_tokens,
                    enable_thinking, kv_group)]
            if self._backend != "mlx":
                return [
                    self._batch_collect_one(
                        m, tools, temperature, max_tokens, enable_thinking, kv_group)
                    for m in messages_list
                ]
            import mlx.core as mx  # noqa: F401
            from mlx_lm.generate import batch_generate
            from mlx_lm.sample_utils import make_sampler, make_logits_processors

            tok = self._tokenizer
            eff_think = (self._enable_thinking
                         if enable_thinking is None else bool(enable_thinking))
            prompt_ids: List[List[int]] = []
            for messages in messages_list:
                if self._backend in ("mlx", "gguf", "onnx"):
                    messages = _rebuild_raw_messages(messages)
                try:
                    prompt = tok.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True,
                        tools=tools if tools else None, enable_thinking=eff_think)
                except Exception:
                    prompt = tok.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True)
                prompt_ids.append(tok.encode(prompt))

            sampler = make_sampler(
                temperature if temperature > 0 else 0.0,
                self._top_p, self._min_p, 1, self._top_k)
            logits_processors = (
                make_logits_processors(
                    repetition_penalty=self._repetition_penalty or None,
                    repetition_context_size=20)
                if self._repetition_penalty and self._repetition_penalty != 1.0
                else [])

            out: List[str] = []
            n = len(prompt_ids)
            for s in range(0, n, max(1, batch_size)):
                chunk = prompt_ids[s:s + batch_size]
                # 并发顶设为 batch_size：同一时刻最多 5 条序列在跑，约束 KV 显存。
                cbs = min(batch_size, len(chunk))
                pbs = min(batch_size, len(chunk))
                resp = batch_generate(
                    self._model, tok, chunk,
                    max_tokens=max_tokens, sampler=sampler,
                    logits_processors=logits_processors,
                    prefill_batch_size=pbs, completion_batch_size=cbs)
                out.extend(resp.texts)
            return out

    def _batch_collect_one(self, messages, tools, temperature, max_tokens,
                          enable_thinking, kv_group) -> str:
        """非 MLX 后端：单条串行收集（batch_chat 的兜底路径）。"""
        out: List[str] = []
        for ev in self.chat_stream(
                messages, tools=tools, temperature=temperature,
                kv_group=kv_group, enable_thinking=enable_thinking,
                max_tokens=max_tokens):
            if ev.type == "content":
                out.append(ev.content)
            elif ev.type == "done":
                break
        return "".join(out).strip()

    # ---- 通用：把 think 分段 + 收集全文（用于工具调用解析）----
    def _stream_with_producer(self, deltas: Iterator[str],
                              start_in_think: bool = False,
                              raw_getter: Optional[Callable[[], str]] = None,
                              known_tool_names: Optional[List[str]] = None):
        """消费 (text_delta) 迭代器，发出 content/reasoning，最后解析工具调用。

        分流规则（本地模型把思考/工具调用/摘要都以文本写在正文里）：
          * think 标签对 → reasoning（思考过程面板）；
          * tool_call 标签对 → 抑制，不进正文（由 parse_tool_calls 从完整文本
            另行解析成 tool_calls，避免原始标记重复显示到对话区）；
          * 残留的孤立 think 字面量 → 从正文剔除；
          * summary 标签对 → **保留**在 content 里（内核 l2_summary /
            has_summary_tag 需要它；UI 侧 _SummaryStripper 负责展示时剥离）。
        """
        think = _ThinkSplitter(start_in_think=start_in_think)
        tool = _ToolCallSplitter()
        summary = _SummarySpanRouter()
        full: List[str] = []
        self._partial_raw_parts = full     # 供内核提前 close 时兜底解析

        def emit_content(seg: str):
            # 正文通道：剔工具调用块（summary 完整标签保留给内核，由 UI 侧
            # _SummaryStripper 负责展示时剥离）。
            # summary 路由器只作**旁路观察者**：从同一输入流独立提取摘要内文
            # 发往思考面板，其 content 输出丢弃——避免三个状态机串行缓冲时
            # 的边界组合问题。
            for piece in tool.feed(seg):
                if not piece:
                    continue
                piece = _STRAY_THINK_RE.sub("", piece)
                if piece:
                    yield StreamEvent("content", content=piece)
            for kind, piece in summary.feed(seg):
                if kind == "summary" and piece:
                    yield StreamEvent("reasoning", content=piece)

        for delta in deltas:
            full.append(delta)
            for kind, seg in think.feed(delta):
                if not seg:
                    continue
                if kind == "reasoning":
                    yield StreamEvent("reasoning", content=seg)
                else:
                    yield from emit_content(seg)
        for kind, seg in think.flush():
            if not seg:
                continue
            if kind == "reasoning":
                yield StreamEvent("reasoning", content=seg)
            else:
                yield from emit_content(seg)
        residue = tool.flush()
        if residue:
            residue = _STRAY_THINK_RE.sub("", residue)
            if residue:
                yield StreamEvent("content", content=residue)
        for kind, piece in summary.flush():
            if kind == "summary" and piece:
                yield StreamEvent("reasoning", content=piece)
        text = "".join(full)
        calls = parse_tool_calls(text, known_tool_names)
        raw = ""
        if raw_getter is not None:
            try:
                raw = raw_getter() or ""
            except Exception as e:  # 防御：原始输出拿不到不该中断收尾
                logger.debug("LLM: raw_content unavailable: %s", e)
        # raw 取不到时退回本次完整文本（含 think / tool_call 标记）：
        # 内核靠 raw_content 识别「输出了工具调用但解析失败」并纠正格式；
        # 空 raw 会让这种轮次退化成普通空回复，连试 3 次后误导用户。
        if not raw:
            raw = text
        yield StreamEvent("done", tool_calls=calls, usage={}, raw_content=raw)

    # ---- MLX ----
    def _stream_mlx(self, messages, tools, temperature, kv_group: str = "main",
                    enable_thinking: Optional[bool] = None, max_tokens: Optional[int] = None):
        import mlx.core as mx
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler, make_logits_processors

        tok = self._tokenizer
        # 双视图历史：本地后端读 raw_content，把 assistant 消息还原成「生成时
        # 的逐 token 序列」，跨轮 KV 前缀才对得上。HTTP 后端的历史没有该字段，
        # messages 原样不动（零影响）。
        messages = _rebuild_raw_messages(messages)
        mt = self._max_tokens if max_tokens is None else int(max_tokens)
        eff_think = (self._enable_thinking
                     if enable_thinking is None else bool(enable_thinking))
        # 渲染缓存：同一段历史的重试（回滚重发 / 工具格式纠正）直接复用
        # prompt 与 token ids，省掉一次 Jinja 渲染 + 全量 tokenize。
        prompt, prompt_ids = self._render_mlx_prompt(messages, tools, eff_think)
        # 截断轮的历史 assistant 内容用真实 gen_ids 替换（见
        # _mlx_splice_assistant_ids）；正常轮保持 raw_content 文本重建不变。
        hist_n = sum(1 for m in messages
                     if isinstance(m, dict) and m.get("role") == "assistant")
        if len(self._mlx_gen_history) != hist_n:
            self._mlx_gen_history = []
        if any(flag for _ids, flag in self._mlx_gen_history):
            splice_hist = [ids if flag else None
                           for ids, flag in self._mlx_gen_history]
            spliced = self._mlx_splice_assistant_ids(
                prompt_ids, prompt, messages, splice_hist)
            if spliced is not None:
                prompt_ids = spliced
        # 模板把 <think> 预填进生成提示时（enable_thinking 默认开），模型输出
        # 直接以推理正文开始、只含闭合标签——按「已在 think 内」起步，否则
        # 推理会全部落进正文（对话区）。
        start_in_think = _prompt_endswith_think_open(prompt)

        sampler = make_sampler(
            temperature if temperature > 0 else 0.0,
            self._top_p, self._min_p, 1, self._top_k,
        )
        logits_processors = make_logits_processors(
            repetition_penalty=self._repetition_penalty or None,
            repetition_context_size=20,
        ) if self._repetition_penalty and self._repetition_penalty != 1.0 else []
        if not (self._draft_source is not None and self._num_draft_tokens > 0):
            self._spec_decode_status = "off"

        # ---- 跨轮 KV 缓存复用（对齐 Ollama 的 prompt cache）----
        # 缓存只创建一次（实例级），之后每轮传入同一个 cache，只把**本轮新增
        # 的 token**喂给 stream_generate，mlx 从缓存 offset 续算——实测同一份
        # 上下文首字 3.18s → 0.19s。
        #
        # 命中判据是「缓存的 token 序列必须严格是新 prompt 的前缀」，两种形态：
        #   ① 缓存更长/相等（缓存是前缀，新 prompt 在后追加）——常态，直接续算；
        #   ② 新 prompt 更短（回退、上下文收缩后重试）——必须把缓存裁到公共
        #      前缀，裁不动就整体重建。
        # 中途分叉一律整体重建：绝不拿错位的缓存去续算（会输出乱码）。
        from mlx_lm.models.cache import trim_prompt_cache

        # KV 缓存按「调用组」隔离：主对话(kv_group="main")与构建期抽取
        # ("kg") 用持久缓存跨轮复用；其余辅助调用走一次性本地缓存，
        # 绝不污染主对话的实例级缓存——否则辅助调用会改写 self._mlx_cache /
        # _kv_thread / _cache_token_ids，导致下一轮主对话被判「跨线程 / 前缀不符」
        # 而整体重建，退回每句全量预填充（约 20s）。
        persist = _kv_reuse_enabled(kv_group, self._kv_reuse)
        cache = self._mlx_cache if persist else None
        cached_ids = self._cache_token_ids if persist else []
        reuse = 0
        thread_mismatch = [False]
        # 线程隔离：MLX 的 GPU stream 是线程局部的，cache 只能在创建它的线程
        # 上复用。UI 每次发送都是新的 agent worker 线程（辅助模型的事实抽取/
        # RAG 精简又是另外的线程），直接拿旧线程的 cache 会抛
        # "There is no Stream(gpu, N) in current thread" —— 表现为生成中断、
        # reasoning 已流出但正文为空。宁可重建（全量预填充）也不要崩溃。
        # （仅对持久主缓存做线程校验；aux 本地缓存无所谓。）
        if persist and cache is not None and self._kv_thread != threading.get_ident():
            if cached_ids:
                logger.debug("LLM: KV cache 创建于其它线程，丢弃重建")
            cache = None
            thread_mismatch[0] = True
        over_limit = False
        common = 0
        if cache is None or not cached_ids:
            cache = None
        elif len(cached_ids) > _KV_MAX_TOKENS:      # 长会话内存护栏
            cache = None
            over_limit = True
        else:
            lim = min(len(cached_ids), len(prompt_ids))
            while common < lim and cached_ids[common] == prompt_ids[common]:
                common += 1
            if common >= len(cached_ids):
                # 形态①：缓存是严格前缀 → 只喂新增部分
                reuse = len(cached_ids)
            elif common >= len(prompt_ids) and len(prompt_ids) > 0:
                # 形态②：新 prompt 是缓存的前缀 → 需要裁剪掉多余部分
                need = len(cached_ids) - common
                if need > 0 and trim_prompt_cache(cache, need) == need:
                    reuse = common
                else:
                    cache = None      # 不可裁剪 → 重建
            else:
                # 形态③：中途分叉。分叉点通常在 user 消息的动态包装处
                # （WORKING MEMORY / 锚点注入每轮都变），但公共前缀——几乎总是
                # **整个 system prompt + 早期历史**——的 KV 仍然有效：裁到分叉
                # 点复用，只重算分叉之后的一小段。全量丢弃的话，4500 token 的
                # system prompt 每次调用都要重算一遍。
                need = len(cached_ids) - common
                if (common > 0 and need > 0
                        and trim_prompt_cache(cache, need) == need):
                    reuse = common
                    logger.debug(
                        "LLM: KV cache 分叉 @%d/%d → 裁剪复用公共前缀"
                        "（suffix %d token）", common, len(cached_ids),
                        len(prompt_ids) - common)
                else:
                    cache = None
        if cache is None and cached_ids:
            # 整体重建的原因必须 info 级可见——「中间突然很慢」时看日志即可
            # 定位是护栏命中还是分叉裁剪失败（而非盲目怀疑工具调用）。
            reason = ("缓存创建于其它线程" if thread_mismatch[0]
                      else "超 _KV_MAX_TOKENS 长会话护栏" if over_limit
                      else "分叉/回退裁剪失败（Qwen3.5 ArraysCache 不可裁剪）")
            logger.info(
                "LLM: KV 缓存整体重建（%s）: cached=%d, prompt=%d, fork@%d",
                reason, len(cached_ids), len(prompt_ids), common)
        if cache is None:
            cache = self._make_prompt_cache()
            reuse = 0
        # 兜底：喂给 stream_generate 的 suffix **绝不能为空**。prompt 为空时
        # mlx-lm 会抛 "Either input_embeddings or prompt (or both) must be
        # provided"，整轮连同工具调用一起报废。
        # 触发场景比想象中常见：本轮被 rollback 后重发同一段历史（工具参数
        # 校验失败、上下文收缩重试都会 rollback），此时缓存恰好已完全覆盖
        # prompt，reuse == len(prompt_ids)。退回一个 token 让它至少有事可做。
        if prompt_ids and reuse >= len(prompt_ids):
            reuse = len(prompt_ids) - 1
        if not prompt_ids:
            raise ValueError(
                "渲染后的 prompt 为空（chat template 未产出任何 token）")
        suffix_ids = prompt_ids[reuse:]
        if persist:
            # 主对话组命中/复用必须 info 级可见：用户问「预热到底生效没」时，
            # UI 日志里这行直接给出答案（reuse≈cached 即命中；重建另有
            # 「KV 缓存整体重建」的 info 行说明原因）。aux 组高频调用保持 debug。
            logger.info(
                "MLX KV cache: cached=%d prompt=%d reuse=%d suffix=%d group=%s",
                len(cached_ids), len(prompt_ids), reuse, len(suffix_ids), kv_group)
        else:
            logger.debug(
                "MLX KV cache: cached=%d prompt=%d reuse=%d suffix=%d group=%s",
                len(cached_ids), len(prompt_ids), reuse, len(suffix_ids), kv_group)
        # 仅主对话持久化 KV 缓存；aux 调用用一次性本地缓存，不写实例状态，
        # 避免覆盖主对话缓存导致下一轮全量重 prefill。
        if persist:
            self._mlx_cache = cache
            self._kv_thread = threading.get_ident()

        # 模板在 assistant 起始标记后预置的片段（<think>\n 或空 think 块）。它
        # 属于「生成序列」的头部而非模型输出，重建历史时必须一并带上，否则
        # 前缀会差这几个 token 而对不上。
        gen_prefix = _assistant_prompt_prefix(prompt)
        gen_ref: List[List[int]] = []

        def _produce():
            gen_ids: List[int] = []
            gen_ref.append(gen_ids)
            _t0 = time.time()
            _first_ts: List[Optional[float]] = [None]
            # 投机解码：草稿源指向已加载的辅助模型（复用权重，不另起草稿）。惰性取
            # aux._model（生成时必然已加载）；取不到 / 后端非 mlx / 未配置则不启用。
            # mlx-lm 的 stream_generate 仅在 draft_model 非空时把 num_draft_tokens
            # 透传给 speculative_generate_step，故 draft 关闭时不会误传该参数。
            draft_model = None
            draft_lock = None
            ds = self._draft_source
            if (self._backend == "mlx" and ds is not None
                    and self._num_draft_tokens > 0):
                dm = getattr(ds, "_model", None)
                if dm is not None:
                    # 投机解码要求主/草稿缓存都「可裁剪」；但 Qwen3.5 等模型的线性
                    # 注意力层用 ArraysCache（不可裁剪），与 mlx-lm 的可裁剪要求
                    # 互斥——mlx-lm 最新即 0.32.2 对此类模型不可用。探测缓存可裁剪
                    # 性，不可则静默降级为普通生成（prefill_step_size 仍生效），避免
                    # ValueError / IndexError 崩溃。
                    from mlx_lm.models.cache import can_trim_prompt_cache
                    if (can_trim_prompt_cache(cache)
                            and can_trim_prompt_cache(dm.make_cache())):
                        draft_model = dm
                        draft_lock = getattr(ds, "_gen_lock", None)
                        if self._spec_decode_status != "active":
                            logger.info("LLM: 投机解码已启用（draft=%s, %d token）",
                                        type(dm).__name__, self._num_draft_tokens)
                        self._spec_decode_status = "active"
                    else:
                        if not self._spec_decode_status.startswith("unavailable"):
                            logger.info(
                                "LLM: 当前模型缓存不可裁剪（ArraysCache/线性注意力），"
                                "投机解码不可用，已降级为普通生成")
                        self._spec_decode_status = "unavailable:cache_not_trimmable"
                else:
                    self._spec_decode_status = "unavailable:draft_not_loaded"
            completed = False
            try:
                # 持有 aux 的生成锁：防止主模型把 aux 当草稿做前向时，aux 自身正在
                # 别处生成（权重前向非线程安全）。本仓库本地模式下二者在 worker
                # 线程内串行，这里仅为兜底。
                if draft_lock is not None:
                    draft_lock.acquire()
                _sg_kwargs: Dict[str, Any] = {}
                # prefill 批大小（mlx-lm 的 prefill_step_size）：加快长 prompt 的
                # 预填充；0 表示用 mlx-lm 默认值（普通 2048 / 投机 512）。
                if self._prefill_step_size and self._prefill_step_size > 0:
                    _sg_kwargs["prefill_step_size"] = self._prefill_step_size
                # 预填充进度：mlx-lm 的 generate_step 原生支持
                # prompt_progress_callback(processed, total)。长 prompt 全量重建
                # 时 UI 不再长时间静默；投机解码路径会忽略该回调（库内部弹出）。
                if len(suffix_ids) > 512:
                    logger.info("MLX prefill start: %d token（group=%s）",
                                len(suffix_ids), kv_group)

                def _on_prefill(done: int, total: int) -> None:
                    if total > 512 and done and done < total:
                        logger.info("MLX prefill: %d/%d token", done, total)

                _sg_kwargs["prompt_progress_callback"] = _on_prefill
                # 草稿模型需独立 KV 缓存，且与主缓存【拼接】后整体传入
                # stream_generate（mlx 按 len(model.layers) 切片：前半主缓存、
                # 后半草稿缓存）。草稿缓存不持久化、每轮新建——草稿模型每轮重新
                # prefill 当前 prompt，旧 KV 无意义；结构须与主/草稿模型 make_cache
                # 完全一致（含线性注意力层的 ArraysCache），故用 make_prompt_cache。
                prompt_cache = cache
                if draft_model is not None:
                    _sg_kwargs["draft_model"] = draft_model
                    _sg_kwargs["num_draft_tokens"] = self._num_draft_tokens
                    from mlx_lm.models.cache import make_prompt_cache as _mpc
                    draft_cache = _mpc(draft_model)
                    prompt_cache = cache + draft_cache
                for resp in stream_generate(
                    self._model, tok, prompt=suffix_ids,
                    max_tokens=mt, sampler=sampler,
                    logits_processors=logits_processors,
                    prompt_cache=prompt_cache, **_sg_kwargs,
                ):
                    text = getattr(resp, "text", "") or ""
                    if text:
                        if _first_ts[0] is None:
                            _first_ts[0] = time.time() - _t0
                        yield text
                    t = getattr(resp, "token", None)
                    if t is not None:
                        try:
                            gen_ids.append(
                                int(t.item()) if hasattr(t, "item") else int(t))
                        except (ValueError, TypeError):
                            pass
                completed = True
            finally:
                if draft_lock is not None:
                    draft_lock.release()
                _total = time.time() - _t0
                _ttft = _first_ts[0] if _first_ts[0] is not None else _total
                # /tmp 诊断默认关闭（BASE_AGENT_KV_DIAG=1 打开）：常规运行只
                # 保留上面一行结构化 logger，避免每轮多次 decode + 磁盘写。
                if self._kv_diag_enabled:
                    # 诊断：重算公共前缀长度 + 解码两端前几个 token，定位 reuse=0
                    # 的根因（缓存对象丢失 vs prompt 前缀对不上）。
                    _lim = min(len(cached_ids), len(prompt_ids))
                    _common = 0
                    while _common < _lim and cached_ids[_common] == prompt_ids[_common]:
                        _common += 1
                    try:
                        _fc = tok.decode(cached_ids[:16])
                    except Exception:
                        _fc = str(cached_ids[:16])
                    try:
                        _fp = tok.decode(prompt_ids[:16])
                    except Exception:
                        _fp = str(prompt_ids[:16])
                    _lo = max(0, _common - 8)
                    _hi = min(_lim, _common + 60)
                    try:
                        _div_c = tok.decode(cached_ids[_lo:_hi])
                    except Exception:
                        _div_c = str(cached_ids[_lo:_hi])
                    try:
                        _div_p = tok.decode(prompt_ids[_lo:_hi])
                    except Exception:
                        _div_p = str(prompt_ids[_lo:_hi])
                    _kv_diag(kv_group, len(cached_ids), len(prompt_ids), reuse,
                             len(suffix_ids), _ttft, _total, _common,
                             thread_mismatch[0], _fc, _fp, _div_c, _div_p)
                # 截断轮补齐：max_tokens 截断时模型没有吐出模板会在下一轮补上的
                # assistant 结束 token（如 <|im_end|>）。此时缓存比下一轮 prompt
                # 少 1 token，ArraysCache 又无法 trim → 整段重建。这里主动把结束
                # token eval 进主缓存，使下一轮仍是严格前缀扩展。
                extra_end: List[int] = []
                if persist and completed:
                    end_ids = self._mlx_assistant_end_ids()
                    already = bool(end_ids) and len(gen_ids) >= len(end_ids) \
                        and gen_ids[-len(end_ids):] == end_ids
                    if end_ids and not already:
                        try:
                            out = self._model(
                                mx.expand_dims(mx.array(end_ids), 0), cache)
                            first_out = (
                                out[0] if isinstance(out, tuple) and out else out)
                            if first_out is not None:
                                mx.eval(first_out)
                            try:
                                mx.eval([c.state for c in cache])
                            except Exception:
                                pass
                            extra_end = list(end_ids)
                            logger.info(
                                "LLM: 截断轮已补齐 assistant 结束 token %s",
                                extra_end)
                        except Exception as e:
                            logger.debug(
                                "LLM: 截断轮补齐结束 token 失败（不影响本轮）: %s", e)
                # 无论生成到哪一步（含中途取消）都如实记录缓存对应的 token
                # 序列：命中的话缓存现在覆盖到整个 prompt + 已生成部分。
                # 仅主对话持久化；aux 调用不写，避免污染主对话缓存。
                if persist:
                    self._cache_token_ids = (
                        list(prompt_ids) + gen_ids + extra_end)
                    if completed:
                        self._mlx_gen_history.append(
                            (list(gen_ids), bool(extra_end)))

        def _raw_getter() -> str:
            ids = gen_ref[0] if gen_ref else []
            if not ids:
                return ""
            try:
                return gen_prefix + tok.decode(ids)
            except Exception:
                return ""

        # 本地后端也要报 usage：旧实现三个后端全部发空 dict——HTTP 后端有真实
        # final_usage，本地模型的 tok/s 显示与任何依赖 usage 的计量全部失效。
        # prompt_tokens 用整段 prompt 的 token 数（含 KV 复用部分，语义是
        # 「本轮的输入规模」），completion_tokens 用实际生成数。
        for ev in self._stream_with_producer(
                _produce(), start_in_think=start_in_think, raw_getter=_raw_getter,
                known_tool_names=_registered_tool_names(tools)):
            if ev.type == "done":
                n_gen = len(gen_ref[0]) if gen_ref else 0
                ev.usage = {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": n_gen,
                    "total_tokens": len(prompt_ids) + n_gen,
                    "spec_decode": self._spec_decode_status,
                }
            yield ev

    # ---- GGUF ----
    def _stream_gguf(self, messages, tools, temperature, kv_group: str = "main",
                     enable_thinking: Optional[bool] = None, max_tokens: Optional[int] = None):
        """GGUF 生成入口：优先走「前缀复用」路径，否则退回旧路径。

        复用对持久前缀组（``main`` 主对话 / ``kg`` 构建抽取）且开关打开时
        生效。扩展与**同前缀分叉**都走复用：后者（KG 逐片抽取，system+任务
        说明不变、正文变化）用 ``kv_cache_seq_rm`` 把 KV 裁到公共前缀，只 eval
        正文段；底层不支持部分删除（hybrid/recurrent）时自动退回全量预填充。
        其余 aux 调用与 MLX 的 aux 一次性缓存同款处理：整体 reset 后生成，
        不参与跨轮复用。
        """
        mt = self._max_tokens if max_tokens is None else int(max_tokens)
        # kg 组不受 aux 的 kv_reuse 开关约束（任务内稳定前缀，见 _kv_reuse_enabled）。
        persist = _kv_reuse_enabled(kv_group, self._kv_reuse)
        if persist and self._gguf_fmt is not None:
            try:
                yield from self._stream_gguf_reuse(
                    messages, tools, temperature, max_tokens=mt,
                    enable_thinking=enable_thinking)
                return
            except Exception as e:
                # 复用路径失败不致命：清干净状态后退回旧路径（功能不降级）。
                logger.warning("GGUF 前缀复用失败，退回整轮生成: %s", e)
                try:
                    self._model.reset()
                except Exception:
                    pass
                self._gguf_ids = []
                self._gguf_gen_history = []
                self._gguf_pending_restore = None
        yield from self._stream_gguf_legacy(messages, tools, temperature,
                                            max_tokens, kv_group=kv_group,
                                            enable_thinking=enable_thinking)

    def _stream_gguf_reuse(self, messages, tools, temperature,
                           max_tokens: Optional[int] = None,
                           enable_thinking: Optional[bool] = None):
        """GGUF 跨轮前缀复用：只把**新增**的 token eval 进 llama.cpp 上下文。

        为什么必须自己管（而不是靠 llama-cpp-python 内置的 prefix-match）：
        ``create_chat_completion`` 的 prefix-match 在部分内存实现上不可用
        （会打印 "prefix-match found but partial kv removal not supported"，
        随即 reset 全量重算），实测复用完全不生效、每轮都付全量预填充
        （~2.3s / 1500 token）。这里自己维护上下文：

        * 新 prompt 是已 eval 序列的**严格扩展** → 只 eval 增量（主对话常态）；
        * **同前缀分叉** → 用 ``_gguf_trim_kv`` 把 KV 裁到公共前缀，只 eval
          变化的后缀（KG 逐片抽取：system+任务说明不变、只有正文不同）；
        * 首轮 / 回退 / 底层不支持部分删除 / 超长 → reset 后全量（与 MLX 的
          ArraysCache 不可裁剪退化路径同款）。
        """
        # 双视图历史：把 assistant 消息还原成生成时的逐 token 序列（与 MLX 同款），
        # 否则下轮 prompt 在 assistant 处就分叉、复用直接失效。
        messages = _rebuild_raw_messages(messages)
        if enable_thinking is None:
            prompt, ids = self._gguf_render(
                messages, tools, add_generation_prompt=True)
        else:
            prompt, ids = self._gguf_render(
                messages, tools, add_generation_prompt=True,
                enable_thinking=bool(enable_thinking))
        if not ids:
            raise RuntimeError("GGUF prompt 为空（渲染失败）")

        # aux 调用（同一 Llama 实例的 create_chat_completion）会 reset 掉主
        # 对话上下文。旧实现用后台线程立刻重放，既可能与下一轮主对话抢锁，
        # 也会在用户不再追问时白付一次全量 eval。这里改为**懒恢复**：先把
        # aux 前的真实生成历史接回 splice，再判断新 prompt 是否仍以旧序列为
        # 严格前缀；是才真正 reset + eval 恢复，否就直接全量重建。
        pending = self._gguf_pending_restore
        self._gguf_pending_restore = None
        p_ids: List[int] = []
        if pending is not None:
            p_ids, p_hist = pending
            if p_ids and p_hist is not None:
                self._gguf_ids = list(p_ids)
                self._gguf_gen_history = list(p_hist)
            else:
                p_ids = []
                self._gguf_ids = []
                self._gguf_gen_history = []

        # 用真实生成 token 替换历史 assistant 内容（绕过不可逆的 detokenize→tokenize
        # 与 Qwen 模板重渲染剥离思考前缀），使 ids 成为 cached 的严格扩展、命中 form①。
        # 历史条数与缓存不一致（会话折叠/重置）时清空缓存，退回全量重算而非错拼。
        hist_n = sum(1 for m in messages
                     if isinstance(m, dict) and m.get("role") == "assistant")
        if len(self._gguf_gen_history) != hist_n:
            self._gguf_gen_history = []
        try:
            spliced = self._gguf_splice_assistant_ids(
                ids, prompt, messages, self._gguf_gen_history)
        except Exception as e:  # 拼接失败不应中断生成，退回全量重算
            logger.debug("GGUF splice 跳过: %s", e)
            spliced = None
        if spliced is not None:
            ids = spliced

        # 懒恢复：只有新 prompt 仍是 aux 前缓存的严格前缀时才值得重放。
        if p_ids:
            if len(p_ids) <= len(ids) and ids[:len(p_ids)] == p_ids:
                try:
                    self._model.reset()
                    self._model.eval(p_ids)
                    logger.info(
                        "GGUF KV: 恢复 aux 调用前的主对话缓存（%d token）",
                        len(p_ids))
                except Exception as e:
                    logger.warning("GGUF KV 恢复失败，按全量重建: %s", e)
                    self._gguf_ids = []
                    self._gguf_gen_history = []
            else:
                logger.info(
                    "GGUF KV: 新 prompt 与 aux 前缓存不连续，丢弃待恢复状态")
                self._gguf_ids = []
                self._gguf_gen_history = []

        cached = self._gguf_ids
        # 状态一致性校验：``_gguf_ids`` 记录的是「底层 llama.cpp 上下文里应当
        # 有的 token 数」，而 ``Llama.n_tokens`` 是实际值。后台 aux 调用走
        # create_chat_completion(reset=True)（事实抽取/技能选择/预热复用同一
        # 实例时会发生）、或上一轮被中断/异常，都可能让两者失配而**没有**同步
        # 清空 _gguf_ids。此时若继续按「严格扩展」只 eval 增量，llama.cpp 会
        # 因 pos 与残留 KV（尤其 SWA memory）冲突返回 llama_decode -3，整轮
        # 失败。发现失配就强制退化为全量重建。
        try:
            actual_n = getattr(self._model, "n_tokens", None)
        except Exception:
            actual_n = None
        if cached and isinstance(actual_n, int) and actual_n != len(cached):
            logger.warning(
                "GGUF KV 状态失配（n_tokens=%d, cached=%d），整体重建",
                actual_n, len(cached))
            cached = []
        # 长会话护栏：缓存随会话线性增长（每层每 token 都要留 KV）。超过
        # _KV_MAX_TOKENS 直接丢弃旧 KV、整体重建——与 MLX 的同款护栏一致，
        # 避免 C++ context 的 KV 无上限膨胀（n_ctx 容量保护只在接近上限时才
        # 触发，这里提前一道硬上限，超长会话也只付一次全量预填充）。
        if cached and len(cached) > _KV_MAX_TOKENS:
            cached = []
        common = 0
        if cached:
            lim = min(len(cached), len(ids))
            while common < lim and cached[common] == ids[common]:
                common += 1
        if cached and common == len(cached) and common < len(ids):
            suffix = ids[common:]      # 严格扩展 → 只 eval 增量
            reuse_n = common
        elif (cached and common == len(ids) and common < len(cached)
              and self._gguf_trim_kv(common)):
            # 新 prompt 是缓存的前缀（回滚 / 重试）：裁掉已生成尾部，
            # 无需再 eval 任何 token。旧实现只认「严格扩展」，这种场景
            # 会走全量 reset——与 can_rewind_kv 的判断不一致。
            suffix = []
            reuse_n = common
        elif (cached and 0 < common < len(ids)
              and common < len(cached) and self._gguf_trim_kv(common)):
            # 同前缀分叉（KG 逐片抽取：system+任务说明相同、只有正文不同）
            # → 把 KV 裁回公共前缀，只 eval 变化的正文段。
            suffix = ids[common:]
            reuse_n = common
        else:
            suffix = ids               # 首轮 / 分叉 / 回退 → 全量
            reuse_n = 0
            self._model.reset()
        logger.info(
            "GGUF KV: cached=%d prompt=%d reuse=%d eval=%d",
            len(cached), len(ids), reuse_n, len(suffix))
        if reuse_n == 0 and len(ids) > 1000:
            # 全量预填充是本模型唯一的秒级卡顿来源，必须让用户/排查者看得见：
            # 命中复用时每轮只 eval 十余个 token（~15ms），退化则要按
            # ~900 tok/s 重算整个 system+tools（真实配置 5k+ token ≈ 6s）。
            logger.warning(
                "GGUF KV: 本轮全量预填充 %d token（约数秒），常见原因："
                "系统提示预热未命中 / 历史窗口变化 / 上下文容量保护触发",
                len(ids))

        # 上下文容量保护：prompt + 生成上限超出 n_ctx 时必须全量重来（reset
        # 后从 0 开始），否则 llama.cpp 会在 eval 时截断/报错。
        try:
            n_ctx = int(self._model.n_ctx())
        except Exception:
            n_ctx = 0
        if n_ctx and len(ids) + 64 > n_ctx:
            logger.warning("GGUF: prompt(%d) 接近 n_ctx(%d)，整体重建",
                           len(ids), n_ctx)
            self._model.reset()
            suffix = ids
            reuse_n = 0

        # 分块预填充：整段 eval 大 prompt（数千 token）期间 UI 完全静默，
        # 用户只能干等（全量重建 ~6s 是本地模型最大的单点沉默）。按 1024
        # token 分块并在块间发进度日志（进 UI 日志面板），让「正在读题」可见。
        # 分块对 llama.cpp 的 KV 结果与整段 eval 等价（位置编码按绝对位置）。
        _CHUNK = 1024
        t_prefill = time.time()
        try:
            if not suffix:
                # 回滚到缓存的严格前缀：KV 已裁剪到位，无需再 eval。
                pass
            elif len(suffix) <= _CHUNK:
                self._model.eval(suffix)
                if len(suffix) > 512:
                    logger.info("GGUF prefill: %d token（%.2fs）",
                                len(suffix), time.time() - t_prefill)
            else:
                done_n = 0
                while done_n < len(suffix):
                    piece = suffix[done_n:done_n + _CHUNK]
                    self._model.eval(piece)
                    done_n += len(piece)
                    logger.info("GGUF prefill: %d/%d token（%.1fs）…",
                                done_n, len(suffix), time.time() - t_prefill)
        except Exception as e:
            # 兜底：即使状态校验通过，llama.cpp 仍可能因 SWA memory 残留等
            # 内部状态不一致在 decode 时返回 -3。彻底 reset 后全量重建，保证
            # 本轮仍能正常产出；否则异常冒到 kernel，会在「首个 chunk 之前」
            # 触发重试 N 次仍失败，用户看到的就是「报错、无法运行」。
            logger.warning("GGUF eval 失败(%s)，reset 后全量重建", e)
            try:
                self._model.reset()
            except Exception:
                pass
            self._model.eval(ids)
            reuse_n = 0
        self._gguf_ids = list(ids)

        start_in_think = _prompt_endswith_think_open(prompt)
        stop_ids = self._gguf_stop_ids()
        gen_ids: List[int] = []
        mt = self._max_tokens if max_tokens is None else int(max_tokens)

        def _produce():
            t0 = time.time()
            first_ts: List[Optional[float]] = [None]
            stop_id: Optional[int] = None
            for _ in range(max(1, int(mt))):
                tok_id = self._model.sample(
                    top_k=self._top_k, top_p=self._top_p,
                    min_p=self._min_p, temp=temperature,
                    repeat_penalty=self._repetition_penalty or 1.0,
                )
                if tok_id in stop_ids or self._gguf_is_eog(tok_id):
                    stop_id = int(tok_id)
                    break
                # 上下文容量：prompt + 已生成 token 逼近 n_ctx 时停手
                # （llama.cpp 溢出会报错或静默截断）。
                if n_ctx and len(ids) + len(gen_ids) >= n_ctx - 8:
                    logger.warning("GGUF: 上下文将满（%d/%d），停止生成",
                                   len(ids) + len(gen_ids), n_ctx)
                    break
                gen_ids.append(tok_id)
                if first_ts[0] is None:
                    first_ts[0] = time.time() - t0
                # 增量解码：只带最近少量前文，避免多字节字符在 token 边界被
                # 拆坏（一个 UTF-8 字符最多跨 3~4 个 token，8 个足够）。
                # 旧实现传 gen_ids[:-1] 全量历史，每轮做 O(n) 拷贝，长回答
                # 退化为 O(n²)；实测对 detokenize 结果无影响。
                prev = ids[-8:] + gen_ids[-8:]
                try:
                    piece = self._model.detokenize([tok_id], prev_tokens=prev)
                except TypeError:  # 旧版 detokenize 无 prev_tokens 参数
                    piece = self._model.detokenize([tok_id])
                # detokenize 返回 bytes（llama.cpp 原始接口）
                if isinstance(piece, (bytes, bytearray)):
                    piece = bytes(piece).decode("utf-8", errors="ignore")
                if piece:
                    yield piece
                self._model.eval([tok_id])
            # 生成结束：上下文 = prompt + 已生成 token + assistant 结束 token。
            # 模板会在下一轮 assistant 内容后补 <|im_end|> 等结束 token，但
            # 采样循环在 stop/EOG 上 break、没有把它 eval 进上下文。补上后下一轮
            # prompt 才是严格前缀扩展（hybrid/recurrent 也不用全量重建）。
            end_id = stop_id
            if end_id is None:
                try:
                    eos = self._model.token_eos()
                    if isinstance(eos, int) and eos >= 0:
                        end_id = int(eos)
                except Exception:
                    end_id = None
            if end_id is not None and end_id >= 0:
                try:
                    self._model.eval([end_id])
                    self._gguf_ids = list(ids) + gen_ids + [end_id]
                except Exception as e:
                    logger.debug("GGUF: 补齐 assistant 结束 token 失败: %s", e)
                    self._gguf_ids = list(ids) + gen_ids
            else:
                self._gguf_ids = list(ids) + gen_ids
            # 记录本轮真实生成 token（client 采样得到，非 round-trip），供下一轮
            # 把重渲染的历史 assistant 内容替换回来，维持 form① 跨轮严格前缀命中。
            # 注意不含结束 token：raw_content 必须保持模型实际生成的内容，模板
            # 会自己补结束 token；若把合成 end 也放进来，会出现重复结束标记。
            self._gguf_gen_history.append(list(gen_ids))

        # 模板在 assistant 起始标记后预置的片段（<think>\n\n</think>\n\n 等）。
        # raw_content 必须带上它：下轮渲染中间轮 assistant 消息时模板才会生成
        # 与「生成时」逐 token 一致的序列，跨轮前缀才对得上（实测不带时只能
        # 对齐 1512/1576，带上后 1576/1576 全对齐）。与 MLX 的 _raw_getter
        # 同款处理。
        gen_prefix = _assistant_prompt_prefix(prompt) if prompt else ""

        def _raw_getter() -> str:
            if not gen_ids:
                return ""
            try:
                raw = self._model.detokenize(gen_ids)
                if isinstance(raw, (bytes, bytearray)):
                    raw = bytes(raw).decode("utf-8", errors="ignore")
                return (gen_prefix + raw) if raw else ""
            except Exception:
                return ""

        for ev in self._stream_with_producer(
                _produce(), start_in_think=start_in_think,
                raw_getter=_raw_getter,
                known_tool_names=_registered_tool_names(tools)):
            if ev.type == "done":
                ev.usage = {
                    "prompt_tokens": len(ids),
                    "completion_tokens": len(gen_ids),
                    "total_tokens": len(ids) + len(gen_ids),
                    # KV 命中可观测：内核据此把 reuse/eval 推到 UI 日志，
                    # 用户报「慢」时无需翻 /tmp/base-agent-kv.log。
                    "kv_reuse": reuse_n,
                    "kv_eval": len(suffix),
                }
            yield ev

    def _gguf_trim_kv(self, keep: int) -> bool:
        """把 llama.cpp 上下文的 KV 裁到前 ``keep`` 个 token。

        仅「同前缀分叉」场景需要（KG 逐片抽取：system+任务说明不变，只有
        切片正文变化）。``Llama.eval`` 只能 append，必须显式删掉分叉点之后的
        KV 并对齐 ``n_tokens``，下一轮 eval 才会从正确位置/位置编码续算。

        底层不支持部分删除时（hybrid / recurrent 内存，llama.cpp 会打印
        partial kv removal not supported）返回 False，调用方退回 reset +
        全量预填充——功能不受影响，只是该模型拿不到增量收益。
        """
        if self._gguf_trim_supported is False:
            return False
        if getattr(self._model, "_is_recurrent", False) or getattr(
                self._model, "_is_hybrid", False):
            self._gguf_trim_supported = False
            logger.info(
                "GGUF KV: 当前模型为 hybrid/recurrent 内存，部分裁剪不可用"
                "（退回全量预填充）")
            return False
        try:
            ctx = getattr(self._model, "_ctx", None)
            rm = getattr(ctx, "kv_cache_seq_rm", None)
            if not callable(rm) or keep <= 0:
                self._gguf_trim_supported = False
                return False
            if not bool(rm(-1, int(keep), -1)):
                self._gguf_trim_supported = False
                logger.info(
                    "GGUF KV: 底层 kv_cache_seq_rm 不支持部分删除"
                    "（退回全量预填充）")
                return False
            # 底层 KV 已裁到 keep，同步 Python 侧游标；eval 内部的
            # kv_cache_seq_rm(-1, n_tokens, -1) 随之变成 no-op。
            self._model.n_tokens = int(keep)
            self._gguf_trim_supported = True
            return True
        except Exception as e:
            self._gguf_trim_supported = False
            logger.debug("GGUF KV 部分裁剪失败: %s", e)
            return False

    def _gguf_stop_ids(self) -> set:
        """GGUF 生成终止 token 集合（EOS；模板的 EOG 在采样循环里按 vocab 判定）。"""
        ids: set = set()
        fn = getattr(self._model, "token_eos", None)
        if callable(fn):
            try:
                ids.add(int(fn()))
            except Exception:
                pass
        return ids

    def _onnx_zero_past(self, name: str):
        """按声明的输入形状构造「空 past」张量（past 序列长度维 = 0）。

        标准 optimum 导出布局 ``[batch, n_heads, past_len, head_dim]`` → 序列
        维在 axis=2；其余符号维按 1 处理（batch/heads 维度取 1 不影响正确性，
        ORT 会按广播/实际 past 长度校验）。
        """
        import numpy as np
        for inp in self._session.get_inputs():
            if inp.name != name:
                continue
            dims = []
            for i, d in enumerate(inp.shape or []):
                if isinstance(d, str):
                    dims.append(0 if i == 2 else 1)
                else:
                    try:
                        dims.append(int(d))
                    except Exception:
                        dims.append(1)
            try:
                return np.zeros(dims, dtype=np.float32)
            except Exception:
                return np.zeros((1, 1, 0, 1), dtype=np.float32)
        return np.zeros((1, 1, 0, 1), dtype=np.float32)

    def _gguf_is_eog(self, tok_id: int) -> bool:
        """llama.cpp 的「生成结束」判定（含 <|im_end|> / <|endoftext|> 等）。"""
        try:
            import llama_cpp
            vocab = getattr(self._model, "vocab", None)
            if vocab is None or not hasattr(llama_cpp, "llama_vocab_is_eog"):
                return False
            return bool(llama_cpp.llama_vocab_is_eog(vocab, tok_id))
        except Exception:
            return False

    def _stream_gguf_legacy(self, messages, tools, temperature,
                            max_tokens: Optional[int] = None,
                            kv_group: str = "main",
                            enable_thinking: Optional[bool] = None):
        """旧路径：整轮生成（无跨轮复用）。

        ``tools=None`` 且已有 chat formatter 时，用自渲染 prompt +
        ``create_completion``（token ids 直接喂入）以透传 ``enable_thinking``；
        有工具时仍走 ``create_chat_completion``，保留原生结构化 tool_calls。
        """
        # 旧路径每轮 reset（create_chat_completion → generate(reset=True)），
        # 预填/复用状态不再有效 → 清空，避免下轮拿过期序列做前缀判断。
        # aux 调用（事实抽取/技能选择/预热）与主对话复用**同一 Llama 实例**时，
        # 这里显式 reset 一次，把手动 eval 留下的 KV（尤其 SWA memory）清干净，
        # 否则 create_chat_completion 自己可能在 decode 时报 llama_decode -3。
        #
        # aux 场景下主对话的跨轮 KV（_gguf_ids 预填的 system+tools，数千 token
        # ≈ 数秒）会随 reset 一起被冲掉。事后在后台把它**重放回上下文**：
        # 用户隔一会儿再问时首轮即可命中前缀（否则必然全量预填充）。重放走
        # 非阻塞抢锁——主对话正在生成就放弃（它结束时 KV 反正会被重建）。
        is_aux = not _persist_kv_group(kv_group)
        prev_ids = list(self._gguf_ids) if is_aux else []
        prev_hist = list(self._gguf_gen_history) if is_aux else []
        self._gguf_ids = []
        self._gguf_gen_history = []
        try:
            self._model.reset()
        except Exception:
            pass
        mt = self._max_tokens if max_tokens is None else int(max_tokens)
        # create_chat_completion 不暴露 enable_thinking。辅助任务（tools=None）
        # 改用自己渲染的 prompt + create_completion，才能把「关闭思考」真正
        # 传给 Qwen3 系模板；有工具时仍走原生 chat_completion（保留结构化
        # tool_calls 解析）。
        use_prompt = (not tools) and (self._gguf_fmt is not None)
        prompt_text = None
        prompt_ids = None
        if use_prompt:
            eff_think = (self._enable_thinking if enable_thinking is None
                         else bool(enable_thinking))
            prompt_text, prompt_ids = self._gguf_render(
                messages, None, add_generation_prompt=True,
                enable_thinking=eff_think)
            if not prompt_text and not prompt_ids:
                use_prompt = False
        if use_prompt:
            create = getattr(self._model, "create_completion", None)
            if create is None:
                use_prompt = False
        if not use_prompt:
            create = getattr(self._model, "create_chat_completion", None)
            if create is None:
                raise RuntimeError(
                    "llama-cpp-python 版本过旧，缺少 create_chat_completion")
        sampling: Dict[str, Any] = {}
        if self._top_p:
            sampling["top_p"] = self._top_p
        if self._top_k:
            sampling["top_k"] = self._top_k
        if self._min_p:
            sampling["min_p"] = self._min_p
        if self._repetition_penalty and self._repetition_penalty != 1.0:
            sampling["repeat_penalty"] = self._repetition_penalty
        if use_prompt:
            kwargs: Dict[str, Any] = {
                # 传 token ids 而非字符串：避免 create_completion 再 tokenize
                # 一次（可能补 BOS / 空格），保证与模板渲染逐 token 一致。
                "prompt": list(prompt_ids) if prompt_ids else prompt_text,
                "temperature": temperature,
                "max_tokens": mt,
                "stream": True,
                **sampling,
            }
        else:
            kwargs = {
                "messages": messages,
                "temperature": temperature,
                "max_tokens": mt,
                "stream": True,
                **sampling,
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"

        splitter = _ThinkSplitter()
        full: List[str] = []
        self._partial_raw_parts = full
        calls_acc: Dict[int, Dict[str, Any]] = {}
        for chunk in create(**kwargs):
            choices = (chunk.get("choices") or []) if isinstance(chunk, dict) else []
            if not choices:
                continue
            if use_prompt:
                # create_completion 的流式块是 choices[0].text。
                text = choices[0].get("text") or ""
                if text:
                    full.append(text)
                    for kind, seg in splitter.feed(text):
                        if seg:
                            yield StreamEvent(kind, content=seg)
                continue
            delta = choices[0].get("delta", {}) or {}
            rc = delta.get("reasoning_content")
            if rc:
                # 思考文本也进 full：模型常把工具调用写在思考里（正文为空），
                # 只解析 content 会把这类调用整体丢掉 → 内核空转退出。
                full.append(rc)
                yield StreamEvent("reasoning", content=rc)
            ct = delta.get("content")
            if ct:
                full.append(ct)
                for kind, seg in splitter.feed(ct):
                    if seg:
                        yield StreamEvent(kind, content=seg)
            for tc in delta.get("tool_calls", []) or []:
                idx = int(tc.get("index", 0) or 0)
                slot = calls_acc.setdefault(idx, {
                    "id": f"local_call_{idx}", "type": "function",
                    "function": {"name": "", "arguments": ""},
                })
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function", {}) or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
        for kind, seg in splitter.flush():
            if seg:
                yield StreamEvent(kind, content=seg)
        calls_acc_list = [calls_acc[k] for k in sorted(calls_acc)]
        # 流被截断时会出现空名字槽位；丢弃后回退到文本解析，而不是把
        # 「未知工具」发给 dispatcher 反复失败。
        calls_acc_list = [
            c for c in calls_acc_list
            if ((c.get("function") or {}).get("name") or "").strip()]
        if not calls_acc_list:
            text = "".join(full)
            calls_acc_list = parse_tool_calls(
                text, _registered_tool_names(tools))
        # 收尾再归位：create_chat_completion 结束后 Llama.n_tokens 停在 aux
        # prompt+生成的长度，与 _gguf_ids=[] 不一致。复位后下轮主对话（无论走
        # 复用还是 preload）都从干净上下文开始，不会因状态错位触发 -3。
        try:
            self._model.reset()
        except Exception:
            pass
        if is_aux and prev_ids:
            # 懒恢复：不在这里起后台线程重放（会与下一轮主对话抢锁、且在
            # 用户不再追问时白付一次全量 eval）。记录状态，等下一次主对话
            # 真正到来且新 prompt 仍以旧序列为前缀时再恢复。
            self._gguf_pending_restore = (list(prev_ids), list(prev_hist))
            logger.info(
                "KV: aux 调用后将主对话缓存标记为待恢复（%d token）",
                len(prev_ids))
        # raw_content 供内核识别「输出了调用但解析失败」（GGUF 的 KV 重建不走
        # _rebuild_raw_messages，带上不会有副作用）。
        yield StreamEvent("done", tool_calls=calls_acc_list, usage={},
                          raw_content="".join(full))

    # ---- ONNX ----
    def _stream_onnx(self, messages, tools, temperature, kv_group: str = "main",
                     enable_thinking: Optional[bool] = None, max_tokens: Optional[int] = None):
        import numpy as np
        # ONNX 走 transformers 的 AutoTokenizer 本身；旧实现照搬 MLX 的
        # ``getattr(tok, "tokenizer", tok)`` 会拿到不可调用的 Rust Tokenizer
        # （连 apply_chat_template 都没有）——按能力取值。
        from .tokenizer_compat import hf_tokenizer as _hf_tok
        # 双视图历史：与 MLX/GGUF 同款，把 assistant 消息还原成生成时的逐 token
        # 序列，跨轮 KV（past）续算的前缀才对得上。
        messages = _rebuild_raw_messages(messages)
        mt = self._max_tokens if max_tokens is None else int(max_tokens)
        tok = self._tokenizer
        hf = _hf_tok(tok)
        prompt = hf.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        ids = hf(prompt, return_tensors="np", add_special_tokens=False)["input_ids"][0]
        # 通用 KV-cache decoder 循环：输入 input_ids + attention_mask +
        # past_key_values，输出 logits + present_key_values。没有 ONNX LLM 模型
        # 可测，仅实现标准布局；遇到不同导出格式会给出明确报错。
        # KV 前缀续算（与 MLX 同源）：past 只有在「新 prompt 是旧 prompt 的
        # 延长」时可复用，且只需喂**新增的那一段**。旧实现每轮都喂整段新
        # prompt 却带着上一轮的 past → 历史被重复计入（第二轮起生成与
        # prompt 错位）；且 past 只增不减，会话越长 KV 张量越大（无界）。
        ids_list = [int(x) for x in ids]
        prev_ids = getattr(self, "_onnx_prompt_ids", None)
        if (prev_ids and len(ids_list) > len(prev_ids)
                and ids_list[:len(prev_ids)] == prev_ids):
            feed_ids = ids_list[len(prev_ids):]
        else:
            # 序列不再对齐（换了会话/回滚/提示词改写）→ 丢弃旧 KV
            feed_ids = ids_list
            self._past = {}
        self._onnx_prompt_ids = ids_list
        input_ids = np.array([feed_ids], dtype=np.int64)
        full: List[str] = []
        self._partial_raw_parts = full
        generated: List[int] = []
        # 同 MLX：模板可能已把 <think> 预填进生成提示（见 _stream_mlx 注释）。
        splitter = _ThinkSplitter(
            start_in_think=_prompt_endswith_think_open(prompt))
        # past / present 输入名在会话生命周期内不变，循环外探测一次即可
        # （旧实现每轮 get_inputs()，纯浪费）。
        kv_inputs = [i.name for i in self._session.get_inputs()
                     if i.name.startswith("past_key_values")]
        # EOS 归一：tokenizer 可能给 None（无 EOS）或 list（多个 EOS）。
        # 旧写法 `next_id in (hf.eos_token_id,)` 在 None/list 下永假——
        # 生成只能靠 max_tokens 截断，尾部接无关 token。
        _eos = hf.eos_token_id
        _eos_ids = (set(_eos) if isinstance(_eos, (list, tuple))
                    else ({_eos} if _eos is not None else set()))
        # 已写入 past 的 token 数（用于拼 attention_mask/position_ids 的全长）。
        # 只喂增量时，标准导出要求 attention_mask 覆盖 past+new 全长，否则
        # 注意力会被算在错位的位置上。
        reused = feed_ids is not ids_list
        kv_len = getattr(self, "_onnx_kv_len", 0) if reused else 0
        # past 状态不完整（复用被判定成立却缺部分 past 张量）→ 整体重建，
        # 宁可慢也不要拿错位的 KV 续算。
        if kv_inputs and kv_len > 0 and any(n not in self._past for n in kv_inputs):
            logger.warning("ONNX: past 状态不完整，丢弃重建")
            self._past = {}
            kv_len = 0
            feed_ids = ids_list
            input_ids = np.array([feed_ids], dtype=np.int64)
        for _ in range(mt):
            feeds = {"input_ids": input_ids}
            # 按需补 attention_mask / position_ids：导出格式差异大，只喂会话
            # 真正声明的输入（旧实现只喂 input_ids+past，带 attention_mask 的
            # 导出会直接 Missing Input 报错）。
            for inp in self._session.get_inputs():
                n = inp.name
                if n in feeds:
                    continue
                if n == "attention_mask":
                    feeds[n] = np.ones((1, kv_len + int(input_ids.shape[1])),
                                       dtype=np.int64)
                elif n == "position_ids":
                    feeds[n] = np.arange(
                        kv_len, kv_len + int(input_ids.shape[1]),
                        dtype=np.int64)[None, :]
            # past 输入：很多导出把它们列为**必需**输入，首轮没有历史时必须喂
            # 「空 past」（序列长度 0），否则 ORT 直接 Missing Input 报错。
            if kv_inputs:
                for n in kv_inputs:
                    # 同 logits：数组不能参与 ``or``（空数组/多元素数组都会抛
                    # "truth value ... is ambiguous"），必须用 is None 判断。
                    pv = self._past.get(n)
                    feeds[n] = pv if pv is not None else self._onnx_zero_past(n)
            # 输出必须按 **name** 建键：旧实现 dict(zip(get_outputs(), run()))
            # 的 key 是 NodeArg 对象，outs.get("logits") 恒落空、退化成取第一个
            # 输出——若导出把 present.* 排在 logits 前，采样直接拿到 KV 张量。
            outs = {o.name: v for o, v in
                    zip(self._session.get_outputs(), self._session.run(None, feeds))}
            # 注意：不能用 ``outs.get("logits") or next(...)``——对 numpy 数组
            # 求真假会抛 "truth value of an array ... is ambiguous"。
            logits = outs.get("logits")
            if logits is None:
                logits = next(iter(outs.values()))
            next_id = self._sample(np.asarray(logits)[0, -1])
            if next_id in _eos_ids:
                break
            # 解码增量 token
            piece = hf.decode([next_id])
            full.append(piece)
            for kind, seg in splitter.feed(piece):
                if seg:
                    yield StreamEvent(kind, content=seg)
            generated.append(next_id)
            kv_len += int(input_ids.shape[1])
            input_ids = np.array([[next_id]], dtype=np.int64)
            # present → 下一轮 past
            for o in self._session.get_outputs():
                if o.name.startswith("present"):
                    self._past[o.name.replace("present", "past_key_values", 1)] = outs[o.name]
        # 已写入 past 的长度 = 本轮 prompt 段 + 生成段（供下轮拼 mask/position）
        self._onnx_kv_len = kv_len
        for kind, seg in splitter.flush():
            if seg:
                yield StreamEvent(kind, content=seg)
        # 关键：past 里含**本轮生成**的 token，下轮 prompt 必须建立在
        # 「prompt + 已生成」之上才对得上前缀。旧实现只记 prompt 段，第二轮
        # 起会把 assistant 那段重复喂一遍（与注释里说要修掉的错误同款）。
        self._onnx_prompt_ids = ids_list + generated
        # 本地后端补 usage（见 _stream_mlx 同款注释）
        n_prompt = int(len(ids))
        # raw_content：与 MLX 同款，供下轮重建「生成时」的逐 token 序列
        # （含 think 标签与工具调用 XML）。
        try:
            raw = hf.decode(generated) if generated else ""
        except Exception:
            raw = ""
        yield StreamEvent("done", tool_calls=parse_tool_calls(
                          "".join(full), _registered_tool_names(tools)),
                          raw_content=raw,
                          usage={"prompt_tokens": n_prompt,
                                 "completion_tokens": len(generated),
                                 "total_tokens": n_prompt + len(generated)})

    def _sample(self, logits_np: "np.ndarray") -> int:
        import numpy as np
        t = self._temperature
        if t <= 0:
            return int(np.argmax(logits_np))
        # 温度缩放 + top_k + top_p（numpy 自实现）
        logits = logits_np.astype(np.float64) / max(t, 1e-6)
        # top_k 必须按实际词表裁剪：小词表/裁剪过的 logits 上
        # ``[-self._top_k]`` 会 IndexError（小模型与部分导出会命中）。
        k = min(int(self._top_k), int(logits.shape[-1])) if self._top_k > 0 else 0
        if k > 0:
            kth = np.sort(logits)[-k]
            logits = np.where(logits >= kth, logits, -np.inf)
        logits -= logits.max()
        exp = np.exp(logits)
        probs = exp / exp.sum()
        if self._top_p < 1.0:
            order = np.argsort(-probs)
            cum = np.cumsum(probs[order])
            keep = order[cum <= self._top_p]
            mask = np.zeros_like(probs, dtype=bool)
            mask[keep] = True
            probs = np.where(mask, probs, 0.0)
            s = probs.sum()
            if s > 0:
                probs = probs / s
        return int(np.random.choice(len(probs), p=probs))

    # ------------------------------------------------------------------
    def name(self) -> str:
        base = os.path.basename(self._path.rstrip("/")) or self._path
        return f"local:{self._backend}:{base}"

    def preload_system_kv(self, system_prompt: str, tools=None) -> None:
        """在生成线程内预填系统提示 KV，使首句只需预填短用户消息。

        必须在**真实生成所在的线程**调用（MLX 缓存按创建线程的 GPU stream 隔离）：
        缓存创建线程与首句生成线程一致，首句才不会因「跨线程」被判丢弃、退回
        全量预填充。只做前向、不解码，因此缓存精确等于系统提示 token 序列；
        首句 prompt = 系统提示 + 用户消息 时 form ① 命中（need=0，无需裁剪）。
        GGUF 同款：把系统提示 token eval 进 llama.cpp 上下文（首句 prompt 是
        它的严格扩展 → 只 eval 用户那一段）。失败不致命（退化成首句全量预填充）。
        """
        if self._backend == "gguf":
            self._preload_gguf_system(system_prompt, tools)
            return
        if self._backend != "mlx":
            return
        if not self._kv_reuse:
            return        # 开关关闭 → 不做预填（每轮全量）
        import mlx.core as mx
        with self._gen_lock:
            self._ensure_model()
            if self._model is None:
                return
            # 同线程已预填过则跳过，避免重复前向。
            if self._mlx_cache is not None and self._kv_thread == threading.get_ident():
                return
            try:
                tok = self._tokenizer
                messages = [{"role": "system", "content": system_prompt}]
                try:
                    prompt = tok.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=False,
                        tools=tools if tools else None,
                        enable_thinking=self._enable_thinking,
                    )
                except Exception:
                    prompt = tok.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=False,
                    )
                prompt_ids = tok.encode(prompt)
                # 与 _stream_mlx 重建时同源：标准 KV 层按 INT8 量化，避免
                # 预填的 system 段（最长、最占显存）仍是 f16，导致量化开关
                # 在首轮会话里实际没生效。
                cache = self._make_prompt_cache()
                # 仅前向、不解码：把系统提示的 KV 写进 cache，不追加生成 token。
                out = self._model(mx.expand_dims(mx.array(prompt_ids), 0), cache)
                if isinstance(out, tuple) and len(out) >= 2:
                    cache = out[1]
                # MLX 是惰性求值：上面的前向只构建了计算图，不 mx.eval 就一个
                # token 都不会真正算——KV 全是懒数组，首句 stream_generate 第一次
                # 求值时才把 1400+ token 的 prefill 整体补算（实测 preload 0.0s、
                # 首句 TTFT 4.5s 里含全部 prefill），预热完全白做。求值 logits 会
                # 级联算出所有层的 KV（cache 里的 k/v 都是 logits 的依赖中间量），
                # 把这笔成本在启动空闲期一次性付清。
                first = out[0] if isinstance(out, tuple) and len(out) > 0 else out
                if first is not None:
                    mx.eval(first)
                self._mlx_cache = cache
                self._cache_token_ids = list(prompt_ids)
                self._kv_thread = threading.get_ident()
                logger.info("LLM: 系统提示 KV 已预热（%d token，线程 %d）",
                            len(prompt_ids), self._kv_thread)
            except Exception as e:
                logger.warning("系统提示 KV 预热失败(忽略): %s", e)
                self._mlx_cache = None
                self._cache_token_ids = []
                self._kv_thread = None

    def set_draft_source(self, client: "Optional[LocalLLMClient]") -> None:
        """把辅助模型 client 设为投机解码的草稿源（复用其已加载权重，不另起草稿）。

        仅主模型 client 调用；辅助模型 client 自身不应设。传入 None 关闭投机解码
        （退化为普通自回归生成）。线程安全：本方法只改一个引用，真正的 draft_model
        在 ``_stream_mlx`` 生成时惰性取值。
        """
        self._draft_source = client
        if client is None:
            self._spec_decode_status = "off"

    def can_rewind_kv(self) -> bool:
        """当前缓存能否安全地“回退一轮历史”（trim 掉末尾已生成 token）。

        内核在空回复/工具格式错误等重试路径上会决定「回滚重写历史」还是
        「保留本轮、追加纠正」。前者只有缓存可裁剪时才便宜：
          * MLX：标准/量化 KV 可 trim；Qwen3.5 的 ArraysCache 不可；
          * GGUF：hybrid/recurrent 或底层无 kv_cache_seq_rm 时不可；
          * ONNX：past 只能追加，回退需要整体 reset。
        返回 False 时，内核应改用 append-only 纠正，避免全量 prefill。
        """
        if self._backend == "mlx":
            if self._mlx_cache is None or not self._cache_token_ids:
                return True
            try:
                from mlx_lm.models.cache import can_trim_prompt_cache
                return bool(can_trim_prompt_cache(self._mlx_cache))
            except Exception:
                return False
        if self._backend == "gguf":
            if not self._gguf_ids or self._model is None:
                return True
            if self._gguf_trim_supported is False:
                return False
            if getattr(self._model, "_is_recurrent", False) or getattr(
                    self._model, "_is_hybrid", False):
                return False
            ctx = getattr(self._model, "_ctx", None)
            return callable(getattr(ctx, "kv_cache_seq_rm", None))
        if self._backend == "onnx":
            return not bool(self._past)
        return True

    def invalidate_kv_cache(self) -> None:
        """丢弃跨轮 KV 缓存。

        缓存在这些时刻必须失效，否则会拿「对应旧历史」的 KV 去续算新 prompt
        （前缀对不上时会被检测到并重建，但对得上的**错位**情形会静默生成乱码）：
          * 会话重置 / 新建会话；
          * 上下文收缩改写了历史（L3 折叠把旧轮次换成摘要）；
          * 用户中途取消生成（本轮只生成了一半，历史与缓存中段不一致）。
        """
        if self._mlx_cache is not None or self._cache_token_ids:
            logger.info("LLM: KV cache invalidated")
        self._mlx_cache = None
        self._cache_token_ids = []
        self._mlx_gen_history = []
        self._kv_thread = None
        # GGUF：上下文里已 eval 的 token 序列失效（llama.cpp 的 KV 在 C++
        # context 里，必须显式 reset，否则下轮会拿旧上下文续算）。
        if self._backend == "gguf" and self._model is not None:
            try:
                self._model.reset()
            except Exception:
                pass
        self._gguf_ids = []
        self._gguf_gen_history = []
        self._gguf_pending_restore = None
        # ONNX 的 past_key_values 同样必须失效（会话重置/取消后不能拿旧 KV 续算）
        self._past = {}
        # ONNX 侧记录「past 对应的 prompt」，一并失效（见 _stream_onnx）
        self._onnx_prompt_ids = None
        self._onnx_kv_len = 0
        # 历史已被改写：渲染缓存里的旧 prompt 不再有复用价值（key 也会变，
        # 但显式清掉避免长会话残留）。
        self._prompt_cache.clear()

    def close(self) -> None:
        # 释放大块权重：引用置空，等待 GC。会话级 ORT session 亦可析构。
        self.invalidate_kv_cache()
        # GGUF：llama.cpp 的上下文/权重在 C++ 侧，主动 close() 比等 GC 更
        # 及时——切换模型时避免新旧两份 GPU buffer 同时存在。
        if self._backend == "gguf" and self._model is not None:
            close = getattr(self._model, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
        self._model = None
        self._session = None
        self._tokenizer = None
        self._gguf_fmt = None
        self._gguf_fmt_sys = None
        self._gguf_boundary_fix = None
        self._gguf_trim_supported = None
        self._mlx_end_ids = None
        self._spec_decode_status = "off"
        self._loaded = False
        # MLX 有独立的 Metal 缓冲池：权重 del 后只是回到池里、不立刻还给系统——
        # 必须显式 gc.collect() + mx.clear_cache() 才能真正回收统一内存。
        # 否则「同步前卸载对话模型」形同虚设：引用清空了，但 ~3GB 权重仍在物理
        # 内存，16GB 机器上同步峰值照旧冲高。只 MLX 后端需要这一步；ONNX 后端
        # 靠 session=None + gc 即可，clear_cache 对 ORT 无副作用也不必要。
        # 已加载的其它 MLX 模型（嵌入/重排）仍被引用，clear_cache 只回收「已无
        # 引用」的缓冲，不会误伤它们。
        if self._backend == "mlx":
            try:
                import gc
                import mlx.core as mx
                gc.collect()
                mx.clear_cache()
            except Exception:
                pass
