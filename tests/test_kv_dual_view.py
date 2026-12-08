"""双视图历史（content / raw_content）的契约测试。

这两条契约是本地 MLX 后端跨轮 KV 复用的前提，且必须保证对 HTTP 后端零影响：
  * 本地后端读 ``raw_content``，把它还原成「生成时的逐 token 序列」；
  * HTTP 后端必须把 ``raw_content`` 剥掉再发往远端。

本文件不加载模型，只验证纯函数与消息形状。
"""
from __future__ import annotations

import sys
import os

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent.llm_client import _strip_raw_content  # noqa: E402
from agent.local.llm import (  # noqa: E402
    _assistant_prompt_prefix,
    _rebuild_raw_messages,
)


# ---------------------------------------------------------------------------
# 本地后端：raw_content → 忠实于生成的形状
# ---------------------------------------------------------------------------

def test_rebuild_uses_raw_as_content():
    """带 raw_content 的 assistant 消息：content 换成 raw，并给字符串
    reasoning_content（模板暗门：传字符串即跳过自动拆分）。"""
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "正文", "raw_content": "<think>想</think>\n\n正文"},
        {"role": "user", "content": "u2"},
    ]
    out = _rebuild_raw_messages(msgs)
    a = out[2]
    assert a["content"] == "<think>想</think>\n\n正文"
    assert a["reasoning_content"] == ""
    assert "raw_content" not in a
    # 其余消息原样
    assert out[0] == {"role": "system", "content": "sys"}
    assert out[3] == {"role": "user", "content": "u2"}


def test_rebuild_drops_tool_calls_when_raw_present():
    """raw_content 已含工具调用 XML，不能再按结构化 tool_calls 渲一遍。

    Qwen 模板会把 arguments（JSON 字符串）交给 ``items`` 过滤器，报
    ``Can only get item pairs from a mapping``；即使转成 dict，也会把工具调用
    重复渲染一次，破坏跨轮 KV 前缀。
    """
    raw = ("<think>查一下</think>\n\n"
           "<tool_call>\n<function=rag_tools>\n<parameter=op>\nstatus\n"
           "</parameter>\n</function>\n</tool_call>")
    msgs = [
        {"role": "user", "content": "知识库里有什么"},
        {"role": "assistant", "content": "", "raw_content": raw,
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "rag_tools",
                                      "arguments": '{"op": "status"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "rag_tools",
         "content": "知识库状态"},
    ]
    out = _rebuild_raw_messages(msgs)
    a = out[1]
    assert a["content"] == raw
    assert a["reasoning_content"] == ""
    assert "raw_content" not in a
    assert "tool_calls" not in a
    assert out[2] == msgs[2]


def test_rebuild_coerces_tool_call_arguments_without_raw():
    """没有 raw_content 但带历史工具调用时，arguments 转 mapping 供模板渲染。"""
    msgs = [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "rag_tools",
                          "arguments": '{"op": "status"}'}}]},
    ]
    out = _rebuild_raw_messages(msgs)
    assert out is not msgs
    assert out[0]["tool_calls"][0]["function"]["arguments"] == {"op": "status"}
    # 原消息不被就地修改（HTTP 后端仍需要 JSON 字符串）
    assert msgs[0]["tool_calls"][0]["function"]["arguments"] == '{"op": "status"}'


def test_rebuild_keeps_invalid_tool_call_arguments_as_is():
    """无效 JSON 不猜、不改，避免掩盖上游格式错误。"""
    msgs = [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "rag_tools", "arguments": "{oops"}}]},
    ]
    assert _rebuild_raw_messages(msgs) is msgs


def test_rebuild_noop_without_raw():
    """没有 raw_content（HTTP 后端历史）→ 原样返回，连对象都不重建。"""
    msgs = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "正文"},
    ]
    assert _rebuild_raw_messages(msgs) is msgs


def test_rebuild_ignores_empty_raw():
    msgs = [{"role": "assistant", "content": "正文", "raw_content": ""}]
    assert _rebuild_raw_messages(msgs) is msgs


# ---------------------------------------------------------------------------
# HTTP 后端：零影响
# ---------------------------------------------------------------------------

def test_strip_raw_content_removes_second_view():
    msgs = [
        {"role": "assistant", "content": "正文", "raw_content": "<think>想</think>\n\n正文"},
    ]
    assert _strip_raw_content(msgs) == [{"role": "assistant", "content": "正文"}]


def test_strip_raw_content_noop_when_absent():
    """绝大多数历史没有该字段 → 原样返回，避免每次请求都重建列表。"""
    msgs = [{"role": "user", "content": "u"}]
    assert _strip_raw_content(msgs) is msgs


# ---------------------------------------------------------------------------
# 模板预置片段（生成序列的头部，重建历史时必须带上）
# ---------------------------------------------------------------------------

def test_assistant_prompt_prefix():
    mark = "<|im_start|>assistant\n"
    # 开启思考：模板预置 <think> 开头
    assert _assistant_prompt_prefix(f"...{mark}<think>\n") == "<think>\n"
    # 关闭思考：模板预置空 think 块
    assert _assistant_prompt_prefix(f"...{mark}<think>\n\n</think>\n\n") == "<think>\n\n</think>\n\n"
    # 没有 assistant 标记 → 空串，不抛异常
    assert _assistant_prompt_prefix("no marker here") == ""


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
