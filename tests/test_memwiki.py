"""记忆 Wiki（memwiki）端到端测试：FTS5 加权、抽取、生命周期、检索与注入。"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent.config import AgentConfig  # noqa: E402
from agent.llm_client import StreamEvent  # noqa: E402
from agent.memwiki import (  # noqa: E402
    ARCHIVE_TAG, BM25_WEIGHTS, FORGOT_TAG, MemWikiStore,
    build_injection, dream_consolidate, extract_conversation,
    retrieve_for_turn,
)
from agent.memwiki.dream import apply_lifecycle  # noqa: E402
from agent.memwiki.store import (  # noqa: E402
    STATUS_ACTIVE, STATUS_ARCHIVED, STATUS_FORGOTTEN,
    compose_entry, parse_entry_meta,
)
from agent.rag.wiki_index import (  # noqa: E402
    clean_markdown, extract_wikilinks, mix_segment, query_segment,
)


class FakeLLM:
    """兼容 chat_stream（agent 抽取路径）与 batch_chat（wiki 风格）。"""

    def __init__(self, reply: str):
        self.reply = reply
        self.calls = []

    def chat_stream(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        yield StreamEvent(type="content", content=self.reply)
        yield StreamEvent(type="done")

    def batch_chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return [self.reply]


def _now() -> float:
    return time.time()


# ---------------------------------------------------------------------------
# 1. FTS5 schema、字段加权、清洗、分词
# ---------------------------------------------------------------------------

def test_memwiki_fts5_schema_weights_and_returns_markdown(tmp_path):
    store = MemWikiStore(tmp_path / "memwiki")
    assert BM25_WEIGHTS == (0.0, 10.0, 5.0, 3.0, 1.0)
    store.write_entry({"title": "aurora", "body": "一种水果。", "type": "fact"})
    store.write_entry({"title": "banana", "body": "aurora aurora aurora 是一种水果。",
                       "type": "fact"})
    assert store.rebuild() == 2

    with sqlite3.connect(str(store.db_path)) as conn:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(memory)")]
        # FTS5 虚拟表通过 fts5vocab 或 sqlite_master 确认字段顺序
        sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name='memory'").fetchone()[0]
    assert "file_path UNINDEXED, title, tags, links, body" in sql
    assert "USING FTS5" in sql.upper()

    hits = store.search("aurora", top_k=2)
    assert hits and hits[0]["title"] == "aurora"
    assert hits[0]["score"] > hits[1]["score"]
    assert hits[0]["text"].startswith("---")  # 返回完整 Markdown 原文
    assert hits[0]["memwiki_mode"] is True


def test_memwiki_title_tags_links_weight_order(tmp_path):
    store = MemWikiStore(tmp_path / "memwiki")
    store.write_entry({"title": "普通词条", "body": "提到 [[ZetaCloud]] 系统。",
                       "tags": ["项目"], "type": "entity"})
    hits = store.search("ZetaCloud")
    assert hits and "ZetaCloud" in hits[0]["text"]
    with sqlite3.connect(str(store.db_path)) as conn:
        row = conn.execute(
            "SELECT title, tags, links, body FROM memory").fetchone()
    assert "zetacloud" in row[2]  # links 列提取出双链实体
    assert "zetacloud" in row[3]  # 清洗后的正文


def test_frontmatter_wikilinks_clean_and_jieba_modes():
    text = compose_entry({
        "title": "星云计划", "tags": ["项目", "收购"],
        "aliases": ["Nebula"], "type": "entity",
        "body": "与 [[Nebula, Inc.|Nebula]] 及 [[尽调清单#价格]] 有关。\n**加粗**、`代码`、[链接](https://x.com)。",
    })
    info = parse_entry_meta(text, "m-1.md")
    assert info["title"] == "星云计划"
    assert "项目" in info["tags"] and "Nebula" in info["tags"]
    assert "Nebula, Inc." in info["links"] and "尽调清单" in info["links"]
    clean = clean_markdown(info["body"])
    assert "**" not in clean and "`" not in clean and "[[" not in clean
    assert "https://x.com" not in clean
    assert "知识" in query_segment("知识库检索模式")
    assert "知识库" in mix_segment("知识库检索模式")


# ---------------------------------------------------------------------------
# 2. 双时间轴、TTL、遗忘/归档/提权
# ---------------------------------------------------------------------------

def test_ttl_expiry_marks_forgotten_and_excludes_from_search(tmp_path):
    store = MemWikiStore(tmp_path / "memwiki")
    now = _now()
    rel = store.write_entry({
        "title": "临时任务状态", "body": "部署正在进行中，端口 8899。",
        "type": "task_state", "scope": "task",
        "known_at": "2026-01-01T00:00:00Z",
        "effective_at": "2026-01-01T00:00:00Z",
        "ttl_days": 0.25,
    }, now=now)
    entry = store.get_entry(rel)
    assert entry["ttl_days"] == 0.25 and entry["expires_at"] > entry["effective_at"]
    assert store.search("部署正在进行中")

    # 超过 TTL → 遗忘：打「遗忘」标签，退出 FTS，不再采用
    stats = apply_lifecycle(store, now=now + 2 * 86400)
    assert rel in stats["forgotten"]
    forgotten = store.get_entry(rel)
    assert forgotten["status"] == STATUS_FORGOTTEN
    assert FORGOT_TAG in forgotten["tags"]
    assert store.search("部署正在进行中") == []
    assert store.search("部署正在进行中", include_archived=True) == []


def test_archive_unused_and_boost_frequently_used(tmp_path):
    store = MemWikiStore(tmp_path / "memwiki")
    now = _now()
    old = "2025-01-01T00:00:00Z"
    cold = store.write_entry({
        "title": "旧流程", "body": "用 rsync 同步静态资源。",
        "type": "procedure", "known_at": old, "effective_at": old,
        "ttl_days": 3650,
    }, now=now)
    hot = store.write_entry({
        "title": "偏好深色模式", "body": "用户偏好深色模式与 Python 开发。",
        "type": "preference", "known_at": old, "effective_at": old,
        "ttl_days": 3650, "usage_count": 3,
    }, now=now)
    stats = apply_lifecycle(store, now=now, archive_unused_days=14.0)
    assert cold in stats["archived"]
    assert hot in stats["boosted"]
    assert store.get_entry(cold)["status"] == STATUS_ARCHIVED
    assert ARCHIVE_TAG in store.get_entry(cold)["tags"]
    assert store.get_entry(hot)["boost"] > 0
    # 归档仍可被主动搜索到，但不自动注入
    assert store.search("rsync 同步静态资源")
    injection = build_injection(store, "rsync 同步静态资源", now=now)
    assert "# Long-term memory" not in injection


# ---------------------------------------------------------------------------
# 3. 抽取：不进记忆 / 允许空输出 / 去重与矛盾
# ---------------------------------------------------------------------------

def test_extract_filters_noise_and_allows_empty_output(tmp_path):
    store = MemWikiStore(tmp_path / "memwiki")
    reply = json.dumps({"memories": [
        {"title": "用户职业", "body": "用户是 [[后端工程师]]，主要写 Python 服务。",
         "tags": ["画像"], "type": "profile", "scope": "profile", "confidence": 0.9},
        {"title": "密钥", "body": "api_key: sk-abcdefghijklmnop123456", "type": "fact"},
        {"title": "寒暄", "body": "你好", "type": "fact"},
        {"title": "原始输出", "body": "Traceback (most recent call last): ...", "type": "fact"},
        {"title": "临时数值", "body": "8899", "type": "fact"},
        {"title": "猜测", "body": "推测用户可能住在上海", "type": "fact"},
    ]}, ensure_ascii=False)
    stats = extract_conversation(FakeLLM(reply), "用户: 我是后端工程师，写 Python。", store)
    assert stats["raw_count"] == 6 and len(stats["created"]) == 1
    assert stats["skipped"] == 5
    assert store.get_entry(stats["created"][0])["type"] == "profile"

    empty = extract_conversation(FakeLLM('{"memories": []}'),
                                 "用户: 你好\n助手: 你好！", store)
    assert empty["created"] == [] and store.stats()["total"] == 1


def test_extract_dedups_and_updates_contradicting_memory(tmp_path):
    store = MemWikiStore(tmp_path / "memwiki")
    first = json.dumps({"memories": [{
        "title": "主力语言", "body": "用户主力语言是 [[Python]]。",
        "tags": ["偏好"], "type": "preference",
    }]}, ensure_ascii=False)
    r1 = extract_conversation(FakeLLM(first), "对话一", store)
    assert len(r1["created"]) == 1
    rel = r1["created"][0]

    second = json.dumps({"memories": [{
        "title": "主力语言", "body": "用户改用 [[Rust]]，不再用 Python。",
        "tags": ["偏好"], "type": "preference", "action": "update",
        "supersedes": "主力语言",
    }]}, ensure_ascii=False)
    r2 = extract_conversation(
        FakeLLM(second), "对话二：用户说改用 Rust", store)
    assert r2["updated"] == [rel] and r2["created"] == []
    assert store.stats()["total"] == 1
    assert "Rust" in store.get_entry(rel)["body"]


# ---------------------------------------------------------------------------
# 4. 检索：相关性阈值、结构化过滤、打分融合、画像常驻、≤5 条
# ---------------------------------------------------------------------------

def test_retrieval_threshold_structured_filter_and_fusion(tmp_path):
    store = MemWikiStore(tmp_path / "memwiki")
    now = _now()
    store.write_entry({
        "title": "FTS5 检索配方", "body": "用 [[jieba]] 分词建 SQLite FTS5 BM25 索引。",
        "tags": ["配方", "检索"], "type": "procedure", "scope": "project",
        "importance": 4, "usage_count": 3, "boost": 0.3,
        "known_at": "2026-12-01T00:00:00Z", "effective_at": "2026-12-01T00:00:00Z",
    })
    store.write_entry({
        "title": "天气记录", "body": "某天记录了气温 22 度。",
        "tags": ["天气"], "type": "episode", "scope": "general",
    })
    # 无关问句不注入
    assert retrieve_for_turn(store, "今天晚饭吃什么", now=now) == []
    assert "# Long-term memory" not in build_injection(store, "今天晚饭吃什么", now=now)
    # 相关问句命中，走阈值 + 打分融合
    hits = retrieve_for_turn(store, "怎么用 jieba 建 FTS5 BM25 索引", now=now)
    assert hits and hits[0]["title"] == "FTS5 检索配方"
    assert hits[0]["relevance"] >= 0.35 and hits[0]["fused_score"] > 0
    assert "jieba" in hits[0]["text"]
    # 结构化过滤：scope/type/user（global 记忆对所有用户可见）
    assert retrieve_for_turn(store, "jieba FTS5", allowed_types={"profile"}, now=now) == []
    assert retrieve_for_turn(store, "jieba FTS5", allowed_scopes={"profile"}, now=now) == []
    assert retrieve_for_turn(store, "jieba FTS5", user="other", now=now)
    store.write_entry({
        "title": "私人配置", "body": "alice 的 jieba FTS5 私有配置。",
        "user": "alice", "type": "fact",
    })
    bob_hits = retrieve_for_turn(store, "jieba FTS5", user="bob", now=now)
    assert bob_hits and all(h["user"] == "global" for h in bob_hits)


def test_profile_always_resident_and_inject_at_most_five(tmp_path):
    store = MemWikiStore(tmp_path / "memwiki")
    store.write_entry({
        "title": "用户画像", "body": "用户是本地开发者，偏好中文回复。",
        "type": "profile", "scope": "profile", "importance": 5,
    })
    for i in range(8):
        store.write_entry({
            "title": f"Python 配方 {i}",
            "body": f"Python 环境配置第 {i} 条：使用 venv 管理依赖。",
            "tags": ["Python"], "type": "procedure", "importance": 3,
        })
    text = build_injection(store, "Python 环境配置怎么做", max_items=5)
    assert "# User profile (persistent)" in text and "偏好中文回复" in text
    assert "# Long-term memory" in text
    recalled = [ln for ln in text.split("# Long-term memory", 1)[1].splitlines()
                if ln.startswith("- [")]
    assert 1 <= len(recalled) <= 5
    # 无关输入时画像仍常驻，按需记忆不注入
    unrelated = build_injection(store, "晚饭吃什么")
    assert "# User profile (persistent)" in unrelated
    assert "# Long-term memory" not in unrelated


# ---------------------------------------------------------------------------
# 5. Dreaming 整理：去重、消解矛盾、限流
# ---------------------------------------------------------------------------

def test_dream_consolidate_resolves_contradiction_and_rate_limits(tmp_path):
    store = MemWikiStore(tmp_path / "memwiki")
    now = _now()
    old_rel = store.write_entry({
        "title": "服务端口", "body": "服务端口是 8000。",
        "type": "fact", "known_at": "2026-11-01T00:00:00Z",
        "effective_at": "2026-11-01T00:00:00Z", "ttl_days": 3650,
    }, rel="m-old.md", now=now)
    new_rel = store.write_entry({
        "title": "服务端口", "body": "服务端口改为 9000。",
        "type": "fact", "known_at": "2026-12-01T00:00:00Z",
        "effective_at": "2026-12-01T00:00:00Z", "ttl_days": 3650,
    }, rel="m-new.md", now=now)
    stats = dream_consolidate(store, enabled=True, interval_hours=0,
                              force=True, sample_size=5, now=now)
    assert stats["ran"] is True
    assert stats["merged"] >= 1 and stats["contradictions"] >= 1
    # 按双时间轴：较新者胜出，旧者打「遗忘」标签并指向新者
    assert store.get_entry(old_rel)["status"] == STATUS_FORGOTTEN
    assert FORGOT_TAG in store.get_entry(old_rel)["tags"]
    assert store.get_entry(old_rel)["supersedes"] == new_rel
    assert "Dream Consolidation" in store.get_entry(new_rel)["text"]
    assert "8000" in store.get_entry(new_rel)["text"]
    assert store.search("服务端口 8000") == [] or all(
        h["file_path"] == new_rel for h in store.search("服务端口"))
    # 限流：间隔未到不再运行
    second = dream_consolidate(store, enabled=True, interval_hours=24,
                               force=False, now=now)
    assert second["ran"] is False


# ---------------------------------------------------------------------------
# 6. long_memory 工具与 Agent 注入集成
# ---------------------------------------------------------------------------

def test_long_memory_tool_wiki_ops(tmp_path):
    from agent.tools import ToolRegistry

    cfg = AgentConfig()
    cfg.workspace = str(tmp_path)
    reg = ToolRegistry(config=cfg, callbacks=None)
    try:
        assert reg.get("long_memory").should_confirm({"op": "clear"}) is True
        assert reg.get("long_memory").should_confirm({"op": "search", "query": "x"}) is False

        w = reg.execute("long_memory", {
            "op": "write", "title": "API 约定",
            "body": "接口统一返回 [[JSON]]，错误码放 code 字段。",
            "tags": ["规范"], "type": "constraint", "scope": "project",
        })
        assert w.success, w.error
        rel = json.loads(w.output)["file_path"]
        assert rel.startswith("m-") and rel.endswith(".md")
        assert (tmp_path / "memwiki" / rel).is_file()

        s = reg.execute("long_memory", {"op": "search", "query": "错误码 code", "top_k": 5})
        assert s.success and rel in s.output and "JSON" in s.output
        assert reg.execute("long_memory", {"op": "search", "query": "   "}).success is False
        assert reg.execute("long_memory", {"op": "search", "query": "JSON", "top_k": 9999}).success
        r = reg.execute("long_memory", {"op": "read", "file_path": rel})
        assert r.success and "接口统一返回" in r.output
        assert reg.execute("long_memory", {"op": "list"}).success
        assert reg.execute("long_memory", {"op": "profile"}).success
        assert reg.execute("long_memory", {"op": "status"}).success
        lint_res = reg.execute("long_memory", {"op": "lint"})
        assert lint_res.success and json.loads(lint_res.output)["ok"] >= 1
        assert reg.get("long_memory").should_confirm({"op": "lint"}) is False

        assert reg.execute("long_memory", {"op": "archive", "file_path": rel}).success
        assert reg.execute("long_memory", {"op": "restore", "file_path": rel}).success
        assert reg.execute("long_memory", {"op": "forget", "file_path": rel}).success
        assert reg.execute("long_memory", {"op": "consolidate", "force": True}).success
        assert reg.execute("long_memory", {"op": "clear"}).success
    finally:
        reg.shutdown()


def test_agent_volatile_context_auto_injects_memwiki(tmp_path):
    from agent.agent import Agent
    from agent.tools.memory import _get_long_memory

    class _MockLLM:
        def chat_stream(self, *args, **kwargs):
            raise AssertionError("should not be called")

    cfg = AgentConfig()
    cfg.workspace = str(tmp_path)
    cfg.knowledge_base = str(tmp_path / "kb")
    agent = Agent(llm=_MockLLM(), config=cfg, callbacks=None)
    store = _get_long_memory(agent.tools, agent.config).store
    assert store.root == tmp_path / "memwiki"

    store.write_entry({
        "title": "用户画像", "body": "用户偏好中文与深色模式。",
        "type": "profile", "scope": "profile",
    })
    store.write_entry({
        "title": "FTS5 检索配方", "body": "记忆库用 [[jieba]] 分词和 SQLite FTS5 BM25 索引。",
        "tags": ["配方"], "type": "procedure",
    })
    agent._last_user_text = "介绍一下 jieba 分词的 FTS5 配方"
    text = agent.volatile_context()
    assert "# User profile (persistent)" in text and "深色模式" in text
    assert "# Long-term memory" in text and "jieba" in text

    agent._last_user_text = "晚饭吃什么"
    text2 = agent.volatile_context()
    assert "# User profile (persistent)" in text2
    assert "# Long-term memory" not in text2


def test_periodic_4h_fact_extraction_writes_memwiki_and_advances_cursor(tmp_path):
    """每 4 小时 raw_sessions 扫描必须走 memwiki，且空输出也推进游标。"""
    from agent.agent import Agent
    from agent.memory_v2 import fact_extract_state_path

    class _MockLLM:
        def chat_stream(self, *args, **kwargs):
            raise AssertionError("should not be called")

    cfg = AgentConfig()
    cfg.workspace = str(tmp_path)
    cfg.knowledge_base = str(tmp_path / "kb")
    agent = Agent(llm=_MockLLM(), config=cfg, callbacks=None)
    agent._wait_for_idle = lambda: None
    agent._log = lambda *_a, **_k: None

    from pathlib import Path
    from agent.memory_v2 import MemoryLayout
    layout = MemoryLayout(str(tmp_path))
    layout.ensure()
    state = lambda: json.loads(  # noqa: E731
        Path(fact_extract_state_path(layout)).read_text(encoding="utf-8"))
    (tmp_path / "memory" / "raw_sessions" / "2026-11-23.md").write_text(
        "## [T1] 2026-11-23 10:00:00\n### USER\n我是后端工程师，偏好 Python。\n"
        "### ASSISTANT_RESPONSE\n已了解。\n", encoding="utf-8")

    reply = json.dumps({"memories": [{
        "title": "用户职业与偏好",
        "body": "用户是 [[后端工程师]]，偏好 Python。",
        "tags": ["画像"], "type": "profile", "scope": "profile",
    }]}, ensure_ascii=False)
    agent._get_extract_llm = lambda: FakeLLM(reply)
    agent._run_periodic_fact_extraction()

    store = MemWikiStore(tmp_path / "memwiki")
    assert store.search("后端工程师")
    assert "2026-11-23.md" in state()["processed"]

    # 抽取器允许空输出：成功处理但无值得存的信息，游标也应推进（不反复调 LLM）
    (tmp_path / "memory" / "raw_sessions" / "2026-11-24.md").write_text(
        "## [T1] 2026-11-24 10:00:00\n### USER\n你好\n"
        "### ASSISTANT_RESPONSE\n你好！\n", encoding="utf-8")
    agent._get_extract_llm = lambda: FakeLLM('{"memories": []}')
    agent._run_periodic_fact_extraction()
    assert "2026-11-24.md" in state()["processed"]
    assert store.stats()["total"] == 1

    # 无可用客户端（失败/跳过）时游标不推进，下轮重试
    (tmp_path / "memory" / "raw_sessions" / "2026-11-25.md").write_text(
        "## [T1] 2026-11-25 10:00:00\n### USER\n配置一下服务端口\n"
        "### ASSISTANT_RESPONSE\n好的。\n", encoding="utf-8")
    agent._get_extract_llm = lambda: None
    agent._run_periodic_fact_extraction()
    assert "2026-11-25.md" not in state()["processed"]


# ---------------------------------------------------------------------------
# 7. 质量校验、抽检与全流程闭环
# ---------------------------------------------------------------------------

def test_frontmatter_idempotent_under_repeated_usage(tmp_path):
    """多次命中/提权不得让 tags 或时间戳叠加引号、破坏 TTL。"""
    from agent.memwiki.store import _parse_ts

    store = MemWikiStore(tmp_path / "memwiki")
    rel = store.write_entry({
        "title": "测试: 部署", "body": "内容。",
        "tags": ["配方", "检索"], "type": "fact", "ttl_days": 30,
    })
    expires_before = store.get_entry(rel)["expires_at"]
    for _ in range(5):
        store.record_usage(rel)
    entry = store.get_entry(rel)
    assert entry["title"] == "测试: 部署"
    assert entry["tags"] == ["配方", "检索"]
    assert entry["expires_at"] == expires_before and _parse_ts(expires_before) > 0
    assert entry["usage_count"] == 5 and entry["boost"] > 0
    assert store.search("配方 部署")
    store.close()


def test_quality_lint_and_organize_fix_corrupt_metadata(tmp_path):
    """校验检出状态/标签不一致与标题行错位，organize 自动修复。"""
    from agent.memwiki import lint_memwiki, organize_memwiki, validate_entry

    store = MemWikiStore(tmp_path / "memwiki")
    rel = store.write_entry({
        "title": "正确标题", "body": "事实正文。", "tags": ["标签"],
        "type": "fact",
    })
    path = tmp_path / "memwiki" / rel
    text = path.read_text(encoding="utf-8")
    # 制造两类问题：status=archived 但无归档标签 + 正文标题行不匹配
    text = text.replace("status: active", "status: archived")
    text = text.replace("# 正确标题", "# 错误标题")
    path.write_text(text, encoding="utf-8")
    store.index_file(rel)

    res = validate_entry(path.read_text(encoding="utf-8"), rel)
    assert "bad_status_tag" in res["findings"] and res["findings"]["bad_status_tag"]
    assert "heading_mismatch" in res["findings"] and res["findings"]["heading_mismatch"]
    lint = lint_memwiki(store)
    assert lint["total"] == 1 and lint["ok"] == 0
    assert lint["summary"]["bad_status_tag"] == 1

    fixed = organize_memwiki(store, rels=[rel])
    assert fixed["fixed"] == [rel]
    after = store.get_entry(rel)
    assert after["status"] == STATUS_ARCHIVED and ARCHIVE_TAG in after["tags"]
    assert "# 正确标题" in after["text"]
    assert lint_memwiki(store)["ok"] == 1


def test_spot_check_rotates_and_prefers_hot_files(tmp_path):
    """抽检轮换 + 热点优先，并返回质量问题。"""
    from agent.memwiki import spot_check

    store = MemWikiStore(tmp_path / "memwiki")
    rels = [store.write_entry({"title": f"词条{i}", "body": f"事实内容{i}。",
                               "type": "fact"}) for i in range(5)]
    selected, findings, cursor = spot_check(store, sample_size=2, cursor=0)
    assert len(selected) == 2 and selected[0] == rels[0] and cursor == 2
    selected2, _, cursor2 = spot_check(store, sample_size=2, cursor=cursor)
    assert selected2[0] == rels[2] and cursor2 == 4
    hot, _, _ = spot_check(store, sample_size=2, cursor=0,
                           prefer_files=[rels[4]])
    assert hot[0] == rels[4]

    # 制造一条状态与标签不一致的质量问题（archived 但无归档标签）
    path = tmp_path / "memwiki" / rels[0]
    path.write_text(path.read_text(encoding="utf-8").replace(
        "status: active", "status: archived"), encoding="utf-8")
    store.index_file(rels[0])
    _, findings2, _ = spot_check(store, sample_size=5, cursor=0)
    assert any(f["file_path"] == rels[0] and "bad_status_tag" in f["issues"]
               for f in findings2)


def test_dreaming_preserves_distinct_memories_and_fixes_quality(tmp_path):
    """Dreaming 不误合并不同主题词条，且自动修复状态标签与遗忘过期项。"""
    from agent.memwiki import dream_consolidate

    store = MemWikiStore(tmp_path / "memwiki")
    now = _now()
    a = store.write_entry({
        "title": "用户偏好 Python", "body": "用户偏好用 Python 写代码。",
        "tags": ["偏好"], "type": "preference",
    }, rel="m-a.md", now=now)
    b = store.write_entry({
        "title": "用户偏好深色模式", "body": "用户偏好深色模式的编辑器主题。",
        "tags": ["偏好"], "type": "preference",
    }, rel="m-b.md", now=now)
    # 过期任务状态：应被遗忘
    c = store.write_entry({
        "title": "临时任务", "body": "部署进行中。", "type": "task_state",
        "known_at": "2025-01-01T00:00:00Z",
        "effective_at": "2025-01-01T00:00:00Z", "ttl_days": 0.25,
    }, rel="m-c.md", now=now)

    stats = dream_consolidate(store, force=True, interval_hours=0,
                              sample_size=5, now=now)
    assert stats["ran"] is True
    assert store.get_entry(a)["status"] == STATUS_ACTIVE
    assert store.get_entry(b)["status"] == STATUS_ACTIVE
    assert store.get_entry(c)["status"] == STATUS_FORGOTTEN
    assert c in stats["changed"]
    assert store.search("部署进行中") == []
    assert store.search("Python") and store.search("深色模式")
    store.close()


def test_full_memwiki_pipeline_extract_validate_search_inject_dream(tmp_path):
    """端到端闭环：抽取 → 质检 → 检索 → 注入强化 → Dreaming。"""
    from agent.memwiki import dream_consolidate, lint_memwiki

    store = MemWikiStore(tmp_path / "memwiki")
    reply = json.dumps({"memories": [{
        "title": "用户画像", "body": "用户是 [[后端工程师]]，使用 Python。",
        "tags": ["画像"], "type": "profile", "scope": "profile",
    }, {
        "title": "FTS5 检索配方", "body": "用 [[jieba]] 分词建 SQLite FTS5 索引。",
        "tags": ["配方"], "type": "procedure", "importance": 4,
    }]}, ensure_ascii=False)
    stats = extract_conversation(FakeLLM(reply), "对话内容", store)
    assert len(stats["created"]) == 2
    assert lint_memwiki(store)["ok"] == 2

    hits = retrieve_for_turn(store, "jieba FTS5 索引配方")
    assert hits and hits[0]["title"] == "FTS5 检索配方"
    assert store.get_entry(hits[0]["file_path"])["usage_count"] >= 1
    injection = build_injection(store, "jieba FTS5 索引配方")
    assert "# User profile (persistent)" in injection
    assert "# Long-term memory" in injection
    # 检索返回完整 Markdown 原文
    assert "---" in hits[0]["text"] and "FTS5" in hits[0]["text"]

    dream = dream_consolidate(store, force=True, interval_hours=0)
    assert dream["ran"] is True and lint_memwiki(store)["ok"] == 2
    store.close()
