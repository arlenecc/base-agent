"""Knowledge Wiki 模式：frontmatter/wikilinks、FTS5 加权与模型回退测试。"""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent.config import AgentConfig  # noqa: E402
from agent.rag.wiki_index import (  # noqa: E402
    WikiBuilder, WikiStore, alias_list, clean_markdown, extract_wikilinks,
    mix_segment, parse_frontmatter, query_segment,
)


class FakeLLM:
    def __init__(self, reply: str):
        self.reply = reply
        self.calls = []

    def batch_chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return [self.reply]


def test_frontmatter_wikilinks_and_clean_markdown():
    text = """---
title: 星云计划
aliases: ["Nebula, Inc.", 星云]
tags: [项目, 收购]
---
# 星云计划

与 [[Nebula, Inc.|Nebula]] 及 [[尽调清单#价格]] 有关。
**加粗**、`代码`、[链接](https://example.com) 都是正文。
"""
    meta, body = parse_frontmatter(text)
    assert meta["title"] == "星云计划"
    assert alias_list(meta["aliases"]) == ["Nebula, Inc.", "星云"]
    assert extract_wikilinks(body) == ["Nebula, Inc.", "尽调清单"]
    clean = clean_markdown(body)
    assert "星云计划" in clean
    assert "https://example.com" not in clean
    assert "**" not in clean and "`" not in clean
    assert "[[" not in clean
    # 双链的显示名也是别名，清洗后保留显示名用于召回。
    assert "Nebula" in clean


def test_jieba_query_and_mix_segment_modes():
    query_tokens = query_segment("知识库检索模式")
    mix_tokens = mix_segment("知识库检索模式")
    assert "知识库" in mix_tokens
    # QuerySegment（cut_for_search）会补出子串，便于召回。
    assert "知识" in query_tokens
    assert "模式" in query_tokens


def test_fts5_bm25_weights_title_over_body(tmp_path):
    (tmp_path / "a.md").write_text(
        "---\ntitle: apple\n---\n# apple\n一种水果。\n", encoding="utf-8")
    (tmp_path / "b.md").write_text(
        "---\ntitle: banana\n---\n# banana\napple apple apple 是一种水果。\n",
        encoding="utf-8")
    store = WikiStore(tmp_path)
    assert store.rebuild() == 2
    hits = store.search("apple", top_k=2)
    assert hits and hits[0]["file_path"] == "a.md"
    assert hits[0]["score"] > hits[1]["score"]
    # 命中后返回 Markdown 原文（含 frontmatter），不是切碎的索引字段。
    assert hits[0]["text"].startswith("---")
    assert hits[0]["wiki_mode"] is True


def test_wiki_builder_prefers_aux_then_main_isolated_kv(tmp_path):
    source = tmp_path / "kb"
    source.mkdir()
    (source / "aurora.md").write_text(
        "# ProjectAurora2024\n\nZetaCloud 内部代号。\n", encoding="utf-8")
    reply = """---
title: Aurora 项目
aliases: [ProjectAurora2024]
tags: [项目]
---
# Aurora 项目

ZetaCloud 内部代号 [[ProjectAurora2024]]。
"""
    aux = FakeLLM(reply)
    builder = WikiBuilder(tmp_path / "wiki", source,
                          aux_llm_getter=lambda: aux,
                          main_llm_getter=lambda: FakeLLM(reply))
    stats = builder.ensure_built()
    assert stats["client"] == "辅助模型"
    assert aux.calls and aux.calls[0][1]["kv_group"] == "wiki"
    hits = WikiStore(tmp_path / "wiki").search("ProjectAurora2024", top_k=3)
    assert hits and "Aurora 项目" in hits[0]["text"]

    main = FakeLLM(reply)
    builder2 = WikiBuilder(tmp_path / "wiki2", source,
                           aux_llm_getter=lambda: None,
                           main_llm_getter=lambda: main)
    stats2 = builder2.ensure_built()
    assert stats2["client"] == "主模型（隔离 KV）"
    assert main.calls and main.calls[0][1]["kv_group"] == "aux"


def test_wiki_builder_deterministic_without_llm(tmp_path):
    source = tmp_path / "kb"
    source.mkdir()
    (source / "manual.md").write_text(
        "# 手动条目\n\n没有模型也能检索。\n", encoding="utf-8")
    builder = WikiBuilder(tmp_path / "wiki", source)
    stats = builder.ensure_built()
    assert stats["client"] == "确定性整理" and stats["built"] == 1
    assert WikiStore(tmp_path / "wiki").search("手动条目")


def test_engine_wiki_mode_returns_markdown_original(tmp_path):
    from agent.rag.engine import RAGEngine

    docs = tmp_path / "rag" / "documents"
    docs.mkdir(parents=True)
    (docs / "aurora.md").write_text("# Aurora\n\nProjectAurora2024 内部代号。\n",
                                     encoding="utf-8")
    reply = """---
title: Aurora
aliases: [ProjectAurora2024]
tags: [项目]
---
# Aurora

ProjectAurora2024 内部代号，见 [[Aurora]]。
"""
    engine = RAGEngine(
        workspace=str(tmp_path), knowledge_base=str(tmp_path / "kb"),
        rag_mode="wiki", rag_wiki_dir=str(tmp_path / "wiki"),
        wiki_aux_llm_getter=lambda: FakeLLM(reply),
        embed_background=False)
    assert engine.rag_mode == "wiki"
    hits = engine.search("ProjectAurora2024", top_k=2)
    assert hits and hits[0]["wiki_mode"] is True
    assert hits[0]["text"].startswith("---")
    assert "Aurora" in hits[0]["text"]


def test_unchanged_ensure_built_does_not_rebuild_fts(tmp_path, monkeypatch):
    source = tmp_path / "kb"
    source.mkdir()
    (source / "stable.md").write_text("# 稳定\n\n内容不变。\n", encoding="utf-8")
    builder = WikiBuilder(tmp_path / "wiki", source)
    assert builder.ensure_built()["built"] == 1

    calls = []
    monkeypatch.setattr(WikiStore, "rebuild",
                        lambda self: calls.append(1) or 1)
    stats = builder.ensure_built()
    assert stats["skipped"] == 1
    assert stats["index_rebuilt"] is False
    assert calls == []


def test_frontmatter_tolerates_bom_and_leading_blank_lines():
    meta, body = parse_frontmatter(
        "\ufeff\n\n---\ntitle: 带 BOM\n---\n# 正文\n内容。\n")
    assert meta["title"] == "带 BOM"
    assert body.startswith("# 正文")


def test_rebuild_removes_stale_wiki_files_after_source_change(tmp_path):
    source = tmp_path / "kb"
    source.mkdir()
    doc = source / "release.md"
    doc.write_text("# 版本一\n\n旧结论 OLDVALUE。\n", encoding="utf-8")
    builder = WikiBuilder(tmp_path / "wiki", source)
    meta = {"_index.md", "SKILL.md", "_schema.md"}
    entries = lambda: sorted(  # noqa: E731
        p.name for p in (tmp_path / "wiki").glob("*.md")
        if p.name not in meta)
    first = builder.ensure_built()
    old_files = entries()
    assert first["built"] == 1 and len(old_files) == 1
    assert (tmp_path / "wiki" / "_index.md").is_file()
    assert (tmp_path / "wiki" / "SKILL.md").is_file()

    doc.write_text("# 版本二\n\n新结论 NEWVALUE。\n", encoding="utf-8")
    second = builder.ensure_built()
    new_files = entries()
    assert second["built"] == 1
    assert len(new_files) == 1 and new_files != old_files
    assert second["removed"] >= 1
    hits = WikiStore(tmp_path / "wiki").search("NEWVALUE")
    assert hits and "NEWVALUE" in hits[0]["text"]
    assert all("OLDVALUE" not in h["text"] for h in hits)


def test_wiki_mode_does_not_start_vector_backfill(tmp_path, monkeypatch):
    from agent.rag.engine import RAGEngine
    from agent.rag.vector_store import VectorStore

    calls = []
    monkeypatch.setattr(VectorStore, "start_backfill",
                        lambda self: calls.append(1))
    engine = RAGEngine(
        workspace=str(tmp_path), knowledge_base=str(tmp_path / "kb"),
        rag_mode="wiki", embed_background=True)
    assert engine.rag_mode == "wiki"
    assert calls == []


def test_config_accepts_wiki_mode():
    cfg = AgentConfig()
    cfg.rag_mode = "wiki"
    cfg.rag_wiki_dir = ""
    cfg._migrate()
    assert cfg.rag_mode == "wiki"
    assert cfg.rag_wiki_dir == ""
    cfg.rag_mode = "not-a-mode"
    cfg._migrate()
    assert cfg.rag_mode == "vector"
