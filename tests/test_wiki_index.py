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
    meta = {"_index.md", "SKILL.md", "_schema.md", "escalations.md"}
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


def test_wiki_builder_records_source_chunks_and_search_returns_them(tmp_path):
    source = tmp_path / "kb"
    source.mkdir()
    (source / "origin.md").write_text("# 原始\n\n事实。\n", encoding="utf-8")
    refs = [{
        "source": "/kb/origin.pdf", "chunk_index": 2, "doc_name": "origin.pdf",
    }]
    builder = WikiBuilder(
        tmp_path / "wiki", source,
        source_chunk_resolver=lambda rel: refs if rel == "origin.md" else [])
    stats = builder.ensure_built()
    assert stats["built"] == 1

    wiki_file = next((tmp_path / "wiki").glob("w-*.md"))
    wiki_text = wiki_file.read_text(encoding="utf-8")
    meta, _ = parse_frontmatter(wiki_text)
    # wiki Markdown 只展示来源文件，不展示来源切片；切片引用仍可被检索读取。
    assert "source_chunks" not in meta
    assert "/kb/origin.pdf#2" not in wiki_text
    assert meta["source"] == "origin.md"

    hits = WikiStore(tmp_path / "wiki").search("事实")
    assert hits and hits[0]["source_chunks"]
    assert hits[0]["source_chunks"][0]["source"] == "/kb/origin.pdf"
    assert int(hits[0]["source_chunks"][0]["chunk_index"]) == 2


def test_old_wiki_source_chunks_frontmatter_is_removed_on_migration(tmp_path):
    import json

    source = tmp_path / "kb"
    source.mkdir()
    (source / "origin.md").write_text("# 原始\n\n事实。\n", encoding="utf-8")
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    old = wiki / "w-old.md"
    old.write_text(
        "---\nname: w-old\ntitle: 原始\nsource: origin.md\n"
        "source_chunks: [/kb/origin.pdf#2]\n---\n# 原始\n\n事实。\n",
        encoding="utf-8")
    (wiki / ".wiki-build.json").write_text(json.dumps({
        "version": 2,
        "files": {
            "origin.md": {
                "sha1": "old", "wiki": "w-old.md", "wiki_sha1": "old",
                "source_md": "origin.md",
                "source_chunks": [{"source": "/kb/origin.pdf",
                                   "chunk_index": 2}],
            }
        }
    }, ensure_ascii=False), encoding="utf-8")

    stats = WikiBuilder(
        wiki, source,
        source_chunk_resolver=lambda rel: [
            {"source": "/kb/origin.pdf", "chunk_index": 2,
             "doc_name": "origin.pdf"}] if rel == "origin.md" else []).ensure_built()
    assert stats["built"] == 1
    new_files = [p for p in wiki.glob("w-*.md")]
    assert len(new_files) == 1 and new_files[0].name != "w-old.md"
    text = new_files[0].read_text(encoding="utf-8")
    assert "source_chunks" not in text
    assert "source: origin.md" in text
    assert WikiStore(wiki).search("事实")[0]["source_chunks"]


def test_engine_wiki_dual_search_builds_bundle(tmp_path, monkeypatch):
    from agent.rag.engine import RAGEngine
    from agent.rag import wiki_index

    wiki_hit = {
        "source": str(tmp_path / "wiki" / "w-1.md"),
        "file_path": "w-1.md", "title": "词条", "text": "# 词条\n\nWIKI TOP1",
        "score": 0.9, "wiki_mode": True, "chunk_index": 0,
        "source_chunks": [{"source": "/kb/doc.pdf", "chunk_index": 1}],
    }

    class FakeStore:
        def search_fts(self, query, top_k=3, where=None):
            return [
                {"source": "/kb/doc.pdf", "chunk_index": 0,
                 "text": "CHUNK TOP1", "score": 0.9, "fts_score": 9},
                {"source": "/kb/doc.pdf", "chunk_index": 1,
                 "text": "CHUNK 2", "score": 0.8, "fts_score": 8},
                {"source": "/kb/doc.pdf", "chunk_index": 3,
                 "text": "CHUNK 3", "score": 0.7, "fts_score": 7},
            ]

        def get_chunks_by_source_indices(self, source, indices):
            return {1: {"source": source, "chunk_index": 1,
                        "text": "SOURCE CHUNK TEXT"}}

    monkeypatch.setattr(
        wiki_index.WikiStore, "search",
        lambda self, query, top_k=5, source=None: [wiki_hit])
    engine = RAGEngine(
        workspace=str(tmp_path), knowledge_base=str(tmp_path / "kb"),
        rag_mode="wiki", embed_background=False)
    monkeypatch.setattr(engine, "_ensure_wiki_built", lambda: {})
    monkeypatch.setattr(engine, "_get_store", lambda: FakeStore())
    bundle = engine.wiki_dual_search("查询", top_k=5)
    assert bundle["wiki"][0]["text"].endswith("WIKI TOP1")
    assert bundle["chunks"][0]["text"] == "CHUNK TOP1"
    assert any(c.get("origin") == "wiki_source" for c in bundle["source_chunks"])
    core_keys = {(c["source"], c["chunk_index"]) for c in bundle["core_items"]}
    assert ("/kb/doc.pdf", 0) not in core_keys  # top1 不进补充核心句
    assert ("/kb/doc.pdf", 1) in core_keys


def test_rag_tool_wiki_branch_uses_dual_bundle():
    from types import SimpleNamespace
    from agent.tools.rag_tool import RagSearchTool

    class FakeEngine:
        rag_mode = "wiki"
        reading_mode = False

        def wiki_dual_search(self, query, top_k=5, source=None):
            return {
                "wiki": [{"file_path": "w-1.md", "source": "/w/w-1.md",
                          "text": "# WIKI TOP1", "score": 0.9}],
                "chunks": [{"source": "/kb/doc.pdf", "chunk_index": 0,
                            "text": "CHUNK TOP1", "score": 0.9}],
                "source_chunks": [{"source": "/kb/doc.pdf", "chunk_index": 2,
                                   "text": "SOURCE CHUNK", "score": 0.0}],
                "core_items": [
                    {"source": "/kb/doc.pdf", "chunk_index": 2,
                     "text": "补充事实一。"},
                    {"source": "/kb/doc.pdf", "chunk_index": 3,
                     "text": "补充事实二。"},
                ],
                "stats": {},
            }

    tool = RagSearchTool(FakeEngine())
    tool._config = SimpleNamespace(
        rag_search_top_k=5, rag_presentation_mode=True,
        rag_condense_use_core_sentences=True)
    result = tool.run("查询")
    assert result.success
    assert "[wiki top1 · Markdown 原文]" in result.output
    assert "WIKI TOP1" in result.output
    assert "[原文切片 top1 · 完整原文]" in result.output
    assert "CHUNK TOP1" in result.output
    assert "[补充核心观点句" in result.output
    kinds = {a.get("kind") for a in result.attachments}
    assert {"wiki", "chunk", "source_chunk"}.issubset(kinds)


def test_wiki_source_filter_matches_source_md(tmp_path):
    source = tmp_path / "kb"
    source.mkdir()
    (source / "origin.md").write_text("# 原始\n\n事实 ABCXYZ。\n", encoding="utf-8")
    WikiBuilder(tmp_path / "wiki", source).ensure_built()
    store = WikiStore(tmp_path / "wiki")
    assert store.search("ABCXYZ", source="origin.md")
    assert store.search("ABCXYZ", source="misspelled.md") == []


def test_ensure_built_fast_path_does_not_read_source_file(tmp_path, monkeypatch):
    source = tmp_path / "kb"
    source.mkdir()
    doc = source / "origin.md"
    doc.write_text("# 原始\n\n事实。\n", encoding="utf-8")
    builder = WikiBuilder(tmp_path / "wiki", source, dream_enabled=False)
    builder.ensure_built()

    from pathlib import Path

    original = Path.read_text

    def guard(self, *args, **kwargs):
        if Path(self).name == "origin.md":
            raise AssertionError("stat 未变化时不应重新读取源文件")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guard)
    stats = builder.ensure_built()
    assert stats["skipped"] == 1
    assert stats["index_rebuilt"] is False


def test_dream_consolidation_patches_missing_high_signal_fact(tmp_path):
    import json
    from agent.rag.wiki_dream import dream_consolidate, spot_check

    source = tmp_path / "kb"
    source.mkdir()
    (source / "origin.md").write_text(
        "# 原始\n\nFY2023 EBITDA was $252M under Credit Agreement.\n",
        encoding="utf-8")
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "w-1.md").write_text(
        "---\nname: w-1\ntitle: 原始\nsource: origin.md\n---\n# 原始\n\n概述。\n",
        encoding="utf-8")
    manifest = {"files": {
        "origin.md": {
            "wiki": "w-1.md", "source_md": "origin.md",
            "sha1": "x", "wiki_sha1": "x",
        }
    }}
    selected, findings, cursor = spot_check(
        wiki, source, manifest, sample_size=1, cursor=0)
    assert selected == ["origin.md"] and findings

    stats = dream_consolidate(
        wiki, source, manifest, enabled=True, interval_hours=0,
        sample_size=1, max_patches=5, force=True)
    assert stats["ran"] is True and stats["patched"] >= 1
    patched = (wiki / "w-1.md").read_text(encoding="utf-8")
    assert "## Dream Consolidation" in patched and "$252M" in patched
    assert "source_chunks" not in patched
    state = json.loads((wiki / ".wiki-dream.json").read_text(encoding="utf-8"))
    assert state["passes"] >= 1 and state["history"]


def test_dream_is_rate_limited_by_state(tmp_path):
    from agent.rag.wiki_dream import dream_consolidate

    source = tmp_path / "kb"
    source.mkdir()
    (source / "origin.md").write_text("# 原始\n\nRevenue $12M.  \n", encoding="utf-8")
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "w-1.md").write_text(
        "---\nname: w-1\ntitle: 原始\nsource: origin.md\n---\n# 原始\n\n概述。\n",
        encoding="utf-8")
    manifest = {"files": {"origin.md": {
        "wiki": "w-1.md", "source_md": "origin.md"}}}
    first = dream_consolidate(
        wiki, source, manifest, interval_hours=24, sample_size=1,
        max_patches=5, force=True)
    second = dream_consolidate(
        wiki, source, manifest, interval_hours=24, sample_size=1,
        max_patches=5, force=False)
    assert first["ran"] is True
    assert second["ran"] is False


def test_wiki_creates_schema_and_escalations_and_keeps_schema_stable(tmp_path):
    source = tmp_path / "kb"
    source.mkdir()
    (source / "origin.md").write_text(
        "# 原始\n\nCONFLICT: A says $10M; B says $12M.\n", encoding="utf-8")
    builder = WikiBuilder(tmp_path / "wiki", source, dream_enabled=False)
    first = builder.ensure_built()
    assert first["schema_seeded"] is True
    schema = (tmp_path / "wiki" / "_schema.md").read_text(encoding="utf-8")
    escalations = (tmp_path / "wiki" / "escalations.md").read_text(encoding="utf-8")
    assert "must not be edited" in schema
    assert "CONFLICT" in escalations

    schema += "\nhand edited\n"
    (tmp_path / "wiki" / "_schema.md").write_text(schema, encoding="utf-8")
    second = builder.ensure_built()
    assert second["schema_modified"] is True
    assert (tmp_path / "wiki" / "_schema.md").read_text(encoding="utf-8") == schema


def test_source_filter_matches_source_chunk_doc_name(tmp_path):
    source = tmp_path / "kb"
    source.mkdir()
    (source / "origin.md").write_text("# 原始\n\nABCXYZ。\n", encoding="utf-8")
    WikiBuilder(
        tmp_path / "wiki", source,
        source_chunk_resolver=lambda rel: [
            {"source": "/kb/report.pdf", "chunk_index": 0, "doc_name": "report.pdf"}
        ]).ensure_built()
    hits = WikiStore(tmp_path / "wiki").search("ABCXYZ", source="report.pdf")
    assert hits


def test_two_stage_builder_draft_then_refine(tmp_path):
    import json

    source = tmp_path / "kb"
    source.mkdir()
    (source / "origin.md").write_text(
        "# 原始\n\n完整正文 FULL_FACT 42。\n", encoding="utf-8")
    wiki = tmp_path / "wiki"

    draft_builder = WikiBuilder(
        wiki, source, two_stage=True, dream_enabled=False,
        outline_getter=lambda rel: (
            "# 文档: origin\n\n## 章节摘要\n- 摘要: DRAFT_FACT 42\n"
            "## 全书摘要\n初稿摘要\n"))
    draft_stats = draft_builder.ensure_built()
    assert draft_stats["drafts"] == 1 and draft_stats["refine_pending"] is True
    draft_file = next(wiki.glob("w-*.md"))
    draft_text = draft_file.read_text(encoding="utf-8")
    assert "DRAFT_FACT" in draft_text
    assert WikiStore(wiki).search("DRAFT_FACT")

    manifest = json.loads((wiki / ".wiki-build.json").read_text(encoding="utf-8"))
    record = next(iter(manifest["files"].values()))
    assert record["stage"] == "draft"

    refine_builder = WikiBuilder(
        wiki, source, phase="refine", two_stage=True, dream_enabled=False,
        full_text_getter=lambda rel: "# 完整文本\n\nFULL_FACT 42。")
    refine_stats = refine_builder.ensure_built()
    assert refine_stats["refined"] == 1 and refine_stats["built"] == 1
    assert "FULL_FACT" in draft_file.read_text(encoding="utf-8")
    manifest = json.loads((wiki / ".wiki-build.json").read_text(encoding="utf-8"))
    assert next(iter(manifest["files"].values()))["stage"] == "final"

    # final 后再次 refine 不应重复构建。
    again = WikiBuilder(
        wiki, source, phase="refine", two_stage=True, dream_enabled=False,
        full_text_getter=lambda rel: "# 完整文本\n\nFULL_FACT 42。").ensure_built()
    assert again["built"] == 0


def test_engine_schedules_refine_after_draft(tmp_path, monkeypatch):
    from agent.rag.engine import RAGEngine

    docs = tmp_path / "rag" / "documents"
    docs.mkdir(parents=True)
    (docs / "origin.md").write_text("# 原始\n\n正文。\n", encoding="utf-8")
    engine = RAGEngine(
        workspace=str(tmp_path), knowledge_base=str(tmp_path / "kb"),
        rag_mode="wiki", embed_background=False, wiki_two_stage=True,
        wiki_refine_delay_seconds=0)
    called = []
    monkeypatch.setattr(engine, "_wiki_outline_input", lambda rel: (
        "# 文档: origin\n\n## 全书摘要\nDRAFT_FACT summary\n"))
    monkeypatch.setattr(
        engine, "_schedule_wiki_refine", lambda: called.append(1))
    stats = engine._ensure_wiki_built()
    assert stats.get("refine_pending") is True
    assert called == [1]


def test_two_stage_draft_uses_one_model_call(tmp_path):
    source = tmp_path / "kb"
    source.mkdir()
    (source / "origin.md").write_text("# 原始\n\n全文。\n", encoding="utf-8")
    reply = """---
title: 初稿
aliases: []
tags: []
---
# 初稿

DRAFT_FACT。
"""
    llm = FakeLLM(reply)
    builder = WikiBuilder(
        tmp_path / "wiki", source, two_stage=True, dream_enabled=False,
        aux_llm_getter=lambda: llm,
        outline_getter=lambda rel: (
            "# 文档: origin\n\n## 目录\n- 第一章\n\n## 全书摘要\n摘要\n"))
    builder.ensure_built()
    assert len(llm.calls) == 1


def test_wiki_priority_records_dual_track_hits_and_orders(tmp_path):
    import json
    from agent.rag.wiki_priority import (
        mark_refined, prioritized_rels, record_hits)

    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / ".wiki-build.json").write_text(json.dumps({
        "version": 5,
        "files": {
            "alpha.md": {"wiki": "w-a.md", "source_md": "alpha.md",
                         "source_chunks": [
                             {"source": "/kb/alpha.pdf", "chunk_index": 0}]},
            "beta.md": {"wiki": "w-b.md", "source_md": "beta.md",
                        "source_chunks": [
                            {"source": "/kb/beta.pdf", "chunk_index": 0}]},
        }
    }), encoding="utf-8")

    result = record_hits(
        wiki,
        wiki_hits=[{"source_md": "alpha.md", "source_chunks": []}],
        chunk_hits=[{"source": "/kb/beta.pdf", "chunk_index": 0}],
        query="热点查询")
    assert set(result["hits"]) == {"alpha.md", "beta.md"}
    rels = prioritized_rels(wiki)
    assert rels[0] == "alpha.md"  # wiki 命中权重高于原切片命中

    mark_refined(wiki, ["alpha.md"])
    assert prioritized_rels(wiki)[0] == "beta.md"


def test_refine_respects_priority_and_limit(tmp_path):
    import json

    source = tmp_path / "kb"
    source.mkdir()
    (source / "alpha.md").write_text("# A\n\n正文A。\n", encoding="utf-8")
    (source / "beta.md").write_text("# B\n\n正文B。\n", encoding="utf-8")
    wiki = tmp_path / "wiki"
    WikiBuilder(
        wiki, source, two_stage=True, dream_enabled=False,
        outline_getter=lambda rel: f"# 摘要\n\n{rel}\n").ensure_built()

    stats = WikiBuilder(
        wiki, source, phase="refine", two_stage=True, dream_enabled=False,
        priority_rels=["beta.md"], refine_limit=1,
        full_text_getter=lambda rel: f"# 全文\n\n{rel}\nFULL_FACT\n").ensure_built()
    assert stats["refined"] == 1 and stats["refine_pending"] is True
    manifest = json.loads((wiki / ".wiki-build.json").read_text(encoding="utf-8"))
    assert manifest["files"]["beta.md"]["stage"] == "final"
    assert manifest["files"]["alpha.md"]["stage"] == "draft"


def test_dream_spot_check_prefers_hot_rels(tmp_path):
    from agent.rag.wiki_dream import spot_check

    source = tmp_path / "kb"
    source.mkdir()
    (source / "alpha.md").write_text("# A\n\n事实 A $10M。\n", encoding="utf-8")
    (source / "beta.md").write_text("# B\n\n事实 B $20M。\n", encoding="utf-8")
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "w-a.md").write_text("# A\n\n概述。\n", encoding="utf-8")
    (wiki / "w-b.md").write_text("# B\n\n概述。\n", encoding="utf-8")
    manifest = {"files": {
        "alpha.md": {"wiki": "w-a.md", "source_md": "alpha.md"},
        "beta.md": {"wiki": "w-b.md", "source_md": "beta.md"},
    }}
    selected, findings, _cursor = spot_check(
        wiki, source, manifest, sample_size=1, cursor=0,
        prefer_rels=["beta.md"])
    assert selected == ["beta.md"]
    assert all(f["source_md"] == "beta.md" for f in findings)


def test_refresh_wiki_throttles_idle_heartbeat(tmp_path, monkeypatch):
    from agent.rag.engine import RAGEngine

    engine = RAGEngine(
        workspace=str(tmp_path), knowledge_base=str(tmp_path / "kb"),
        rag_mode="wiki", embed_background=False)
    calls = []
    monkeypatch.setattr(
        engine, "_ensure_wiki_built",
        lambda force=False: calls.append(force) or {})

    assert engine.refresh_wiki() == {}
    assert engine.refresh_wiki() == {}
    assert len(calls) == 1
    engine.refresh_wiki(force=True)
    assert calls == [False, True]


def test_dreaming_never_patches_draft_entries(tmp_path):
    from agent.rag.wiki_dream import dream_consolidate

    source = tmp_path / "kb"
    source.mkdir()
    (source / "draft.md").write_text("# D\n\n关键事实 $99M。\n", encoding="utf-8")
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    wiki_file = wiki / "w-d.md"
    wiki_file.write_text("# D\n\n概述。\n", encoding="utf-8")
    manifest = {"version": 5, "files": {"draft.md": {
        "wiki": "w-d.md", "source_md": "draft.md", "stage": "draft"}}}
    stats = dream_consolidate(
        wiki, source, manifest, interval_hours=0, force=True,
        sample_size=5, max_patches=5)
    assert stats["checked"] == 0 and stats["patched"] == 0
    assert "Dream Consolidation" not in wiki_file.read_text(encoding="utf-8")


def test_dreaming_merges_existing_consolidation_section(tmp_path):
    from agent.rag.wiki_dream import dream_consolidate

    source = tmp_path / "kb"
    source.mkdir()
    (source / "doc.md").write_text("# D\n\n事实 $42M 保留。\n", encoding="utf-8")
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    wiki_file = wiki / "w-d.md"
    wiki_file.write_text(
        "# D\n\n概述。\n\n## Dream Consolidation\n\n- 已有事实 $10M。\n",
        encoding="utf-8")
    manifest = {"version": 5, "files": {"doc.md": {
        "wiki": "w-d.md", "source_md": "doc.md", "stage": "final"}}}
    dream_consolidate(
        wiki, source, manifest, interval_hours=0, force=True,
        sample_size=5, max_patches=5)
    text = wiki_file.read_text(encoding="utf-8")
    assert text.count("## Dream Consolidation") == 1
    assert "已有事实 $10M" in text and "$42M" in text


def test_multi_partition_wiki_state_and_search_are_isolated(tmp_path):
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from conftest import FakeEmbeddingFunction
    from agent.rag.engine import RAGEngine

    ka, kb = tmp_path / "kbA", tmp_path / "kbB"
    ka.mkdir(); kb.mkdir()
    (ka / "a.md").write_text(
        "# A库\n\n## 内容\n\n阿尔法专属令牌 $10M。\n\n" + "普通内容。" * 30,
        encoding="utf-8")
    (kb / "b.md").write_text(
        "# B库\n\n## 内容\n\n贝塔专属令牌 $20M。\n\n" + "普通内容。" * 30,
        encoding="utf-8")
    parts = [
        {"name": "A", "path": str(ka), "enabled": True, "default": True},
        {"name": "B", "path": str(kb), "enabled": True, "default": False},
    ]
    engine = RAGEngine(
        workspace=str(tmp_path), knowledge_base=str(ka),
        rag_partitions=json.dumps(parts, ensure_ascii=False),
        embedding_function=FakeEmbeddingFunction(), embed_background=False,
        use_semantic=False, rag_mode="wiki", wiki_two_stage=False,
        wiki_dream_enabled=False)
    engine.ingest(force=True)
    slug_b = engine._partition_slug("B")
    assert (tmp_path / "rag" / "chapter_summaries.json").is_file()
    assert (tmp_path / "rag" / "partitions" / slug_b
            / "chapter_summaries.json").is_file()

    bundle = engine.wiki_dual_search(
        "阿尔法专属令牌 贝塔专属令牌", top_k=5)
    assert {"A", "B"}.issubset({h.get("partition") for h in bundle["wiki"]})
    assert {"A", "B"}.issubset({h.get("partition") for h in bundle["chunks"]})
    assert (tmp_path / "wiki" / ".wiki-build.json").is_file()
    assert (tmp_path / "wiki" / slug_b / ".wiki-build.json").is_file()

    engine.wiki_dual_search("贝塔专属令牌", top_k=5)
    priority_b = json.loads(
        (Path(engine._wiki_root_for("B")) / ".wiki-priority.json")
        .read_text(encoding="utf-8"))
    priority_a = json.loads(
        (Path(engine._wiki_root_for("A")) / ".wiki-priority.json")
        .read_text(encoding="utf-8"))
    assert priority_b["entries"] and "贝塔" in "".join(
        "".join(v.get("sources", [])) for v in priority_b["entries"].values()) \
        or priority_b["entries"]
    assert set(priority_a["entries"]).isdisjoint(priority_b["entries"])


def test_force_rebuilds_unchanged_wiki_entry(tmp_path):
    from agent.rag.wiki_index import WikiBuilder

    source = tmp_path / "kb"
    source.mkdir()
    (source / "doc.md").write_text("# 文档\n\n正文。\n", encoding="utf-8")
    wiki = tmp_path / "wiki"
    builder = WikiBuilder(wiki, source, dream_enabled=False)
    builder.ensure_built()
    stats = builder.ensure_built(force=True)
    assert stats["built"] == 1


def test_dream_merge_preserves_trailing_facts(tmp_path):
    from agent.rag.wiki_dream import dream_consolidate

    source = tmp_path / "kb"
    source.mkdir()
    (source / "doc.md").write_text("# D\n\n关键事实 $42M。\n", encoding="utf-8")
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "w-d.md").write_text(
        "# D\n\n## Dream Consolidation\n\n- 旧事实 $10M。\n\n"
        "## 后续章节\n\n必须保留的事实 $99M。\n", encoding="utf-8")
    manifest = {"version": 5, "files": {"doc.md": {
        "wiki": "w-d.md", "source_md": "doc.md", "stage": "final"}}}
    dream_consolidate(
        wiki, source, manifest, interval_hours=0, force=True,
        sample_size=5, max_patches=5)
    text = (wiki / "w-d.md").read_text(encoding="utf-8")
    assert "## 后续章节" in text and "$99M" in text
    assert "$42M" in text
