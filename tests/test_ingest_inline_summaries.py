"""切片入库内联生成章节/全书摘要（核心句方案）测试。

覆盖：入库后 rag_outline 立即可用、指纹去重幂等、失败不阻断入库。
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from agent.rag.chapter_summarizer import (
    build_book_summaries_inline,
    load_summaries_state,
)


def _markdown():
    return (
        "# 引言\n\n人工智能正在深刻地改变各行各业的格局。\n\n"
        "## 第一章 基础\n\n本章介绍机器学习的基本概念、算法原理与数学基础。\n\n"
        "## 第二章 应用\n\n本章讲解工程实践中的典型应用案例与部署经验。"
    )


def test_inline_summaries_generated_and_idempotent(tmp_path):
    md = _markdown()
    md_path = str(tmp_path / "book.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)

    assert build_book_summaries_inline(str(tmp_path), "demo", md, md_path=md_path)

    state = load_summaries_state(str(tmp_path))
    book = state["books"]["demo"]
    assert len(book["chapters"]) == 3
    assert all(c["summary"] for c in book["chapters"])
    assert book["book_summary"]
    assert book["md_fingerprint"] and book["content_hash"]

    # 相同内容重复调用应跳过（幂等，不重复抽取）
    assert not build_book_summaries_inline(
        str(tmp_path), "demo", md, md_path=md_path)


def test_content_change_regenerates(tmp_path):
    md_path = str(tmp_path / "book.md")
    md1 = _markdown()
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md1)
    build_book_summaries_inline(str(tmp_path), "demo", md1, md_path=md_path)

    md2 = md1 + "\n\n## 第三章 新章\n\n新增章节内容。"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md2)
    assert build_book_summaries_inline(str(tmp_path), "demo", md2, md_path=md_path)
    book = load_summaries_state(str(tmp_path))["books"]["demo"]
    assert len(book["chapters"]) == 4


def test_empty_markdown_skipped(tmp_path):
    assert not build_book_summaries_inline(str(tmp_path), "demo", "")
    assert not build_book_summaries_inline(str(tmp_path), "demo", "   ")


def test_scheduler_skips_empty_chapter_and_advances(tmp_path):
    """封面/献词等空章节不能被当成失败重试，必须跳过并继续后续章节。"""
    from agent.config import AgentConfig
    from agent.rag.chapter_summarizer import ChapterSummaryScheduler
    from agent.rag.document_outline import extract_chapters

    md = (
        "## 封面\n\n"
        "## 第一章 开端\n\n"
        "伦敦雾的起源可以追溯到工业革命时期，煤炭燃烧产生了大量烟尘，"
        "城市空气因此逐渐恶化，并引发社会对污染的持续关注。\n"
    )
    md_path = tmp_path / "book.md"
    md_path.write_text(md, encoding="utf-8")
    chapters = extract_chapters(md)
    info = {"md_path": str(md_path), "chapters": [
        {"level": c.level, "title": c.title} for c in chapters]}

    cfg = AgentConfig()
    cfg.workspace = str(tmp_path)
    cfg.rag_summary_use_core_sentences = True
    sched = ChapterSummaryScheduler(
        lambda: cfg, lambda: None, lambda: None, lambda: True)
    books = {}

    interval = sched._process_book(
        None, cfg, "demo", str(md_path), info, books)
    book = books["demo"]

    assert interval is not None
    assert book["chapters"][0]["idx"] == 0
    assert book["chapters"][0]["summary"] == ""
    assert book["chapters"][0]["skipped"] == "empty"
    assert any(c["idx"] == 1 and c["summary"] for c in book["chapters"])

    # 再次处理：不会重复追加第 0 章，也不会卡在空章节
    assert sched._process_book(
        None, cfg, "demo", str(md_path), info, books) is None
    assert [c["idx"] for c in book["chapters"]].count(0) == 1


def test_core_summary_caps_single_long_sentence_and_separates_sentences():
    from agent.rag.chapter_summarizer import ChapterSummaryScheduler

    long = "结" * 200
    out = ChapterSummaryScheduler._core_summary(long, 160, top_n=5)
    assert len(out) <= 161 and out.endswith("…")

    out = ChapterSummaryScheduler._core_summary(
        "第一句。第二句。第三句。", 80, top_n=5)
    assert "\n" in out


def test_book_summary_covers_later_chapters():
    from agent.rag.chapter_summarizer import ChapterSummaryScheduler

    records = []
    for i in range(30):
        records.append({
            "idx": i,
            "title": f"第{i + 1}章",
            "level": 1,
            "summary": f"第{i + 1}章的核心结论与关键数字 {i}。",
        })
    out = ChapterSummaryScheduler._book_summary_from_chapters(records, 300)
    assert "第30章" in out


def test_book_summary_skips_empty_chapter_records():
    from agent.rag.chapter_summarizer import ChapterSummaryScheduler

    records = [
        {"idx": 0, "title": "封面", "summary": "", "skipped": "empty"},
        {"idx": 1, "title": "正文", "summary": "关键事实 42。"},
    ]
    out = ChapterSummaryScheduler._book_summary_from_chapters(records, 300)
    assert "正文" in out and "关键事实 42" in out


def test_book_summary_filters_placeholder_and_noise():
    """占位符章节、版权页/水印/问句噪声不应进入全书摘要。"""
    from agent.rag.chapter_summarizer import ChapterSummaryScheduler

    records = [
        {"idx": 0, "title": "封面", "summary": "封面（正文较短）"},
        {"idx": 1, "title": "版权页",
         "summary": "ISBN 978-7-100 版权所有 定价 32.00元 出版社印刷。"},
        {"idx": 2, "title": "第一章 核心观点",
         "summary": "第一章 核心观点：这本书主张知行合一，知是行的主意，行是知的功夫。"
                    "谁必须往上走一层？"},
    ]
    out = ChapterSummaryScheduler._book_summary_from_chapters(records, 300)
    assert "正文较短" not in out
    assert "ISBN" not in out and "定价" not in out and "版权" not in out
    assert "？" not in out
    assert "第一章 核心观点：第一章 核心观点" not in out  # 去重前缀
    assert "知行合一" in out


def test_inline_summary_marks_empty_chapter(tmp_path):
    from agent.rag.chapter_summarizer import (
        build_book_summaries_inline, load_summaries_state)

    md = tmp_path / "doc.md"
    md.write_text("# 文档标题\n\n## 封面\n\n## 正文\n\n有内容的正文。\n", encoding="utf-8")
    build_book_summaries_inline(
        str(tmp_path), "doc.md", md.read_text(encoding="utf-8"), md_path=str(md))
    state = load_summaries_state(str(tmp_path))
    records = state["books"]["doc.md"]["chapters"]
    assert records[0].get("skipped") == "empty"
    assert records[1]["summary"]


class _FakeDigestStore:
    def __init__(self):
        self.docs = {}

    def upsert_document(self, **kwargs):
        self.docs[kwargs["doc_name"]] = kwargs

    def get_document_digest(self, doc_name):
        return self.docs.get(doc_name)


def test_no_heading_document_has_consistent_digest_and_chapters(tmp_path, monkeypatch):
    from agent.rag.engine import RAGEngine

    engine = RAGEngine(
        workspace=str(tmp_path), knowledge_base=str(tmp_path / "kb"),
        embed_background=False)
    store = _FakeDigestStore()
    monkeypatch.setattr(engine, "_get_store", lambda: store)
    md = tmp_path / "doc.md"
    md.write_text("这是一段没有标题的正文。", encoding="utf-8")
    digest = engine.build_and_store_digest(
        "doc.md", md.read_text(encoding="utf-8"), md_path=str(md))

    import json
    rec = store.docs["doc.md"]
    chapters = json.loads(rec["chapters"])
    assert chapters == [{"level": 1, "title": "doc.md"}]
    assert "doc.md" in digest
    state = load_summaries_state(str(tmp_path))
    assert state["books"]["doc.md"]["chapters"][0]["title"] == "doc.md"


def test_summary_chapters_override_uses_real_ebook_chapters(tmp_path, monkeypatch):
    import json
    from agent.rag.engine import RAGEngine

    engine = RAGEngine(
        workspace=str(tmp_path), knowledge_base=str(tmp_path / "kb"),
        embed_background=False)
    store = _FakeDigestStore()
    monkeypatch.setattr(engine, "_get_store", lambda: store)
    md = tmp_path / "book.md"
    md.write_text("# 书名\n\n# 目录\n- 第一章\n- 第二章\n\n## 第一章\n\n正文一。\n", encoding="utf-8")
    engine.build_and_store_digest(
        "book.md", md.read_text(encoding="utf-8"), md_path=str(md),
        digest="# 目录\n- 第一章\n- 第二章",
        chapters=[{"level": 1, "title": "第一章"}, {"level": 1, "title": "第二章"}],
        summary_chapters=[
            {"title": "第一章", "level": 1, "text": "真实第一章正文，结论 11。"},
            {"title": "第二章", "level": 1, "text": "真实第二章正文，结论 22。"},
        ])
    state = load_summaries_state(str(tmp_path))
    records = state["books"]["book.md"]["chapters"]
    assert [r["title"] for r in records] == ["第一章", "第二章"]
    assert "结论 22" in records[1]["summary"]
    assert "书名" not in [r["title"] for r in records]


def test_chapter_summaries_are_mode_gated(tmp_path, monkeypatch):
    import json
    from agent.rag.engine import RAGEngine

    engine = RAGEngine(
        workspace=str(tmp_path), knowledge_base=str(tmp_path / "kb"),
        embed_background=False)
    store = _FakeDigestStore()
    monkeypatch.setattr(engine, "_get_store", lambda: store)
    store.docs["in-library.md"] = {"doc_name": "in-library.md"}
    state_path = tmp_path / "rag" / "chapter_summaries.json"
    state_path.parent.mkdir(parents=True)
    state_path.write_text(json.dumps({"books": {
        "in-library.md": {"chapters": [
            {"idx": 0, "title": "第一章", "summary": "结论。"}]},
        "other.md": {"chapters": [
            {"idx": 0, "title": "别书", "summary": "串书结论。"}]},
    }}), encoding="utf-8")

    assert engine.get_chapter_summaries("in-library.md")
    assert engine.get_chapter_summaries("other.md") == []
