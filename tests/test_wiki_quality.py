"""knowledge-wiki 质检/组织层的主应用实现测试。"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent.rag.wiki_quality import (  # noqa: E402
    FINDING_KEYS, find_stubs, lint_summary, organize_wiki, wiki_lint,
)


def _fm(name: str, *, aliases="[]", tags="[demo]") -> str:
    return (f"---\nname: {name}\ndescription: {name} entry\n"
            f"aliases: {aliases}\ntags: {tags}\n---\n")


def test_wiki_lint_reports_all_ten_finding_types():
    files = {
        "_index.md": "# Index\n\n## Where to start\n\n- [[good]] — good\n"
                     "- [[missing-index]] — missing\n",
        "good.md": _fm("good", aliases='[inc, dup]') +
                   "# Good\n\n[[missing]] and [[dir/page.md]].\n",
        "page.md": _fm("page") + "# Page\n\nIndexed by path only.\n",
        "Bad_Slug.md": _fm("Bad_Slug", aliases='[dup]') + "# Bad slug\n",
        "name-mismatch.md": _fm("other") + "# Mismatch\n",
        "stub.md": "MOVED TO [[good]]\n",
        "big.md": _fm("big") + "# Big\n" + ("x" * 200) + "\n",
    }
    findings = wiki_lint(files, large_bytes=50)
    assert set(findings) == set(FINDING_KEYS)
    assert findings["dangling_links"]
    assert findings["path_links"]
    assert findings["bad_slugs"]
    assert findings["name_mismatch"]
    assert findings["split_aliases"]
    assert findings["shared_aliases"]
    assert findings["stubs"]
    assert findings["not_indexed"]
    assert findings["indexed_missing"]
    assert findings["oversized"]
    assert "dangling links" in lint_summary(findings)


def test_find_stubs_follows_move_chain():
    files = {
        "a.md": "MOVED TO [[b]]\n",
        "b.md": "MOVED TO [[real]]\n",
        "real.md": _fm("real") + "# Real\n",
        "dead.md": "MOVED TO [[nowhere]]\n",
    }
    stubs = {path: (target, exists) for path, target, exists in find_stubs(files)}
    assert stubs["a.md"] == ("b", True)
    assert stubs["b.md"] == ("real", True)
    assert stubs["dead.md"] == ("nowhere", False)


def test_organize_merges_duplicates_rewrites_links_and_writes_meta(tmp_path):
    (tmp_path / "w-one.md").write_text(
        _fm("w-one", aliases='["Apple Inc."]', tags='[公司]') +
        "# Apple\n\n事实一：成立于 1976。\n\n见 [[Apple Inc.]]。\n",
        encoding="utf-8")
    (tmp_path / "w-two.md").write_text(
        _fm("w-two", aliases='[]', tags='[公司]') +
        "# Apple\n\n事实二：发布 iPhone。\n",
        encoding="utf-8")
    (tmp_path / "old.md").write_text("MOVED TO [[w-one]]\n", encoding="utf-8")

    result = organize_wiki(tmp_path)

    assert (tmp_path / "_index.md").is_file()
    assert (tmp_path / "SKILL.md").is_file()
    index = (tmp_path / "_index.md").read_text(encoding="utf-8")
    assert "## Where to start" in index and "[[w-one]]" in index
    skill = (tmp_path / "SKILL.md").read_text(encoding="utf-8")
    assert "CONFLICT:" in skill and "was X until" in skill
    assert "MOVED TO" not in skill

    survivors = [p for p in tmp_path.glob("*.md")
                 if p.name not in {"_index.md", "SKILL.md"}]
    texts = "\n".join(p.read_text(encoding="utf-8") for p in survivors)
    assert "成立于 1976" in texts and "发布 iPhone" in texts
    assert "事实二" in next(p.read_text(encoding="utf-8") for p in survivors
                           if p.name == "w-one.md")
    assert not any(p.name == "old.md" for p in survivors)
    assert "[[w-one" in texts or "[[" not in texts

    findings = wiki_lint({p.name: p.read_text(encoding="utf-8")
                          for p in tmp_path.glob("*.md")})
    assert findings["stubs"] == []
    assert findings["bad_slugs"] == []
    assert findings["name_mismatch"] == []
    assert findings["not_indexed"] == []
    assert findings["indexed_missing"] == []
    assert result["findings"]["stubs"] == []


def test_builder_runs_quality_layer_and_indexes_only_entries(tmp_path):
    from agent.rag.wiki_index import WikiBuilder, WikiStore

    source = tmp_path / "kb"
    source.mkdir()
    (source / "release.md").write_text(
        "# 发布说明\n\n版本 1.0 已发布。\n", encoding="utf-8")
    builder = WikiBuilder(tmp_path / "wiki", source)
    stats = builder.ensure_built()

    assert stats["built"] == 1
    assert (tmp_path / "wiki" / "_index.md").is_file()
    assert (tmp_path / "wiki" / "SKILL.md").is_file()
    findings = stats["organized"]["findings"]
    for key in ("bad_slugs", "name_mismatch", "dangling_links", "path_links",
                "split_aliases", "shared_aliases", "stubs", "not_indexed",
                "indexed_missing"):
        assert findings[key] == 0, (key, findings[key])
    assert stats["indexed"] == 1  # 元文件不进 FTS
    assert WikiStore(tmp_path / "wiki").search("发布说明")


def test_organize_is_deterministic_on_second_run(tmp_path):
    (tmp_path / "w-one.md").write_text(
        _fm("w-one") + "# One\n\nStable fact.\n", encoding="utf-8")
    first = organize_wiki(tmp_path)
    second = organize_wiki(tmp_path)
    assert "_index.md" in first["changed"] and "SKILL.md" in first["changed"]
    assert second["changed"] == []
