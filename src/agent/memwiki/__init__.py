"""记忆 Wiki：以 Markdown 词条 + SQLite FTS5 `memory` 表维护长期记忆。

对外主要入口：
- :class:`MemWikiStore` —— 词条读写、FTS5 BM25 加权检索与生命周期；
- :func:`extract_conversation` —— 从历史对话抽取记忆词条（允许空输出）；
- :func:`retrieve_for_turn` —— 每轮回复前的自动检索、阈值过滤与打分融合；
- :func:`dream_consolidate` —— 定期整理、去重、消解矛盾与遗忘/归档。
"""
from __future__ import annotations

from .store import (  # noqa: F401
    BM25_WEIGHTS,
    ARCHIVE_TAG,
    FORGOT_TAG,
    STATUS_ACTIVE,
    STATUS_ARCHIVED,
    STATUS_FORGOTTEN,
    TTL_BY_TYPE,
    MemWikiStore,
)
from .retrieve import build_injection, retrieve_for_turn  # noqa: F401
from .extract import extract_conversation  # noqa: F401
from .dream import dream_consolidate, spot_check  # noqa: F401
from .quality import lint_memwiki, organize_memwiki, validate_entry  # noqa: F401

__all__ = [
    "BM25_WEIGHTS", "ARCHIVE_TAG", "FORGOT_TAG",
    "STATUS_ACTIVE", "STATUS_ARCHIVED", "STATUS_FORGOTTEN", "TTL_BY_TYPE",
    "MemWikiStore", "retrieve_for_turn", "build_injection",
    "extract_conversation", "dream_consolidate", "spot_check",
    "validate_entry", "lint_memwiki", "organize_memwiki",
]
