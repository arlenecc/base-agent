#!/usr/bin/env python3
"""扫描 md 目录 → 用本地大模型按前 200 字分类命名 → 移入 markdown/<类别>/ 并重命名。

三步（可单独运行，支持断点续传）：
  1. 遍历 MD_DIR 所有文件，读前 200 字，逐行写入 file.json
       每行一个 JSON 对象：{"path": "...", "name": "...", "head": "..."}
  2. 读取 CATEGORY_DIR 下所有一级目录名，写入 dir.json（分类列表）
  3. 读 dir.json 作为分类列表；逐行读 file.json，用大模型分析 head，
       得出文档名 + 归属类别；把原文件移动到 CATEGORY_DIR/<类别>/<文档名>.md，
       同名追加 -1/-2…，目录不存在则创建。

用法：
    # 先只生成 file.json / dir.json（不调模型、不移动）
    python tools/classify_md_files.py --step 1
    python tools/classify_md_files.py --step 2

    # 预览分类与移动计划（不实际移动，推荐先跑）
    python tools/classify_md_files.py --step 3 --dry-run --limit 20

    # 真正执行（--commit 才会移动文件；--limit 控制处理数量）
    python tools/classify_md_files.py --step 3 --commit --limit 100

    # 一次跑完三步
    python tools/classify_md_files.py --step all --commit

默认 2B 轻量模型 + Outlines 约束解码（强制输出合法 JSON、类别限定在 dir.json 内）。
若 Outlines 不可用则自动回退自由生成 + JSON 解析。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

# 让脚本能 import 项目内的 local.llm（脚本在 tools/ 下，根目录是上级）
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

MD_DIR = Path("/Volumes/ebook/app-space/md")
CATEGORY_DIR = Path("/Volumes/ebook/app-space/markdown")
FILE_JSON = Path("/Volumes/ebook/app-space/file.json")
DIR_JSON = Path("/Volumes/ebook/app-space/dir.json")
PROGRESS_JSON = Path("/Volumes/ebook/app-space/.classify_progress.json")

DEFAULT_MODEL = str(ROOT / "models" / "Qwen3.5-2B-MLX-4bit")
HEAD_CHARS = 200
# 目标目录下已有同名文件时加 -1/-2…；最多尝试次数
MAX_RENAME_TRIES = 1000


# ---------------------------------------------------------------------------
# Step 1: 扫描 md 目录 → file.json
# ---------------------------------------------------------------------------

def _read_head(path: Path, n: int = HEAD_CHARS) -> str:
    """读文件前 n 个字符（utf-8 优先，回退 gb18030）。"""
    for enc in ("utf-8", "gb18030", "latin-1"):
        try:
            with open(path, "r", encoding=enc, errors="strict") as f:
                return f.read(n).strip()
        except (UnicodeDecodeError, OSError):
            continue
    try:
        with open(path, "rb") as f:
            return f.read(n).decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def step1_scan() -> int:
    if not MD_DIR.is_dir():
        raise SystemExit(f"md 目录不存在: {MD_DIR}")
    count = 0
    with open(FILE_JSON, "w", encoding="utf-8") as out:
        for p in sorted(MD_DIR.rglob("*")):
            if not p.is_file():
                continue
            rec = {
                "path": str(p),
                "name": p.name,
                "head": _read_head(p),
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
            if count % 5000 == 0:
                print(f"  已扫描 {count} 个文件…", flush=True)
    print(f"[step1] 完成：{count} 个文件 → {FILE_JSON}")
    return count


# ---------------------------------------------------------------------------
# Step 2: 读取分类目录 → dir.json
# ---------------------------------------------------------------------------

def step2_categories() -> int:
    if not CATEGORY_DIR.is_dir():
        raise SystemExit(f"分类目录不存在: {CATEGORY_DIR}")
    dirs = sorted(
        p.name for p in CATEGORY_DIR.iterdir() if p.is_dir())
    DIR_JSON.write_text(
        json.dumps(dirs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[step2] 完成：{len(dirs)} 个分类 → {DIR_JSON}")
    return len(dirs)


# ---------------------------------------------------------------------------
# Step 3: 大模型分类命名 + 移动
# ---------------------------------------------------------------------------

def _load_llm(model_path: str):
    from agent.local.llm import LocalLLMClient
    return LocalLLMClient(
        path=model_path, backend="mlx", max_tokens=256,
        temperature=0.0, enable_thinking=False)


def _build_schema(categories: list):
    """构造约束 schema：title 字符串 + category 必须是分类列表之一。"""
    from pydantic import BaseModel, Field
    from typing import Literal

    Cat = Literal[tuple(categories)] if categories else str

    class ClassifyResult(BaseModel):
        title: str = Field(
            min_length=1,
            description="从文本中原样提取的书名或章节名（必须原文出现过，不得编造/翻译/概括）")
        category: Cat = Field(description="从给定分类中选一个最合适的")

    return ClassifyResult


def _classify_one(llm, head: str, name: str, categories: list) -> dict | None:
    """用大模型分析前 200 字，返回 {"title","category"}。"""
    system = (
        "你是文档分类与命名助手。任务是从文本中【提取】真实存在的名称作为文档名，"
        "严禁编造、翻译、概括或改写。规则（按优先级）：\n"
        "1. 若内容开头有书名（如 '# 书名'、'《书名》'、'书名：xxx'、封面标题、"
        "版权页里的书名），原样输出该书名；\n"
        "2. 若内容只是某本书的章节/片段，输出该章节标题（如 '## 第一章 xxx' 的原文）；\n"
        "3. 若前两项都找不到，但原文件名里含有书名（如 '人类简史-2'、'书名_part1'），"
        "只清理掉书名以外的字符（-2、_part1、扩展名等），保留书名本身；\n"
        "4. 实在找不到任何真实名称时，title 输出空字符串（不要瞎编）。\n"
        "title 必须是上述来源里【原样出现】的文字，不得新造。只输出 JSON。")
    user = (
        f"原文件名（仅第3种情况可参考，需清理非书名部分）：{name}\n"
        f"内容开头：\n{head}\n\n"
        f"分类列表：{json.dumps(categories, ensure_ascii=False)}\n"
        "请输出 {\"title\": \"原文中提取的书名/章节名\", \"category\": \"类别\"}。")
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    last_category = None
    # 优先约束解码（强制 category 属于分类列表、输出合法 JSON）
    chat_constrained = getattr(llm, "chat_constrained", None)
    if callable(chat_constrained):
        try:
            out = chat_constrained(messages, schema=_build_schema(categories),
                                   max_tokens=128)
            if isinstance(out, str):
                out = json.loads(out)
            if isinstance(out, dict):
                c = str(out.get("category") or "").strip()
                if c in categories:
                    last_category = c
                t = str(out.get("title") or "").strip()
                if c in categories and _validate_extracted_title(t, head, name):
                    return {"title": t, "category": c}
        except Exception as e:
            print(f"    [warn] 约束解码失败，回退自由生成: {e}", flush=True)

    # 回退：自由生成 + 手工解析
    if last_category is None:
        try:
            parts = []
            for ev in llm.chat_stream(messages, tools=None, temperature=0.0,
                                      enable_thinking=False, kv_group="aux",
                                      max_tokens=128):
                if ev.type == "content":
                    parts.append(ev.content)
                elif ev.type == "done":
                    break
            text = "".join(parts).strip()
            m = re.search(r"\{[\s\S]*\}", text)
            if m:
                data = json.loads(m.group(0))
                t = str(data.get("title", "")).strip()
                c = str(data.get("category", "")).strip()
                if c in categories:
                    last_category = c
                if c in categories and _validate_extracted_title(t, head, name):
                    return {"title": t, "category": c}
        except Exception as e:
            print(f"    [warn] 自由生成解析失败: {e}", flush=True)

    # 兜底：模型没给出可信名称时，从原文件名清理出书名（绝不编造）。
    # 分类取模型结果；连分类都没给则记为失败（让上层统计，不瞎放目录）。
    if last_category is None:
        return None
    fallback_title = _title_from_original_name(name)
    if not fallback_title or not _validate_extracted_title(fallback_title, head, name):
        return None
    print(f"    [info] 书名提取未通过校验，使用清理后的原文件名: {fallback_title}",
          flush=True)
    return {"title": fallback_title, "category": last_category}


def _title_from_original_name(name: str) -> str:
    """从原文件名清理出可能的书名（兜底：模型没提取出时的最后手段）。

    去掉扩展名、常见的 -数字/_partN/版本号/页码 等后缀与前后空白，
    只保留主体。绝不新造字符。
    """
    base = str(name or "")
    while re.search(r"\.(md|txt|epub|pdf|docx?|html?)$", base, re.I):
        base = re.sub(r"\.(md|txt|epub|pdf|docx?|html?)$", "", base, flags=re.I).strip()
    # 清理常见非书名后缀：-2、_part1、-v3、(1)、_final 等（可能连续多个）
    for _ in range(4):
        before = base
        base = re.sub(r"[\s_\-]*(\d+|part\s*[\d一二三四五六七八九十]+|v\d+|final|copy|副本)\s*$",
                      "", base, flags=re.I).strip()
        base = re.sub(r"[\s_\-]*\([^)]*\)\s*$", "", base).strip()
        if base == before:
            break
    return base.strip(" -_()[]")


def _validate_extracted_title(title: str, head: str, name: str) -> bool:
    """校验 title 是否真实来自原文或原文件名（防止模型编造）。"""
    t = str(title or "").strip()
    if not t or len(t) > 120:
        return False
    # 在文本开头中原样出现
    if t in (head or ""):
        return True
    # 或从原文件名清理后得到（第3种情况）
    if t == _title_from_original_name(name):
        return True
    # 清理掉标点/空白后仍匹配（容忍模型去掉书名号等）
    norm = lambda s: re.sub(r"[\s《》〈〉\"'“”‘’·\-_：:，,。.]", "", str(s))
    return bool(t) and norm(t) in norm(head or "")


def _safe_filename(title: str) -> str:
    """清洗文档名：去扩展名（避免 .md.md）、路径分隔符与非法字符。"""
    name = str(title or "").strip()
    # 去掉模型照抄文件名带来的扩展名（可能多重，如 a.md.md）
    while re.search(r"\.(md|txt|epub|pdf|docx?|html?)$", name, re.I):
        name = re.sub(r"\.(md|txt|epub|pdf|docx?|html?)$", "", name, flags=re.I).strip()
    name = re.sub(r'[\\/:*?"<>|\r\n\t]', "_", name).strip().strip(".")
    return (name or "未命名")[:120]


def _unique_target(folder: Path, title: str, src: Path) -> Path:
    """生成不冲突的目标路径；同名时加 -1/-2…（保留原扩展名）。"""
    ext = src.suffix or ".md"
    base = _safe_filename(title)
    for i in range(MAX_RENAME_TRIES):
        suffix = "" if i == 0 else f"-{i}"
        target = folder / f"{base}{suffix}{ext}"
        if target.exists():
            # 若目标就是源文件本身（已分类过），视为已就位
            if target.resolve() == src.resolve():
                return target
            continue
        return target
    raise RuntimeError(f"无法为 {title} 生成唯一文件名（尝试 {MAX_RENAME_TRIES} 次）")


def _load_progress() -> set:
    if PROGRESS_JSON.exists():
        try:
            return set(json.loads(PROGRESS_JSON.read_text(encoding="utf-8")))
        except Exception:
            pass
    return set()


def _save_progress(done: set) -> None:
    PROGRESS_JSON.write_text(
        json.dumps(sorted(done), ensure_ascii=False, indent=2), encoding="utf-8")


def step3_classify(model: str, dry_run: bool, limit: int = 0,
                   batch_log: int = 20) -> None:
    if not FILE_JSON.exists():
        raise SystemExit("file.json 不存在，请先运行 --step 1")
    if not DIR_JSON.exists():
        raise SystemExit("dir.json 不存在，请先运行 --step 2")
    categories = json.loads(DIR_JSON.read_text(encoding="utf-8"))
    if not categories:
        raise SystemExit("dir.json 分类列表为空")
    print(f"[step3] 分类数={len(categories)}，模型={model}，"
          f"模式={'预览' if dry_run else '实际移动'}")

    llm = _load_llm(model)
    done = _load_progress()
    processed = 0
    ok = fail = skipped = 0
    t_start = time.perf_counter()
    with open(FILE_JSON, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if limit and processed >= limit:
                break
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            src = Path(rec["path"])
            if not src.exists():
                skipped += 1
                continue
            if str(src) in done:
                skipped += 1
                continue

            result = _classify_one(llm, rec.get("head", ""), rec.get("name", ""),
                                   categories)
            processed += 1
            if result is None:
                fail += 1
                print(f"  [{lineno}] ✗ 分类失败: {src.name}", flush=True)
                continue

            folder = CATEGORY_DIR / result["category"]
            target = _unique_target(folder, result["title"], src)
            print(f"  [{lineno}] {src.name} → {result['category']}/"
                  f"{target.name}{' (预览)' if dry_run else ''}", flush=True)

            if not dry_run:
                try:
                    folder.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(src), str(target))
                    done.add(str(src))
                    if processed % batch_log == 0:
                        _save_progress(done)
                    ok += 1
                except Exception as e:
                    fail += 1
                    print(f"    [warn] 移动失败: {e}", flush=True)
            else:
                ok += 1

            if batch_log and processed % batch_log == 0:
                elapsed = time.perf_counter() - t_start
                print(f"  --- 已处理 {processed}，成功 {ok} 失败 {fail} "
                      f"跳过 {skipped}，耗时 {elapsed:.0f}s ---", flush=True)

    if not dry_run:
        _save_progress(done)
    if hasattr(llm, "close"):
        llm.close()
    print(f"[step3] 完成：处理 {processed}，成功 {ok}，失败 {fail}，"
          f"跳过 {skipped}，总耗时 {time.perf_counter()-t_start:.0f}s")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", default="all", choices=["1", "2", "3", "all"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--dry-run", action="store_true",
                    help="步骤3只预览不移动（默认预览则需显式 --commit）")
    ap.add_argument("--commit", action="store_true",
                    help="实际执行移动（与 --dry-run 互斥）")
    ap.add_argument("--limit", type=int, default=0,
                    help="步骤3最多处理多少个文件（0=全部）")
    ap.add_argument("--batch-log", type=int, default=20,
                    help="每处理多少个打印一次进度并保存断点")
    args = ap.parse_args()

    if args.dry_run and args.commit:
        raise SystemExit("--dry-run 与 --commit 不能同时指定")
    # 安全默认：步骤3 未显式 --commit 时强制预览
    dry_run = args.dry_run or not args.commit

    if args.step in ("1", "all"):
        step1_scan()
    if args.step in ("2", "all"):
        step2_categories()
    if args.step in ("3", "all"):
        step3_classify(args.model, dry_run=dry_run,
                       limit=args.limit, batch_log=args.batch_log)


if __name__ == "__main__":
    main()
