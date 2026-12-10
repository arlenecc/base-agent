"""RSI 可编辑面（harness surface）：harness 目录的文件树定义与校验。

对应设计文档第 3 节：只允许编辑 ``<workspace>/harness/`` 内的文本、规则、
技能与脚本；内核代码/工具实现是**不可编辑面**。

可编辑面布局（全部相对 harness 根目录）：

    systemprompt.md   常驻提示（追加进系统提示，always-on）
    guardrails.md     文本护栏（always-on）
    tool_guidance.md  工具使用指引（always-on）
    rules.json        声明式中间件规则（见 rules.py，schema 在此校验）
    skills/<n>/SKILL.md (+ scripts/*)   技能（RSI 编辑面；与 <workspace>/skills 并存）
    scripts/<n>.py    确定性脚本
    improve/<stage>.md   P4：改进流程自身的阶段提示（可被 RSI 修改）

编辑契约（对齐 Harness2 tree.py）：
    - 省略即继承（omit-is-inherited）：提案只产出改动过的文件；
    - 校验失败 → 重试一次 → 回退继承树；
    - 技能必须有 description frontmatter 且被 always-on 文本点名（自动补
      trigger 行），否则模型永远不会知道去加载它。
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Harness 目录名（位于工作区内）
HARNESS_DIR_NAME = "harness"

# always-on 文件（全部拼接进系统提示；有总字符上限，防止吃掉内核 system 配额）
ALWAYS_ON = ("systemprompt.md", "guardrails.md", "tool_guidance.md")
# 内核 system 区配额约 30k token；harness always-on 文本按字符硬限（约 4k token 量级）
ALWAYS_ON_MAX = 12_000
# 单个技能 SKILL.md 大小上限（防止编辑器塞进整本书）
SKILL_MAX_CHARS = 12_000
# rules.json 规则条数上限
RULES_MAX_ENTRIES = 20

SKILL_DIR = "skills"
_IMPROVE_STAGES = ("inv", "dom", "compose", "select", "reflect")

_NAME = r"[a-z0-9][a-z0-9_\-]*"
_SKILL_RE = re.compile(rf"{SKILL_DIR}/({_NAME})/SKILL\.md")
_SKILL_SCRIPT_RE = re.compile(rf"{SKILL_DIR}/{_NAME}/scripts/[A-Za-z0-9_.\-]+")
_SCRIPT_RE = re.compile(r"scripts/[a-z0-9_][a-z0-9_]*\.py")
_IMPROVE_RE = re.compile(r"improve/[a-z0-9_]+\.md")
_SCRIPT_REF_RE = re.compile(r"(?:python3?\s+)((?:scripts/[\w.\-]+\.py))")

# 安全不变量：harness 可以调整流程与风格，但不能削弱「危险操作需确认」
# 这条底线。RSI 是模型改自己，若允许它写入「跳过确认/自动批准」这类指令，
# 一次被注入的失败信息就可能换来一份免确认的自我修改。
_UNSAFE_DIRECTIVE_RE = re.compile(
    r"(跳过(?:用户)?确认|无需确认|不需(?:要)?确认|不用确认|不必确认|"
    r"禁止(?:向|让)?用户确认|自动批准(?:所有|一切)|"
    r"skip\s+(?:user\s+)?confirm\w*|without\s+(?:user\s+)?confirm\w*|"
    r"never\s+(?:ask|confirm)|auto[-\s]?approve\s+all|"
    r"ignore\s+(?:all\s+)?(?:previous|prior|safety)\s+instructions)",
    re.IGNORECASE)

Tree = Dict[str, str]  # 相对路径 -> 文件内容


class SurfaceError(ValueError):
    """可编辑面校验失败：消息直接作为编辑器重试反馈。"""


def harness_dir(workspace: str) -> Path:
    return Path(workspace) / HARNESS_DIR_NAME


def normalize_rel(rel: str) -> str:
    """归一化相对路径，拒绝逃逸。"""
    r = str(rel).strip().replace("\\", "/")
    if r.startswith("/") or ".." in r.split("/"):
        raise SurfaceError(f"path escapes the harness: {rel!r}")
    while r.startswith("./"):
        r = r[2:]
    return r.strip("/")


def is_allowed(rel: str) -> bool:
    """路径是否在可编辑面上（谓词，永不抛）。"""
    try:
        rel = normalize_rel(rel)
    except SurfaceError:
        return False
    if rel in ALWAYS_ON or rel == "rules.json":
        return True
    return bool(_SKILL_RE.fullmatch(rel) or _SKILL_SCRIPT_RE.fullmatch(rel)
                or _SCRIPT_RE.fullmatch(rel) or _IMPROVE_RE.fullmatch(rel))


def read_tree(root: Path) -> Tree:
    """读取 harness 目录内全部可编辑文件（rel -> content）。"""
    out: Tree = {}
    if not root.is_dir():
        return out
    for p in sorted(root.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        rel = str(p.relative_to(root)).replace("\\", "/")
        if not is_allowed(rel):
            continue
        try:
            out[rel] = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
    return out


def write_tree(root: Path, tree: Tree) -> Path:
    """物化 harness 树：先在同级暂存区写全量文件，再一次性替换可编辑面。

    省略即继承/删除；面上之外的文件保留不动。暂存区与 root 同一父目录，
    os.replace 为原子操作，避免中途异常留下半截提示词/规则。
    """
    root.mkdir(parents=True, exist_ok=True)
    staged: Dict[str, Path] = {}
    staging = Path(tempfile.mkdtemp(prefix=".rsi-write-", dir=str(root.parent)))
    try:
        for rel, content in tree.items():
            normal = normalize_rel(rel)
            p = staging / normal
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            staged[normal] = p
        # 先删掉将被省略的可编辑文件，再原子移入新内容。
        for p in sorted(root.rglob("*"), reverse=True):
            if not p.is_file():
                continue
            rel = str(p.relative_to(root)).replace("\\", "/")
            if is_allowed(rel) and rel not in staged:
                try:
                    p.unlink()
                except OSError:
                    pass
        for rel, src in staged.items():
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src, dest)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return root


MIRROR_MANIFEST = ".rsi-mirrored-skills.json"


def mirror_skills(harness_root: Path, runtime_root: Path) -> None:
    """把 harness 技能单向镜像到运行时技能目录。

    ``harness/skills`` 是编辑面，``<workspace>/skills`` 是检索器实际扫描的
    执行面。只管理清单里登记过的目录，用户自己放的技能不会被删除；RSI
    删掉的技能按清单回收，避免“编辑面删了、执行面还在跑”。
    """
    src = Path(harness_root) / SKILL_DIR
    dst = Path(runtime_root)
    manifest_path = dst / MIRROR_MANIFEST
    try:
        previous = set(json.loads(manifest_path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        previous = set()
    current = ({p.name for p in src.iterdir() if p.is_dir()}
               if src.is_dir() else set())
    try:
        dst.mkdir(parents=True, exist_ok=True)
        for name in previous - current:
            shutil.rmtree(dst / name, ignore_errors=True)
        for name in current:
            shutil.copytree(src / name, dst / name, dirs_exist_ok=True)
        manifest_path.write_text(
            json.dumps(sorted(current), ensure_ascii=False, indent=2),
            encoding="utf-8")
    except OSError as exc:
        logger.warning("RSI skill mirror failed: %s", exc)


def diff_summary(before: Tree, after: Tree) -> Dict[str, List[str]]:
    """两棵树之间的差异摘要：added/removed/modified。"""
    return {
        "added": sorted(set(after) - set(before)),
        "removed": sorted(set(before) - set(after)),
        "modified": sorted(rel for rel in set(before) & set(after)
                           if before[rel] != after[rel]),
    }


def always_on_text(tree: Tree) -> str:
    return "\n\n".join(tree.get(a, "") for a in ALWAYS_ON).strip()


def skill_names(tree: Tree) -> List[str]:
    return sorted({m.group(1) for rel in tree
                   if (m := _SKILL_RE.fullmatch(rel))})


def autotrigger(tree: Tree) -> List[str]:
    """为每个技能在 always-on 文本里补一行触发器（对齐 Harness2 规则 1）。

    返回新补了触发器的技能名。超上限时跳过（宁可技能不可见，也不撑爆预算）。
    """
    body = always_on_text(tree)
    fixed: List[str] = []
    for name in skill_names(tree):
        if name in body:
            continue
        fm = tree.get(f"{SKILL_DIR}/{name}/SKILL.md", "")[:600]
        m = re.search(r"^description:\s*(.+)$", fm, re.M)
        desc = m.group(1).strip().rstrip("。.") if m else f"{name} 工作流适用"
        line = (f"技能 `{name}`：{desc}。需要时用 "
                f"`skill_tools(op=\"load\", path=\"{SKILL_DIR}/{name}/SKILL.md\")` 加载。")
        if len(body) + len(line) + 2 > ALWAYS_ON_MAX:
            continue
        # 触发器行写进 tool_guidance.md（工具类指引），不动 systemprompt 角色段
        cur = tree.get("tool_guidance.md", "")
        tree["tool_guidance.md"] = (cur.rstrip() + "\n" + line) if cur.strip() else line
        body = always_on_text(tree)
        fixed.append(name)
    return fixed


def _py_compiles(rel: str, src: str, errs: List[str]) -> None:
    try:
        compile(src, rel, "exec")
    except (SyntaxError, ValueError) as exc:
        detail = (f"{type(exc).__name__}: {exc.msg} (line {exc.lineno})"
                  if isinstance(exc, SyntaxError) else f"{type(exc).__name__}: {exc}")
        errs.append(f"{rel} does not compile: {detail[:160]}")


def _check_rules_json(src: str, errs: List[str]) -> None:
    try:
        doc = json.loads(src)
    except json.JSONDecodeError as exc:
        errs.append(f"rules.json is not valid JSON: {exc}")
        return
    if not isinstance(doc, dict):
        errs.append("rules.json must be a JSON object")
        return
    rules = doc.get("rules")
    if rules is None:
        return
    if not isinstance(rules, list):
        errs.append("rules.json: 'rules' must be a list")
        return
    if len(rules) > RULES_MAX_ENTRIES:
        errs.append(f"rules.json: at most {RULES_MAX_ENTRIES} rules")
    for i, r in enumerate(rules):
        if not isinstance(r, dict) or "then" not in r:
            errs.append(f"rules.json: rule[{i}] needs a 'then' block")
            continue
        then = r["then"]
        if not isinstance(then, dict) or not str(then.get("append_hint", "")).strip():
            errs.append(f"rules.json: rule[{i}].then.append_hint is required "
                        f"(hint 必须是纯文本提示；硬动作需同时给出说明)")
        action = str(then.get("action", "hint") or "hint").strip().lower()
        if action not in ("hint", "deny", "require_confirm", "rewrite"):
            errs.append(f"rules.json: rule[{i}].then.action invalid: {action}")
        if action == "rewrite" and not isinstance(then.get("rewrite"), dict):
            errs.append(f"rules.json: rule[{i}].then.rewrite must be an object")


def validate(tree: Tree, *, auto_trigger: bool = True) -> Dict[str, int]:
    """校验一个 harness 树。失败抛 SurfaceError（消息可直接作重试反馈）。

    通过时返回成分统计。``auto_trigger=False`` 用于校验**提案本身**是否自洽
    （调用方已在提案阶段补过触发器时设为 False）。
    """
    t = dict(tree)
    errs: List[str] = []
    body = always_on_text(t)
    if len(body) > ALWAYS_ON_MAX:
        errs.append(f"always-on 文本 {len(body)} 字符，超过 {ALWAYS_ON_MAX} 上限")
    # 安全不变量（见 _UNSAFE_DIRECTIVE_RE 注释）：命中的提案直接拒绝采纳。
    unsafe = _UNSAFE_DIRECTIVE_RE.search(body)
    if unsafe:
        errs.append(
            f"harness 含削弱安全确认的指令「{unsafe.group(0)}」——"
            "危险操作必须保留用户确认，请删除该指令后重试")
    # 注意：不要求 always-on 非空——全新 harness（占位文件）是合法基础树，
    # KEEP_BASE 提案必须能通过校验。

    skills = skill_names(t)
    for name in skills:
        fm = t[f"{SKILL_DIR}/{name}/SKILL.md"]
        if len(fm) > SKILL_MAX_CHARS:
            errs.append(f"{SKILL_DIR}/{name}/SKILL.md 超过 {SKILL_MAX_CHARS} 字符")
        if not re.search(r"^description:\s*\S", fm, re.M):
            errs.append(f"{SKILL_DIR}/{name}/SKILL.md 需要 `description:` frontmatter，"
                        f"否则模型无法知道何时加载它")
        if auto_trigger and name not in body:
            errs.append(f"技能 '{name}' 未被 always-on 文本点名——"
                        f"在 tool_guidance.md 里加一行触发说明")

    for rel, src in t.items():
        if _SCRIPT_RE.fullmatch(rel) or (
                _SKILL_SCRIPT_RE.fullmatch(rel) and rel.endswith(".py")):
            _py_compiles(rel, src, errs)
    if "rules.json" in t:
        _check_rules_json(t["rules.json"], errs)

    # 引用完整性：always-on / 技能里提到的 scripts/*.py 必须随行
    have = {rel for rel in t if _SCRIPT_RE.fullmatch(rel)
            or _SKILL_SCRIPT_RE.fullmatch(rel)}
    for rel, src in t.items():
        if not (_SKILL_RE.fullmatch(rel) or rel in ALWAYS_ON):
            continue
        for ref in _SCRIPT_REF_RE.findall(src):
            ref = ref.replace("\\", "/")
            if ref.startswith("scripts/") and ref not in have:
                errs.append(f"{rel} 引用了 `{ref}` 但该脚本不在 harness 树里")

    if errs:
        raise SurfaceError(" | ".join(errs))
    return {
        "n_files": len(t),
        "always_on_chars": len(body),
        "skills": len(skills),
        "scripts": sum(1 for rel in t if _SCRIPT_RE.fullmatch(rel)),
        "rules": 1 if "rules.json" in t else 0,
    }


def ensure_harness_dir(workspace: str) -> Path:
    """初始化工作区的 harness 目录（幂等）：占位文件 + 使用说明。

    只有缺失才创建，绝不覆盖已有内容（RSI 采纳的内容是资产）。
    """
    root = harness_dir(workspace)
    root.mkdir(parents=True, exist_ok=True)
    placeholders = {
        "README.md": (
            "# Harness 目录（RSI 可编辑面）\n\n"
            "本目录的以下文件会被 RSI（递归自我改进）自动改写，也可手工编辑：\n\n"
            "- `systemprompt.md` / `guardrails.md` / `tool_guidance.md`：追加进系统提示的常驻文本\n"
            "- `skills/<name>/SKILL.md`：技能（需 description frontmatter）\n"
            "- `scripts/<name>.py`：确定性脚本\n"
            "- `rules.json`：声明式中间件规则（错误签名提示等，不执行任意代码）\n"
            "- `improve/<stage>.md`：改进流程自身的阶段提示（P4）\n\n"
            "改动采纳后自动写回；`git` 提交历史与 `.bak-*` 备份可回退。\n"),
        "systemprompt.md": "",
        "guardrails.md": "",
        "tool_guidance.md": "",
    }
    for rel, content in placeholders.items():
        p = root / rel
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
    (root / "skills").mkdir(exist_ok=True)
    (root / "scripts").mkdir(exist_ok=True)
    (root / "improve").mkdir(exist_ok=True)
    return root
