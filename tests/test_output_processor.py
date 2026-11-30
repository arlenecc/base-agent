"""output_processor 压缩链路回归测试。

覆盖 shell_run / code_run 输出后处理的关键契约：
  1. 分类正确（数据查询子命令不得误判为日志）；
  2. 显著信息不丢失（错误锚点、表头、首尾结果、git SHA）；
  3. 无效信息被压缩（进度行、库帧、重复噪声行）；
  4. 压缩结果不产生碎片（整行切分、总量 ≤ 预算、渲染 ≤ 内核 6000）；
  5. 与内核衔接（render 头 + body + [end] 结构、stderr 保底不重复）。
"""
from __future__ import annotations

import pytest

from agent.tools.output_processor import (
    classify_command, classify_genre, condense_traceback, extract_data,
    extract_effect, extract_log, fallback_extract, fold_duplicates, normalize,
    process_output, render_error, render_for_model,
)


# ---------------------------------------------------------------------------
# 分类
# ---------------------------------------------------------------------------

def test_classify_data_query_subcommands():
    # LOG 工具的数据查询子命令必须归 DATA，否则 exit=0 激进压缩只留尾部
    assert classify_command("pip list") == "DATA"
    assert classify_command("pip freeze") == "DATA"
    assert classify_command("pip install requests") == "LOG"
    assert classify_command("docker ps") == "DATA"
    assert classify_command("docker build .") == "LOG"
    assert classify_command("kubectl get pods") == "DATA"
    assert classify_command("go list ./...") == "DATA"
    assert classify_command("go test ./...") == "LOG"
    assert classify_command("npm ls") == "DATA"


def test_classify_basic():
    assert classify_command("ls -la") == "DATA"
    assert classify_command("pytest tests/") == "LOG"
    assert classify_command("rm -rf build") == "EFFECT"
    assert classify_command("git status") == "GIT_DATA"
    assert classify_command("git commit -m x") == "UNKNOWN"
    # 环境变量前缀 / sudo 包装
    assert classify_command("FOO=1 git diff") == "GIT_DATA"
    assert classify_command("sudo rm -rf /tmp/x") == "EFFECT"
    assert classify_command("python script.py") == "UNKNOWN"


def test_classify_genre_stderr_marker_not_json():
    """回归：process_output 注入的 [stderr] 分隔行不得触发 json genre。

    旧实现用 re.M 的 ``^\\s*[\\{\\[]`` 匹配任意行首，[stderr] 行首是 [，导致
    任何带 stderr 的输出都走 extract_data，日志提取器（锚点/行号）失效。
    """
    assert classify_genre("[stderr]\nTraceback (most recent call last):", "LOG") \
        == "traceback"
    assert classify_genre("[stderr]\nerror: x", "LOG") != "json"
    assert classify_genre('{"a": 1}', "LOG") == "json"
    assert classify_genre("plain text", "LOG") in ("log", "unknown")
    assert classify_genre("[stderr]\nplain", "DATA") == "data"


# ---------------------------------------------------------------------------
# 规范化
# ---------------------------------------------------------------------------

def test_normalize_progress_and_ansi():
    raw = "\x1b[31mDownloading 10%\rDownloading 50%\rDone\x1b[0m\nline2"
    assert normalize(raw) == "Done\nline2"


# ---------------------------------------------------------------------------
# 日志提取
# ---------------------------------------------------------------------------

def _pytest_fail_lines(n=500, fails=10):
    lines = ["=" * 60]
    lines += [f"test_feature_{i:03d} ... info line {i}" for i in range(n)]
    lines += ["=" * 60]
    lines += [f"FAILED test_feature_{i:03d} - assert {i} == {i+1}"
              for i in range(fails)]
    lines.append(f"{fails} failed, {n - fails} passed in 12.34s")
    return "\n".join(lines)


def test_extract_log_failure_keeps_error_anchors():
    body, hint = extract_log(_pytest_fail_lines(), "log", 1, 5200)
    assert "FAILED test_feature_005" in body
    assert "1 failed, 499 passed" in body or "failed" in body


def test_extract_log_success_keeps_head_and_summary():
    lines = ["=" * 60] + [f"test_ok_{i:03d} PASSED" for i in range(500)] + \
            ["=" * 60, "500 passed in 3.45s"]
    body, hint = extract_log("\n".join(lines), "log", 0, 5200)
    assert "500 passed" in body
    # 头部窗口必须在（表头/开头结果不丢）
    assert "test_ok_000" in body


def test_extract_log_traceback_folds_lib_frames():
    tb = "\n".join([
        "Traceback (most recent call last):",
        '  File "my_script.py", line 10, in main',
        "    do_thing()",
        '  File "/usr/lib/python3/site-packages/libmod.py", line 5, in do_thing',
        "    raise ValueError('boom')",
        '  File "/usr/lib/python3/site-packages/libmod.py", line 6, in inner',
        "    pass",
        "ValueError: boom",
    ])
    body, hint = extract_log(tb, "traceback", 1, 5200)
    assert "ValueError: boom" in body
    assert "my_script.py" in body
    assert "libmod.py" not in body


def test_extract_log_collapses_progress_lines():
    lines = [f"Downloading pkg{i} (10MB)" for i in range(100)] + ["Done"]
    body, hint = extract_log("\n".join(lines), "log", 0, 5200)
    # 中间的进度行全部丢弃，只留最后一条（通常是完成行）
    assert "Downloading pkg50" not in body
    assert "Downloading pkg99" in body
    assert "Done" in body


def test_extract_log_success_keeps_install_stats():
    """需求：exit=0 激进压缩要保留「装了多少包、耗时多少」等统计行。"""
    pip = "\n".join([
        "Collecting foo", "Collecting bar",
        "Downloading foo-1.0.tar.gz (10MB)",
        "Installing collected packages: foo, bar",
        "Successfully installed bar-2.0 foo-1.0",
    ])
    body, hint = extract_log(pip, "log", 0, 5200)
    assert "Successfully installed bar-2.0 foo-1.0" in body
    npm = "\n".join([
        "npm warn deprecated x", "added 120 packages in 3.2s",
    ])
    body2, _ = extract_log(npm, "log", 0, 5200)
    assert "added 120 packages in 3.2s" in body2


def test_extract_log_failure_stderr_priority():
    """需求：退出码非 0 时 stderr 几乎全保留（不被 stdout 头/锚点挤掉）。"""
    stdout = "\n".join(f"build step {i} ..." for i in range(500))
    stderr = "\n".join(f"ERROR: failed module {i}" for i in range(60))
    combined = stdout + "\n[stderr]\n" + stderr
    body, hint = extract_log(combined, "log", 1, 5200)
    # 开头、中间、结尾的 stderr 行都在
    assert "failed module 0" in body
    assert "failed module 30" in body
    assert "failed module 59" in body
    assert len(body) <= 5200


def test_extract_log_jest_keeps_failure_details():
    jest = "\n".join([
        "PASS tests/a.test.js",
        "FAIL tests/b.test.js",
        "  ● b › does thing",
        "    Expected: 1",
        "    Received: 2",
        "Tests: 1 failed, 1 passed, 2 total",
    ])
    body, hint = extract_log(jest, "jest", 1, 5200)
    assert "Expected: 1" in body
    assert "Received: 2" in body


def test_extract_effect_failure_returns_stderr():
    body, hint = extract_effect("", "rm: cannot remove 'x': Permission denied", 1)
    assert "Permission denied" in body
    body2, _ = extract_effect("created dir", "", 0)
    assert body2 == "操作成功：created dir"
    body3, _ = extract_effect("", "", 0)
    assert "操作成功" in body3


# ---------------------------------------------------------------------------
# 数据提取
# ---------------------------------------------------------------------------

def test_extract_data_small_keeps_complete():
    text = "a\nb\nc"
    body, hint = extract_data(text, "data", 5200)
    assert body == text


def test_extract_data_large_head_tail_no_fragments():
    """回归：旧实现按字符切 1500+1500，行被拦腰砍断产生 "sion" 之类碎片。"""
    lines = [f"line {i:04d} " + "x" * 55 for i in range(100)]
    body, hint = extract_data("\n".join(lines), "data", 5200)
    assert "line 0000 " in body
    assert "line 0099 " in body
    # 每一行都必须是完整的原始行
    for ln in body.splitlines():
        if "省略" in ln:
            continue
        assert ln.startswith("line ") and "xxxx" in ln
    assert len(body) <= 5200


def test_extract_data_json_schema_and_samples():
    import json
    data = [{"id": i, "name": f"item{i}"} for i in range(500)]
    body, hint = extract_data(json.dumps(data), "json", 5200)
    assert "JSON 概览" in body
    assert "记录数=500" in body
    assert "item0" in body


# ---------------------------------------------------------------------------
# 折叠去重
# ---------------------------------------------------------------------------

def test_fold_exact_duplicates():
    out, saved = fold_duplicates(["a", "a", "a", "b"])
    assert out == ["a  [重复 ×3]", "b"]
    assert saved == 2


def test_fold_template_merges_log_noise():
    # 日志噪声（INFO/通过项）：模板相同 → 折叠 ×N（需求点 6）
    lines = [f"2026-11-30 10:00:{i:02d} INFO processing item {i}"
             for i in range(5)]
    out, saved = fold_duplicates(lines)
    assert saved == 4
    assert "重复 ×5" in out[0]
    # 通过项也折叠（"折叠通过项"）
    out2, _ = fold_duplicates([f"PASSED test {i}" for i in range(5)])
    assert len(out2) == 1 and "重复 ×5" in out2[0]


def test_fold_protects_critical_lines():
    """显著性错误行豁免模板折叠：哪一项失败是诊断关键，必须逐条可辨。"""
    lines = [f"ERROR: item {i} failed with reason {i}" for i in range(5)]
    out, saved = fold_duplicates(lines)
    assert saved == 0
    assert len(out) == 5


def test_fold_does_not_merge_distinct_data_lines():
    """回归：数据型禁用模板折叠——模板相同的普通数据行（仅数字不同）不合并。"""
    lines = [f"metric value {i}" for i in range(5)]
    out, saved = fold_duplicates(lines, template=False)
    assert saved == 0
    assert len(out) == 5


def test_fold_does_not_merge_git_shas():
    """回归：git log 相同 message 的不同 SHA 不能被折成一行。"""
    lines = [f"{'abcdef0123456789abcdef'[i % 8:i % 8 + 8]} Bump version"
             for i in range(10)]
    out, saved = fold_duplicates(lines, template=False)
    assert saved == 0
    assert len(out) == 10


# ---------------------------------------------------------------------------
# 兜底提取
# ---------------------------------------------------------------------------

def test_fallback_respects_budget_and_keeps_tail():
    lines = ["head " + str(i) for i in range(100)] + \
            ["ERROR: boom"] + ["tail " + str(i) for i in range(100)]
    text = "\n".join(lines)
    body, hint = fallback_extract(text, 800)
    assert len(body) <= 800
    # 尾部（错误摘要所在）必须保留，哪怕预算很小
    assert "tail 99" in body


# ---------------------------------------------------------------------------
# 全链路 process_output
# ---------------------------------------------------------------------------

def _ws(tmp_path):
    return str(tmp_path)


def test_process_output_pip_list_preserves_head(tmp_path):
    out = "\n".join(f"Package{i:<8} 1.{i}.0" for i in range(300))
    meta = process_output(_ws(tmp_path), "pip list", out, "", 0, 1.0)
    assert meta["class"] == "DATA"
    assert "Package0" in meta["stdout"]
    assert "Package299" in meta["stdout"]


def test_process_output_failure_log_uses_log_extraction(tmp_path):
    stdout = "\n".join(
        f"2026-11-30 10:00:{i:02d} INFO processing item {i}" for i in range(600))
    stderr = "\n".join(
        f"ERROR: item {i} failed" for i in range(100))
    meta = process_output(_ws(tmp_path), "make build", stdout, stderr, 1, 1.0)
    # 旧实现 bug：genre 被 [stderr] 误判为 json → 走数据型，锚点与行号全丢
    assert meta["genre"] == "log"
    assert "ERROR: item" in meta["stdout"]
    rendered = render_for_model(meta)
    assert len(rendered) < 6000  # 不得超过内核 max_tool_chars
    assert "[end]" in rendered


def test_process_output_unknown_data_table(tmp_path):
    table = "name value status\n" + "\n".join(
        f"row_{i:03d}  {i*7}  {'ok' if i % 3 else 'warn'}" for i in range(400))
    meta = process_output(_ws(tmp_path), "python script.py", table, "", 0, 1.0)
    # "warn" 状态列不是错误锚点，必须走数据型 head+tail 保留大部分行
    assert "name value status" in meta["stdout"]
    assert meta["stdout"].count("row_") > 100


def test_process_output_git_log_no_folding(tmp_path):
    out = "\n".join(
        f"{'abcdef0123456789abcdef'[i % 8:i % 8 + 8]} Bump version"
        for i in range(300))
    meta = process_output(_ws(tmp_path), "git log --oneline", out, "", 0, 1.0)
    assert meta["class"] == "GIT_DATA"
    assert "[重复 ×" not in meta["stdout"]  # 不同 SHA 不得折叠


def test_process_output_short_uncompressed(tmp_path):
    meta = process_output(_ws(tmp_path), "echo hi", "hi\n", "", 0, 1.0)
    assert meta["compressed"] is False
    assert "hi" in meta["stdout"]


def test_process_output_folds_noise_keeps_errors(tmp_path):
    """日志正文：INFO 噪声模板折叠；显著性错误行逐条保留（哪项失败可辨）。"""
    stdout = "\n".join(
        f"2026-11-30 10:00:{i:02d} INFO processing item {i}" for i in range(300))
    stderr = "\n".join(f"ERROR: item {i} failed" for i in range(100))
    meta = process_output(_ws(tmp_path), "make build", stdout, stderr, 1, 1.0)
    assert "[重复 ×" in meta["stdout"]          # INFO 噪声被折叠
    assert meta["stdout"].count("ERROR: item") == 100  # 错误行逐条保留


def test_process_output_stderr_fallback_not_duplicated(tmp_path):
    # 触发压缩路径：stderr 锚点已被日志提取器以行号前缀收进正文时，
    # 保底块不得重复附加（正文里 "fatal thing" 只出现一次）。
    lines = [f"ok line {i}" for i in range(600)]
    stderr = "ERROR: fatal thing"
    meta = process_output(_ws(tmp_path), "make x", "\n".join(lines), stderr, 1, 1.0)
    assert meta["compressed"] is True
    assert meta["stdout"].count("fatal thing") == 1


def test_render_header_structure(tmp_path):
    meta = process_output(_ws(tmp_path), "ls", "a\nb", "", 0, 1.0)
    rendered = render_for_model(meta)
    assert rendered.startswith("[out] exit=0")
    assert "id=" in rendered
    assert rendered.endswith("[end]")


def test_render_header_includes_elapsed(tmp_path):
    meta = process_output(_ws(tmp_path), "ls", "a\nb", "", 0, 3.5)
    rendered = render_for_model(meta)
    assert "3.5s" in rendered


def test_meta_lines_stats(tmp_path):
    out = "\n".join(f"Package{i:<8} 1.{i}.0" for i in range(300))
    meta = process_output(_ws(tmp_path), "pip list", out, "", 0, 1.0)
    assert meta["lines"]["total"] == 300
    assert meta["lines"]["kept"] == len(meta["stdout"].splitlines())


def test_render_error_signal_labels():
    # 被 SIGKILL/OOM：显式告知，避免模型误判成代码逻辑错误
    err = render_error({"exit_code": -9, "log_id": "abc"})
    assert "SIGKILL" in err and "OOM" in err
    assert "命令超时" in render_error({"exit_code": -1, "log_id": "abc"})
    assert "用户取消" in render_error({"exit_code": -2, "log_id": "abc"})
    assert "Exit code 1" in render_error({"exit_code": 1, "log_id": "abc"})


# ---------------------------------------------------------------------------
# traceback 专用压缩（code_run 异常路径）
# ---------------------------------------------------------------------------

def test_condense_traceback_keeps_exception_folds_lib():
    tb = "\n".join([
        "Traceback (most recent call last):",
        '  File "user_code.py", line 3, in f',
        "    bad()",
        '  File "/x/lib/python3/site-packages/pkg/a.py", line 1, in bad',
        "    raise RuntimeError('kaboom')",
        "RuntimeError: kaboom",
    ])
    out = condense_traceback(tb, max_chars=1000)
    assert "RuntimeError: kaboom" in out
    assert "user_code.py" in out
    assert "site-packages" not in out


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
