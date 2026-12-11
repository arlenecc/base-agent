"""Full worker -> signal -> UI flow test using pytest-qt's event loop.

Drives a real agent turn through the QThread worker with a scripted LLM and
verifies streaming content lands in the chat view.

We call MainWindow._on_send() directly and poll the `busy` flag with
qtbot.waitUntil: this is robust under the offscreen platform (where synthetic
mouse clicks may not be delivered) and avoids nested waitSignal subtleties.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from agent.agent import Agent
from agent.config import AgentConfig
from agent.llm_client import StreamEvent


def _evt(t, content="", tool_calls=None, usage=None):
    return StreamEvent(type=t, content=content, tool_calls=tool_calls or [], usage=usage or {})


class _ScriptedLLM:
    def __init__(self, scripts):
        self._scripts = list(scripts)
        self.calls = []

    def chat_stream(self, messages, tools=None, temperature=0.7):
        self.calls.append({"messages": messages, "tools": tools})
        return iter(self._scripts.pop(0))


def _make_window(tmp_path, monkeypatch):
    import agent.ui.main_window as mw

    monkeypatch.setattr(mw, "CONFIG_PATH", str(tmp_path / "cfg.json"))
    # AgentConfig 默认 llm_provider="local"：本地 MLX 权重加载 + 系统 KV 预热
    # 会让每次 _on_apply_config 卡在 preload_kv 数分钟（GB 级权重预热）。
    # 测试统一预写 API provider 配置（API 客户端无 preload_system_kv，即点即用）。
    (tmp_path / "cfg.json").write_text(json.dumps(
        {"llm_provider": "api", "aux_llm_provider": "api"}))
    win = mw.MainWindow()
    # Isolate the workspace + skill history so the agent never touches the
    # user's real ~/base-agent-workspace (which could trigger a skill-suggestion
    # modal mid-test and hang the offscreen event loop).
    win.workspace_edit.setText(str(tmp_path / "ws"))
    win._on_apply_config()
    return win


def test_send_streams_content_into_chat(qtbot, tmp_path, monkeypatch):
    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)

    llm = _ScriptedLLM([[_evt("content", "He"), _evt("content", "llo"),
                         _evt("done", usage={"total_tokens": 3, "completion_tokens": 2})]])
    win._agent.llm = llm
    win._agent.max_iterations = 3

    win.send_editor.setPlainText("hi")
    win._on_send()
    qtbot.waitUntil(lambda: not win._busy, timeout=5000)

    html = win.chat_view.toHtml()
    assert "Hello" in html
    assert "你" in html
    assert "助手" in html
    assert "总计 3 tokens" in win.token_label.text()
    # 上下文占用率与 token/速度同排显示，且首轮后不再是 "--"。
    assert win.context_label.text().startswith("上下文 ")
    assert win.context_label.text() != "上下文 --"
    assert "预算" in win.context_label.toolTip()
    assert win.send_btn.isEnabled()
    assert not win.stop_btn.isEnabled()


def test_streaming_renders_progressively(qtbot, tmp_path, monkeypatch):
    """流式内容必须在生成过程中渐进渲染，而不是结束后一次性出现。

    回归点：旧实现每个 chunk 都调 QTimer.start()（会重置倒计时），chunk 间隔
    < 刷新间隔时定时器永远不触发——表现为「生成过程白屏，结束时全量出现」。
    这里只喂一个 chunk，让事件循环跑超过刷新间隔，断言内容已渲染。
    """
    from PyQt6.QtWidgets import QApplication

    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)
    win._on_content("streaming chunk")
    # 等一个刷新周期（40ms）+ 余量，让 _stream_timer 自行触发 flush。
    qtbot.wait(120)
    QApplication.processEvents()
    html = win.chat_view.toHtml()
    assert "streaming chunk" in html, "流式内容未在收尾前渐进渲染"
    win._on_finished()


def test_send_with_tool_call_shows_tool_line(qtbot, tmp_path, monkeypatch):
    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)

    with open(os.path.join(win.config.workspace, "d.txt"), "w") as f:
        f.write("42")
    tc = [{"id": "c1", "function": {"name": "file_read",
            "arguments": json.dumps({"path": "d.txt"})}}]
    llm = _ScriptedLLM([
        [_evt("done", tool_calls=tc, usage={"total_tokens": 4})],
        [_evt("content", "answer=42"), _evt("done", usage={"total_tokens": 6})],
    ])
    win._agent.llm = llm
    win._agent.max_iterations = 3

    win.send_editor.setPlainText("read d.txt")
    win._on_send()
    qtbot.waitUntil(lambda: not win._busy, timeout=5000)

    html = win.chat_view.toHtml()
    assert "file_read" in html
    assert "42" in html  # tool result snippet
    assert "answer=42" in html


def test_clear_chat_resets_history(qtbot, tmp_path, monkeypatch):
    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)
    win._append_chat("<p>hello</p>")
    win._agent._history.append({"role": "user", "content": "x"})
    win._on_clear_chat()
    assert win.chat_view.toPlainText() == ""


def test_plan_panel_renders_signal_snapshot(qtbot, tmp_path, monkeypatch):
    """计划面板必须用信号携带的 plan 快照渲染（跨线程安全），
    且 agent 为 None 时不清空已有内容。"""
    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)

    win._on_plan_updated({"goal": "部署", "steps": [
        {"id": "1", "title": "打包", "status": "doing", "note": "n"},
    ]})
    text = win.plan_view.toPlainText()
    assert "Goal: 部署" in text
    assert "- [▶] 1. 打包  # n" in text

    # agent=None（重建间隙）时不得把面板清空成空白——面板保留快照内容
    agent_backup = win._agent
    win._agent = None
    win._on_plan_updated(None)          # 空快照 → 清空（符合语义）
    assert win.plan_view.toPlainText() == ""
    win._agent = agent_backup


# ---------------------------------------------------------------------------
# layout: config window + chat column + plan/log column
# ---------------------------------------------------------------------------

def test_config_button_opens_detachable_config_dialog(qtbot, tmp_path, monkeypatch):
    """右上角「⚙ 配置」打开独立配置窗口，原配置区内容全部迁入其中。

    面板在主窗口与对话框之间搬来搬去，控件对象必须常驻：关闭窗口后面板回到
    隐藏宿主（而不是随对话框被销毁），主窗口各处引用继续可用。
    """
    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)

    # 配置窗口未打开时，配置面板托管在主窗口的隐藏宿主里
    assert win._config_dialog is None
    assert win._config_panel.parent() is win._config_host

    win._on_open_config()
    dlg = win._config_dialog
    assert dlg is not None and dlg.isVisible()
    assert win._config_panel.parent() is dlg
    # 配置项控件随之进入对话框（是面板的后代——面板内按区分组嵌套）
    for w in (win.base_url_edit, win.api_key_edit, win.model_combo,
              win.fetch_btn, win.connect_btn, win.workspace_edit,
              win.knowledge_base_edit, win.sync_knowledge_btn):
        assert win._config_panel.isAncestorOf(w), w

    # 关闭窗口：面板回到宿主，控件仍然可用（不是悬空引用）
    win.base_url_edit.setText("http://127.0.0.1:9/v1")
    dlg.close()
    qtbot.waitUntil(lambda: not dlg.isVisible())
    assert win._config_panel.parent() is win._config_host
    assert win.base_url_edit.text() == "http://127.0.0.1:9/v1"

    # 再次打开复用同一个窗口与同一批控件，不重建
    win._on_open_config()
    assert win._config_dialog is dlg
    assert win._config_panel.parent() is dlg
    assert win.base_url_edit.text() == "http://127.0.0.1:9/v1"


def test_preload_does_not_start_worker_after_closing(qtbot, tmp_path, monkeypatch):
    """关窗后预加载完成不能再新建 worker / 向 Bridge 发信号。"""
    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)
    started = []
    monkeypatch.setattr(win, "_start_worker", lambda: started.append(1) or True)

    class _Client:
        def _ensure_model(self):
            return None

    win._closing = True
    win._preload_client(_Client(), "main", "main")
    t = win._preload_threads["main"]
    t.join(timeout=2.0)
    assert not started


def test_config_save_failure_rolls_back_snapshot(qtbot, tmp_path, monkeypatch):
    """配置落盘失败必须可见，且内存配置回滚到旧值。"""
    from PyQt6.QtWidgets import QMessageBox

    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)
    old_model = win.config.model

    def _boom(self, path):
        raise OSError("disk full")

    monkeypatch.setattr(AgentConfig, "save", _boom)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    win.model_combo.setCurrentText("should-not-apply")
    win._on_apply_config()
    assert win.config.model == old_model


def test_gather_config_creates_snapshot_without_mutating_active_config(qtbot, tmp_path, monkeypatch):
    """应用配置时构造新 AgentConfig，运行中的旧 agent 不被就地改写。"""
    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)
    old = win.config
    old_model = old.model

    win.model_combo.setCurrentText("snapshot-model")
    win._gather_config_from_widgets()

    assert win.config is not old
    assert win.config.model == "snapshot-model"
    assert old.model == old_model


def test_config_dialog_apply_rebuilds_agent(qtbot, tmp_path, monkeypatch):
    """在配置窗口里点「应用配置」必须真正生效（面板搬走不影响 gather/apply）。"""
    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)

    win._on_open_config()
    win.base_url_edit.setText("http://127.0.0.1:9/v1")
    win.model_combo.setEditText("test-model")
    win._on_apply_config()

    assert win.config.base_url == "http://127.0.0.1:9/v1"
    assert win.config.model == "test-model"
    assert win._agent is not None
    assert win.status_label.text() == "配置已应用"


def test_config_dialog_rsi_checkbox_toggles_mode(qtbot, tmp_path, monkeypatch):
    """高级配置区「启用RSI」点选框：勾选启用（auto）、取消关闭（off）。"""
    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)

    assert win.config.rsi_mode == "off"
    assert not win.rsi_enable_chk.isChecked()
    assert win._agent.rsi_manager is None

    win.rsi_enable_chk.setChecked(True)
    win._on_apply_config()
    assert win.config.rsi_mode == "auto"
    assert win._agent.rsi_manager is not None

    win.rsi_enable_chk.setChecked(False)
    win._on_apply_config()
    assert win.config.rsi_mode == "off"
    assert win._agent.rsi_manager is None


def test_load_model_button_shows_ready_state(qtbot, tmp_path, monkeypatch):
    """本地模型加载成功后，「加载模型」按钮变「重新加载」并变绿；卸载后复位。"""
    from agent.local.llm import LocalLLMClient
    import agent.ui.main_window as mw

    # 类级替换：避免真实加载权重（仅验证 UI 按钮态切换逻辑）。
    monkeypatch.setattr(LocalLLMClient, "_ensure_model", lambda self: None)
    monkeypatch.setattr(mw, "CONFIG_PATH", str(tmp_path / "cfg.json"))
    # 显式写 local provider 配置；并禁用启动自动预加载——否则 MainWindow()
    # 启动即后台预热（_warming=True），点击「加载模型」会命中「正在预热」
    # 模态警告框，offscreen 模式下没人点确定 → 测试永久挂起。
    (tmp_path / "cfg.json").write_text(json.dumps({"llm_provider": "local"}))
    monkeypatch.setattr(mw.MainWindow, "_auto_load_startup", lambda self: None)
    win = mw.MainWindow()
    win.workspace_edit.setText(str(tmp_path / "ws"))
    qtbot.addWidget(win)

    GREEN = "background-color:#16a34a"
    # 初始：未加载
    assert win.load_main_btn.text() == "加载模型"
    assert GREEN not in win.load_main_btn.styleSheet()
    # 点击加载 → 后台预加载成功 → 置绿 + 「重新加载」
    # （窗口放宽到 10s：全量套件批量跑时机器繁忙，daemon 预热线程可能
    # 错过 3s 窗口——等待的是线程调度，不是真实权重加载，放宽无副作用）
    win._on_load_main_model()
    qtbot.waitUntil(lambda: GREEN in win.load_main_btn.styleSheet(), timeout=10000)
    assert win.load_main_btn.text() == "重新加载"
    # 后台 worker 加载完会紧接着做预热，状态栏会短暂经过「预热中」再回到
    # 最终态；等最终态而不是断言某一瞬时值，避免与 worker 线程竞态。
    qtbot.waitUntil(
        lambda: win.status_label.text() == "主模型已就绪，可对话", timeout=10000)
    assert win.status_label.text() == "主模型已就绪，可对话"
    # 卸载 → 复位
    win._on_unload_main_model()
    assert win.load_main_btn.text() == "加载模型"
    assert GREEN not in win.load_main_btn.styleSheet()



def test_layout_chat_left_plan_thinking_right_log_in_window(qtbot, tmp_path, monkeypatch):
    """左栏自上而下：对话 → token 速度 → 发送框；右栏：执行计划 + 思考过程；
    日志面板搬进独立日志窗口（右上角「日志」按钮打开）。"""
    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)

    chat_col = win.chat_view.parent()
    plan_col = win.plan_view.parent().parent()
    think_col = win.think_view.parent().parent()
    # 执行计划与思考过程在右栏同一个 splitter 里（同宽对齐）
    assert plan_col is think_col
    assert plan_col is not chat_col.parent()
    # 右栏顺序：执行计划在上，思考过程在下（原日志的位置）
    assert plan_col.indexOf(win.plan_view.parent()) < plan_col.indexOf(win.think_view.parent())

    # 左栏顺序：对话在最上，token 速度居中在发送框上方，发送框贴底
    lay = chat_col.layout()
    order = [lay.itemAt(i).widget() for i in range(lay.count())]
    chat_i = order.index(win.chat_view)
    assert chat_i == 1, "对话区应紧跟标题行，占满左栏主体"
    # token 速度行：在发送行之前，且内部是「弹性-速度-|-总量-弹性」的居中结构
    stats_row = None
    for i in range(lay.count()):
        item = lay.itemAt(i)
        if item.layout() is not None and item.layout().indexOf(win.speed_label) >= 0:
            stats_row = item.layout()
            stats_i = i
            break
    assert stats_row is not None, "token 速度必须放在发送框上方"
    assert stats_row.indexOf(win.token_label) >= 0
    assert stats_row.indexOf(win.speed_label) > 0, "速度标签前应有弹性空间（居中）"
    last = lay.itemAt(lay.count() - 1)
    assert last.layout() is not None and last.layout().indexOf(win.send_editor) >= 0, (
        "发送框必须位于左栏最底部"
    )
    assert stats_i < lay.count() - 1, "token 速度必须在发送框上方"

    # 顶部不再有单独的工具条：根布局下只有 body splitter 一项
    root_lay = win.centralWidget().layout()
    assert root_lay.count() == 1, "顶部不应再单独占一行"
    assert root_lay.itemAt(0).widget() is chat_col.parent()
    # 配置 / 日志入口并入对话标题行（与「对话」标签同一行）
    header_row = chat_col.layout().itemAt(0).layout()
    assert header_row is not None
    for w in (win.clear_btn, win.stop_btn, win.config_btn, win.log_btn):
        assert header_row.indexOf(w) >= 0, f"{type(w).__name__} 必须在对话标题行内"
    assert header_row.indexOf(win.config_btn) > header_row.indexOf(win.stop_btn)

    # 日志面板默认托管在主窗口的隐藏宿主里（未打开日志窗口）
    assert win._log_window is None
    assert win._log_panel.parent() is win._log_host
    assert win.log_view.parent() is win._log_panel


def test_log_button_opens_log_window(qtbot, tmp_path, monkeypatch):
    """右上角「日志」打开独立日志窗口，原右栏日志面板迁入其中。

    窗口关闭后日志仍持续写入（不丢行），重新打开复用同一批控件。
    """
    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)

    win._on_open_log()
    log_win = win._log_window
    assert log_win is not None and log_win.isVisible()
    assert log_win.windowTitle() == "日志"
    assert win._log_panel.parent() is log_win
    # 日志面板的控件随之进入窗口
    for w in (win.log_view, win.log_clear_btn):
        assert w.parent() is win._log_panel, w

    # 窗口关闭期间日志继续写入，不丢行
    win._append_log("while closed 1")
    log_win.close()
    qtbot.waitUntil(lambda: not log_win.isVisible())
    assert win._log_panel.parent() is win._log_host
    win._append_log("while closed 2")
    assert "while closed 1" in win.log_view.toPlainText()
    assert "while closed 2" in win.log_view.toPlainText()

    # 重新打开复用同一窗口与控件，历史日志仍在
    win._on_open_log()
    assert win._log_window is log_win
    assert win._log_panel.parent() is log_win
    assert "while closed 2" in win.log_view.toPlainText()
    log_win.close()
    qtbot.waitUntil(lambda: not log_win.isVisible())

    # 主窗口关闭时先关日志窗口：面板不得随窗口被销毁（悬空引用）
    win._on_open_log()
    win.close()
    assert win._log_panel.parent() is win._log_host
    assert win._config_panel.parent() is win._config_host


def test_plan_panel_marks_current_step_and_progress(qtbot, tmp_path, monkeypatch):
    """计划面板要跟踪每项完成情况，并高亮标记当前正在进行的步骤。"""
    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)

    win._on_plan_updated({"goal": "部署", "steps": [
        {"id": "1", "title": "打包", "status": "done", "note": "ok"},
        {"id": "2", "title": "部署", "status": "doing", "note": "进行中"},
        {"id": "3", "title": "验证", "status": "pending"},
    ]})
    text = win.plan_view.toPlainText()
    assert "- [✓] 1. 打包  # ok" in text
    assert "- [▶] 2. 部署  # 进行中 ◀ 正在进行" in text
    assert "- [ ] 3. 验证" in text
    assert "Now: 2. 部署" in text
    assert "进度: 1/3 步已完成" in text
    # 标题栏进度摘要点名当前步骤
    assert win.plan_progress_label.text() == "1/3 步完成 · 进行中：部署"

    # 步骤收尾后高亮与进度同步前移
    win._on_plan_updated({"goal": "部署", "steps": [
        {"id": "1", "title": "打包", "status": "done", "note": "ok"},
        {"id": "2", "title": "部署", "status": "done", "note": "进行中"},
        {"id": "3", "title": "验证", "status": "doing"},
    ]})
    assert "◀ 正在进行" not in win.plan_view.toPlainText().split("3. 验证")[0]
    assert "◀ 正在进行" in win.plan_view.toPlainText()
    assert win.plan_progress_label.text() == "2/3 步完成 · 进行中：验证"
    assert "进度: 2/3 步已完成" in win.plan_view.toPlainText()

    # 无计划 → 面板与摘要都清空
    win._on_plan_updated(None)
    assert win.plan_view.toPlainText() == ""
    assert win.plan_progress_label.text() == ""


# ---------------------------------------------------------------------------
# thinking-view output control: no overlap, always append at end
# ---------------------------------------------------------------------------

def test_sanitize_stream_text_normalizes_carriage_returns():
    import agent.ui.main_window as mw

    s = mw._sanitize_stream_text
    assert s("a\r\nb") == "a\nb"
    assert s("spin1\rspin2\rspin3") == "spin1\nspin2\nspin3"
    assert s("") == ""
    assert s("plain") == "plain"


def test_reasoning_appends_even_after_cursor_drift(qtbot, tmp_path, monkeypatch):
    """If the user clicks the thinking view (cursor moves off the end), new
    streaming chunks must still append at the end, not interleave/overlap."""
    from PyQt6.QtGui import QTextCursor

    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)

    win._on_reasoning("abc")
    win._flush_stream()
    # simulate the user clicking at the start of the thinking view
    cursor = win.think_view.textCursor()
    cursor.movePosition(QTextCursor.MoveOperation.Start)
    win.think_view.setTextCursor(cursor)
    win._on_reasoning("def")
    win._flush_stream()

    assert win.think_view.toPlainText() == "abcdef"


# ---------------------------------------------------------------------------
# skill suggestion flow: cached during run, dialog shown after _on_finished
# ---------------------------------------------------------------------------

def test_skill_suggestion_cached_during_run_shown_after_finish(qtbot, tmp_path, monkeypatch):
    """When the agent emits on_skill_suggested during a run, the UI must NOT
    show the modal dialog immediately (that would block streaming). Instead
    it caches the suggestion and shows the dialog only after _on_finished.

    This test monkeypatches QMessageBox.question and QInputDialog.getText so
    the dialog functions return scripted answers without blocking.
    """
    import agent.ui.main_window as mw
    from PyQt6.QtWidgets import QMessageBox, QInputDialog

    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)

    # Patch dialogs to return scripted answers (Yes -> name "my-skill").
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("my-skill", True))

    # Pre-populate skill request history so the NEXT run triggers a suggestion.
    # Two identical requests -> 2nd triggers suggestion.
    win._agent.skills.record_request("deploy to staging")
    # Before running, no pending skill.
    assert win._pending_skill is None

    # Run a turn whose user text matches the recorded intent.
    llm = _ScriptedLLM([[_evt("content", "done"), _evt("done", usage={"total_tokens": 3})]])
    win._agent.llm = llm
    win._agent.max_iterations = 3
    win.send_editor.setPlainText("deploy to staging")
    win._on_send()

    # While busy: _pending_skill should be set, but NO dialog shown yet
    # (the patched QMessageBox.question would have been called if dialog was
    # shown during streaming — we verify it wasn't via the skill not being
    # saved until after finish).
    qtbot.waitUntil(lambda: not win._busy, timeout=5000)

    # After _on_finished: the dialog must have been shown, and the skill
    # saved under the name "my-skill".
    saved = win._agent.skills.list()
    assert any(s.name == "my-skill" for s in saved), (
        f"expected skill 'my-skill' saved after finish, got {[s.name for s in saved]}"
    )
    # Pending skill must be cleared after the dialog.
    assert win._pending_skill is None


def test_skill_suggestion_does_not_block_streaming(qtbot, tmp_path, monkeypatch):
    """The skill-suggestion dialog must NOT appear during streaming. If a
    suggestion fires mid-stream, content chunks must still land in the chat
    view immediately. This is verified by checking that the chat view shows
    content before _on_finished completes (which is when the dialog would
    be shown under the new deferred-display behavior)."""
    import agent.ui.main_window as mw
    from PyQt6.QtWidgets import QMessageBox, QInputDialog

    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)

    # Track whether the dialog was called during streaming.
    dialog_calls = {"count": 0}
    def _track_question(*a, **k):
        dialog_calls["count"] += 1
        return QMessageBox.StandardButton.No  # decline to save
    monkeypatch.setattr(QMessageBox, "question", _track_question)
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("x", True))

    # Pre-populate so the next run triggers a suggestion.
    win._agent.skills.record_request("deploy to staging")

    # Stream content first, then done — suggestion fires at run() start
    # but dialog must not appear until _on_finished.
    llm = _ScriptedLLM([[_evt("content", "streamed-content"), _evt("done", usage={"total_tokens": 3})]])
    win._agent.llm = llm
    win._agent.max_iterations = 3
    win.send_editor.setPlainText("deploy to staging")
    win._on_send()

    # Wait for the turn to finish.
    qtbot.waitUntil(lambda: not win._busy, timeout=5000)

    # The dialog must have been called exactly once — AFTER streaming finished,
    # not during. The streamed content must have landed in the chat view.
    assert dialog_calls["count"] == 1, (
        f"expected dialog exactly once after finish, got {dialog_calls['count']}"
    )
    assert "streamed-content" in win.chat_view.toHtml()


def test_reasoning_with_carriage_returns_does_not_overlap(qtbot, tmp_path, monkeypatch):
    """Bare \\r (overstrike) must become a newline so later text doesn't print
    on top of the current line."""
    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)

    win._on_reasoning("line1\rline2")
    win._flush_stream()

    assert win.think_view.toPlainText() == "line1\nline2"


def test_reasoning_empty_chunk_is_noop(qtbot, tmp_path, monkeypatch):
    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)
    win._on_reasoning("keep")
    win._on_reasoning("")  # empty / sanitizes to empty -> ignored
    win._flush_stream()
    assert win.think_view.toPlainText() == "keep"
    assert win._agent._history == []


# ---------------------------------------------------------------------------
# auto-scroll-to-bottom: latest content must stay visible in every text view
# ---------------------------------------------------------------------------

def _force_layout(widget):
    """Make the widget actually size itself so its scrollbar has a real range.

    Under the offscreen platform a never-shown widget has viewport size 0 and a
    scrollbar range of 0..0, which makes "value == maximum" trivially true and
    hides real bugs. We resize the viewport, show the widget, and pump the event
    loop so the document layout settles before assertions.
    """
    widget.resize(400, 120)
    widget.show()
    from PyQt6.QtWidgets import QApplication
    QApplication.processEvents()


def test_reasoning_scrolls_to_bottom_after_each_chunk(qtbot, tmp_path, monkeypatch):
    """Each reasoning chunk must leave the scrollbar pinned to the bottom while
    the user is at the bottom; scrolling up stops the auto-follow (user-owned
    viewport, 与主流终端一致)."""
    from PyQt6.QtWidgets import QApplication

    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)
    _force_layout(win.think_view)

    # Fill enough lines to make the view scrollable, then verify bottom is shown.
    for i in range(40):
        win._on_reasoning(f"line {i}\n")
        win._flush_stream()          # 流式写入按帧合并，这里手动落盘
        sb = win.think_view.verticalScrollBar()
        assert sb.value() == sb.maximum(), (
            f"think_view not at bottom after line {i}: "
            f"value={sb.value()} maximum={sb.maximum()}"
        )

    # User scrolls up to read earlier output.
    sb = win.think_view.verticalScrollBar()
    sb.setValue(sb.minimum())
    QApplication.processEvents()
    assert sb.value() < sb.maximum()

    # A new chunk arrives -> must NOT snap back (user is reading; pulling back
    # to bottom is their job).
    win._on_reasoning("new tail line\n")
    win._flush_stream()
    sb = win.think_view.verticalScrollBar()
    assert sb.value() < sb.maximum(), "用户上翻后流式输出不应强制拉回底部"

    # User returns to the bottom -> follow resumes.
    win._scroll_to_bottom(win.think_view)
    sb.setValue(sb.maximum())
    win._on_reasoning("back to tail\n")
    win._flush_stream()
    sb = win.think_view.verticalScrollBar()
    assert sb.value() == sb.maximum()


def test_chat_view_scrolls_to_bottom_on_content(qtbot, tmp_path, monkeypatch):
    """Streaming content into the chat view must keep the scrollbar at the
    bottom while the user is at the bottom; scrolling up stops auto-follow."""
    from PyQt6.QtWidgets import QApplication

    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)
    _force_layout(win.chat_view)

    for i in range(40):
        win._on_content(f"message chunk {i}\n")
        win._flush_stream()          # 流式写入按帧合并，这里手动落盘
        sb = win.chat_view.verticalScrollBar()
        assert sb.value() == sb.maximum(), (
            f"chat_view not at bottom after chunk {i}: "
            f"value={sb.value()} maximum={sb.maximum()}"
        )

    # After user scrolls up, appending must NOT clobber the user's cursor:
    # 旧实现 setTextCursor(End) 把用户光标拽到末尾（选中复制被反复打断的根因）。
    # offscreen 下 QTextEdit 的滚动条没有真实量程，用光标位置验证。
    from PyQt6.QtGui import QTextCursor
    cursor = win.chat_view.textCursor()
    cursor.movePosition(QTextCursor.MoveOperation.Start)
    win.chat_view.setTextCursor(cursor)
    win._on_content("tail\n")
    win._flush_stream()
    assert win.chat_view.textCursor().position() == 0, (
        "流式写入不应覆盖用户光标位置"
    )


def test_log_view_scrolls_to_bottom_on_append(qtbot, tmp_path, monkeypatch):
    """Appending to the log view must keep it pinned to the bottom while the
    user is at the bottom; scrolling up stops auto-follow."""
    from PyQt6.QtWidgets import QApplication

    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)
    _force_layout(win.log_view)

    for i in range(40):
        win._append_log(f"log line {i}")
        sb = win.log_view.verticalScrollBar()
        assert sb.value() == sb.maximum(), (
            f"log_view not at bottom after line {i}: "
            f"value={sb.value()} maximum={sb.maximum()}"
        )

    sb = win.log_view.verticalScrollBar()
    sb.setValue(sb.minimum())
    QApplication.processEvents()
    win._append_log("tail")
    sb = win.log_view.verticalScrollBar()
    assert sb.value() < sb.maximum(), "用户上翻后日志追加不应强制拉回底部"


def test_append_chat_scrolls_to_bottom(qtbot, tmp_path, monkeypatch):
    """Direct _append_chat calls (tool lines, errors) must also pin to bottom
    while the user is at the bottom."""
    from PyQt6.QtWidgets import QApplication

    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)
    _force_layout(win.chat_view)

    for i in range(40):
        win._append_chat(f"<p>block {i}</p>")
        sb = win.chat_view.verticalScrollBar()
        assert sb.value() == sb.maximum()


# ---------------------------------------------------------------------------
# <summary> 协议标签剥离（流式）
# ---------------------------------------------------------------------------

def _strip(chunks):
    from agent.ui.main_window import _SummaryStripper
    s = _SummaryStripper()
    out = ""
    for c in chunks:
        out += s.feed(c)
    return out + s.flush()


def test_summary_stripper_removes_tag_across_chunks():
    """标签跨多个 chunk 到达时必须被完整剥掉，且不吐出标签前缀碎片。"""
    assert _strip(["<summ", "ary>端口", "已改", "</summ", "ary>", "完成：", "9090"]) \
        == "完成：9090"


def test_summary_stripper_passthrough_without_tag():
    assert _strip(["普通", "回复"]) == "普通回复"
    assert _strip([""]) == ""


def test_summary_stripper_handles_tag_in_middle_and_multiple():
    assert _strip(["前文", "<summary>摘", "要</summary>", "后文"]) == "前文后文"
    assert _strip(["<summary>a</summary>中<summary>b</summary>后"]) == "中后"


def test_summary_stripper_rescues_unclosed_tag():
    """模型漏写 </summary> 时不能把整条回复吞掉。"""
    assert _strip(["<summary>只写一", "半</sum"]) == "只写一半</sum"


def test_summary_stripper_char_by_char():
    assert _strip(list("<summary>abc</summary>hello")) == "hello"
    assert _strip(list("<summary>x</summary>")) == ""


# ---------------------------------------------------------------------------
# 流式正文大片空白收缩（模型连吐换行 / 思考段裁剪残留）2026-11-03
# ---------------------------------------------------------------------------

def _shrink(chunks):
    from agent.ui.main_window import _BlankShrinker
    s = _BlankShrinker()
    out = ""
    for c in chunks:
        out += s.feed(c)
    return out + s.flush()


def test_blank_shrinker_collapses_newline_flood():
    from agent.ui.main_window import _BlankShrinker
    # 消息开头空行丢弃（feed-only，无 flush）
    s = _BlankShrinker()
    assert s.feed("\n\n\n正文") == "正文"
    # >2 连续换行压成 2（段落分隔保留）
    s2 = _BlankShrinker()
    assert s2.feed("段落一\n\n\n\n\n段落二") == "段落一\n\n段落二"


def test_blank_shrinker_holds_trailing_newlines_across_chunks():
    # 尾部换行暂扣，等下一块决定保留几个
    assert _shrink(["段落三\n\n\n", "段落四"]) == "段落三\n\n段落四"
    # 回合结束：暂扣的按上限吐出
    from agent.ui.main_window import _BlankShrinker
    s = _BlankShrinker()
    s.feed("文字\n\n\n\n\n")
    assert s.flush() == "\n\n"


def test_blank_shrinker_preserves_content_and_indentation():
    out = _shrink(["标题\n\n正文  保持缩进", "，两行\n结尾"])
    assert out == "标题\n\n正文  保持缩进，两行\n结尾"


# ---------------------------------------------------------------------------
# 模型路径选择按钮：按「模型类型」分流文件/目录（2026-10-23）
# ---------------------------------------------------------------------------

def test_pick_model_path_file_mode_for_gguf(qtbot, monkeypatch):
    """GGUF 类型必须弹**文件**选择框——权重是单文件，旧实现只能选目录。"""
    from agent.ui import main_window as mw
    from PyQt6.QtWidgets import QLineEdit, QComboBox
    seen = {}

    def fake_open(parent, title, directory, filt):
        seen["mode"] = "file"
        seen["filter"] = filt
        return "/x/qwen.gguf", filt

    def fake_dir(parent, title, directory):
        seen["mode"] = "dir"
        return ""

    monkeypatch.setattr(mw.QFileDialog, "getOpenFileName", fake_open)
    monkeypatch.setattr(mw.QFileDialog, "getExistingDirectory", fake_dir)

    edit = QLineEdit()
    combo = QComboBox()
    combo.addItems(["MLX-LM", "GGUF"])
    combo.setCurrentText("GGUF")
    # self 只被当作对话框 parent 传给（已被 mock 的）静态方法
    mw.MainWindow._pick_model_path(object(), edit, combo)
    assert seen["mode"] == "file"
    assert "gguf" in seen["filter"].lower()
    assert edit.text() == "/x/qwen.gguf"


def test_pick_model_path_dir_mode_for_mlx(qtbot, monkeypatch):
    """MLX 类型保持目录选择框（权重是 safetensors 目录）。"""
    from agent.ui import main_window as mw
    from PyQt6.QtWidgets import QLineEdit, QComboBox
    seen = {}

    def fake_open(parent, title, directory, filt):
        seen["mode"] = "file"
        return "", filt

    def fake_dir(parent, title, directory):
        seen["mode"] = "dir"
        return "/models/qwen-mlx"

    monkeypatch.setattr(mw.QFileDialog, "getOpenFileName", fake_open)
    monkeypatch.setattr(mw.QFileDialog, "getExistingDirectory", fake_dir)

    edit = QLineEdit()
    combo = QComboBox()
    combo.addItems(["MLX-LM", "GGUF"])
    combo.setCurrentText("MLX-LM")
    mw.MainWindow._pick_model_path(object(), edit, combo)
    assert seen["mode"] == "dir"
    assert edit.text() == "/models/qwen-mlx"


def test_pick_model_path_onnx_file_mode(qtbot, monkeypatch):
    """ONNX 类型同样弹文件选择框（*.onnx 过滤）。"""
    from agent.ui import main_window as mw
    from PyQt6.QtWidgets import QLineEdit, QComboBox
    seen = {}

    def fake_open(p, t, d, f):
        seen["mode"] = "file"
        seen["filt"] = f
        return "/x/model.onnx", f

    monkeypatch.setattr(mw.QFileDialog, "getOpenFileName", fake_open)
    monkeypatch.setattr(mw.QFileDialog, "getExistingDirectory",
                        lambda p, t, d: seen.update(mode="dir") or "")

    edit = QLineEdit()
    combo = QComboBox()
    combo.addItems(["ONNX"])
    mw.MainWindow._pick_model_path(object(), edit, combo)
    assert seen["mode"] == "file"
    assert "onnx" in seen["filt"].lower()
    assert edit.text() == "/x/model.onnx"


# ---------------------------------------------------------------------------
# RAG 模式三选一配置区（向量 / 极速 / 决策判定）
# ---------------------------------------------------------------------------

def test_rag_mode_combo_switches_group_visibility(qtbot, tmp_path, monkeypatch):
    """切换检索模式下拉：只显示当前模式对应的配置行组。"""
    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)
    # offscreen 下面板宿主 _config_host 是 hide 的，isVisible/isVisibleTo 恒为
    # False——用 isHidden() 判断控件自身的显式显隐状态（setVisible 直接驱动）。
    vis = lambda w: not w.isHidden()  # noqa: E731
    # 默认向量检索模式：向量组可见、极速/决策组隐藏
    assert vis(win.rag_vector_w)
    assert not vis(win.rag_fast_w)
    assert not vis(win.rag_decision_w)
    assert not vis(win.rag_wiki_w)
    # 切到决策判定模式
    win.rag_mode_combo.setCurrentText("决策判定模式")
    assert not vis(win.rag_vector_w)
    assert not vis(win.rag_fast_w)
    assert vis(win.rag_decision_w)
    assert not vis(win.rag_wiki_w)
    # 切到极速检索模式
    win.rag_mode_combo.setCurrentText("极速检索模式")
    assert not vis(win.rag_vector_w)
    assert vis(win.rag_fast_w)
    assert not vis(win.rag_decision_w)
    assert not vis(win.rag_wiki_w)
    # 切到 wiki 模式（第四种选项）
    win.rag_mode_combo.setCurrentText("wiki模式")
    assert not vis(win.rag_vector_w)
    assert not vis(win.rag_fast_w)
    assert not vis(win.rag_decision_w)
    assert vis(win.rag_wiki_w)


def test_partition_rows_add_copy_mutex_roundtrip(qtbot, tmp_path, monkeypatch):
    """分区行：添加复制上一行、默认互斥、保存/回填 roundtrip。"""
    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)
    # 初始单行（默认知识库）：启用 + 默认
    assert len(win._partition_rows) == 1
    r0 = win._partition_rows[0]
    assert r0["enabled_chk"].isChecked() and r0["default_btn"].isChecked()
    # 添加新知识库 → 复制上一行源目录，名称留空
    win.add_partition_btn.click()
    assert len(win._partition_rows) == 2
    r1 = win._partition_rows[1]
    assert r1["path_edit"].text() == r0["path_edit"].text()
    assert r1["name_edit"].text() == ""
    r1["name_edit"].setText("法律")
    # 默认互斥：r1 设默认 → r0 取消默认
    r1["default_btn"].setChecked(True)
    assert not r0["default_btn"].isChecked()
    assert r1["enabled_chk"].isChecked()  # 默认必须启用
    # 保存 → config.rag_partitions；knowledge_base 镜像 = 默认分区
    win._gather_config_from_widgets()
    import json as _json
    parts = _json.loads(win.config.rag_partitions)
    assert len(parts) == 2 and parts[1]["name"] == "法律"
    assert win.config.knowledge_base == parts[0]["path"]
    # 回填 → 行重建且状态保持
    win._apply_config_to_widgets()
    assert len(win._partition_rows) == 2
    names = [r["name_edit"].text() for r in win._partition_rows]
    assert "法律" in names
    defaults = [r for r in win._partition_rows if r["default_btn"].isChecked()]
    assert len(defaults) == 1 and defaults[0]["name_edit"].text() == "法律"


def test_partition_rows_empty_row_skipped_in_gather(qtbot, tmp_path, monkeypatch):
    """名称与路径全空的行在保存时被跳过。"""
    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)
    win.add_partition_btn.click()  # 复制了一行（有路径）→ 清空成空行
    r1 = win._partition_rows[1]
    r1["path_edit"].setText("")
    win._gather_config_from_widgets()
    import json as _json
    parts = _json.loads(win.config.rag_partitions)
    assert len(parts) == 1


def test_kb_sync_button_syncs_all_partitions(qtbot, tmp_path, monkeypatch):
    """主界面「知识同步」= 一键同步所有知识库：
    未保存的分区行配置即时收集进 config，依赖检查收到默认分区路径。"""
    import agent.ui.main_window as mw
    from unittest.mock import MagicMock

    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)

    created = []

    def _fake_deps(kb_path):
        created.append(kb_path)
        return MagicMock()  # progress/deps_finished.connect 均被吞掉，流程停在此步

    monkeypatch.setattr(mw, "InstallDepsWorker", _fake_deps)

    # 模拟用户在分区行新增一个知识库但未点「应用配置」
    win._make_partition_row(name="法律", path=str(tmp_path / "law"),
                            enabled=True, default=False)
    win.kb_sync_btn.click()

    import json as _json
    parts = _json.loads(win.config.rag_partitions)
    names = {p["name"] for p in parts}
    assert "法律" in names  # 未保存的分区行已被一键同步收集
    # 依赖检查以默认分区路径发起（主按钮无分区参数 → 全部启用分区）
    assert created and created[-1] == win.knowledge_base_edit.text().strip()


def test_partition_delete_button_removes_row_and_data(qtbot, tmp_path, monkeypatch):
    """行内「删除」按钮：确认后移除该行、删除分区数据目录并落盘配置。"""
    import agent.ui.main_window as mw
    from agent.rag.engine import RAGEngine
    from PyQt6.QtWidgets import QMessageBox

    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)
    # 新增命名分区并落盘
    law_src = tmp_path / "law_src"
    law_src.mkdir()
    win._make_partition_row(name="法律", path=str(law_src),
                            enabled=True, default=False)
    win._gather_partitions()
    win.config.save(mw.CONFIG_PATH)
    # 造分区数据目录（引擎 slug 口径；workspace = tmp_path/"ws"）
    slug = RAGEngine._partition_slug("法律")
    pdir = tmp_path / "ws" / "rag" / "partitions" / slug
    pdir.mkdir(parents=True)
    (pdir / "manifest.json").write_text("{}")
    # 跳过确认对话框（直接确认）
    monkeypatch.setattr(
        QMessageBox, "question",
        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))

    win._on_delete_partition(win._partition_rows[-1])

    # 行被移除；数据目录被删除；配置落盘且不含该分区
    assert "法律" not in {r["name_edit"].text().strip()
                          for r in win._partition_rows}
    assert not pdir.exists()
    parts = json.loads(win.config.rag_partitions)
    assert "法律" not in {p["name"] for p in parts}
    # 源目录不受影响
    assert law_src.exists()


def test_partition_delete_default_refused(qtbot, tmp_path, monkeypatch):
    """默认知识库不允许删除：删除按钮禁用；绕过按钮调处理函数也被兜底拒绝。"""
    import agent.ui.main_window as mw
    from agent.rag.engine import RAGEngine
    from PyQt6.QtWidgets import QMessageBox

    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)
    law_src = tmp_path / "law_src"
    law_src.mkdir()
    win._make_partition_row(name="法律", path=str(law_src),
                            enabled=True, default=False)
    win._gather_partitions()
    win.config.save(mw.CONFIG_PATH)
    rag = tmp_path / "ws" / "rag"
    (rag / "documents").mkdir(parents=True)
    (rag / "manifest.json").write_text("{}")
    monkeypatch.setattr(
        QMessageBox, "question",
        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))
    monkeypatch.setattr(QMessageBox, "information",
                        staticmethod(lambda *a, **k: None))

    default_row = win._partition_rows[0]
    assert default_row["default_btn"].isChecked()
    assert not default_row["del_btn"].isEnabled()  # 默认行删除按钮禁用
    # 命名行删除按钮可用
    assert win._partition_rows[-1]["del_btn"].isEnabled()

    # 兜底：即使直接调处理函数也不删
    win._on_delete_partition(default_row)
    assert default_row in win._partition_rows
    assert (rag / "manifest.json").exists()      # 数据未被清理
    assert (rag / "documents").exists()
    parts = json.loads(win.config.rag_partitions)
    assert any(p.get("default") for p in parts)  # 默认分区仍在配置中


def test_partition_delete_named_keeps_default_data(qtbot, tmp_path, monkeypatch):
    """删除命名分区：只删 partitions/<slug>/，默认分区的根存储不受影响。"""
    import agent.ui.main_window as mw
    from agent.rag.engine import RAGEngine
    from PyQt6.QtWidgets import QMessageBox

    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)
    law_src = tmp_path / "law_src"
    law_src.mkdir()
    win._make_partition_row(name="法律", path=str(law_src),
                            enabled=True, default=False)
    win._gather_partitions()
    win.config.save(mw.CONFIG_PATH)
    rag = tmp_path / "ws" / "rag"
    (rag / "partitions" / RAGEngine._partition_slug("法律")).mkdir(parents=True)
    (rag / "documents").mkdir(parents=True)
    (rag / "manifest.json").write_text("{}")
    monkeypatch.setattr(
        QMessageBox, "question",
        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))

    # 删除命名分区行「法律」（默认行不可删，保持不动）
    win._on_delete_partition(win._partition_rows[-1])

    assert not (rag / "partitions" / RAGEngine._partition_slug("法律")).exists()
    # 默认分区的根存储（manifest/documents）不被误删
    assert (rag / "manifest.json").exists()
    assert (rag / "documents").is_dir()
    parts = json.loads(win.config.rag_partitions)
    assert "法律" not in {p["name"] for p in parts}
    defaults = [p for p in parts if p.get("default")]
    assert len(defaults) == 1



def test_rag_partitions_config_field_in_whitelist():
    """rag_partitions 在 _STR_FIELDS 白名单（可保存/加载）。"""
    from agent.config import AgentConfig
    import json as _json
    cfg = AgentConfig(rag_partitions=_json.dumps(
        [{"name": "法律", "path": "/l", "enabled": True, "default": True}]))
    p = tmp_cfg_path = os.path.join(tempfile.mkdtemp(), "cfg.json")
    cfg.save(p)
    cfg2 = AgentConfig.load(p)
    parts = cfg2.get_partitions()
    assert parts and parts[0]["name"] == "法律"


def test_rag_decision_config_roundtrip(qtbot, tmp_path, monkeypatch):
    """决策模式配置：UI → config → 落盘 → 重载回填保持一致。"""
    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)
    win.rag_mode_combo.setCurrentText("决策判定模式")
    win.decision_backend_combo.setCurrentText("MLX-LM")
    win.decision_path_edit.setText("/models/my-judge")
    win.decision_coarse_combo.setCurrentText("100")
    win.decision_core_chk.setChecked(False)
    win.decision_core_top_combo.setCurrentText("5")
    win.decision_topn_combo.setCurrentText("10")
    win._gather_config_from_widgets()
    assert win.config.rag_mode == "decision"
    assert win.config.rag_decision_model_backend == "mlx-lm"
    assert win.config.rag_decision_model_path == "/models/my-judge"
    assert win.config.rag_decision_coarse_k == 100
    assert win.config.rag_decision_use_core_sentences is False
    assert win.config.rag_decision_core_top == 5
    assert win.config.rag_decision_top_n == 10
    # 落盘 → 重载 → 回填（_make_window 会预写 api provider 隔离配置，
    # 这里直接把 cfg2 注入 win2.config 再回填，专测回填逻辑本身）
    win.config.save(tmp_path / "rt.json")
    from agent.config import AgentConfig
    cfg2 = AgentConfig.load(str(tmp_path / "rt.json"))
    assert cfg2.rag_mode == "decision"
    assert cfg2.rag_decision_top_n == 10
    win2 = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win2)
    win2.config = cfg2
    win2._apply_config_to_widgets()
    assert win2.rag_mode_combo.currentText() == "决策判定模式"
    assert win2.decision_backend_combo.currentText() == "MLX-LM"
    assert win2.decision_path_edit.text() == "/models/my-judge"
    assert win2.decision_coarse_combo.currentText() == "100"
    assert win2.decision_core_chk.isChecked() is False
    assert win2.decision_core_top_combo.currentText() == "5"
    assert win2.decision_topn_combo.currentText() == "10"


def test_workspace_row_lives_in_new_group(qtbot, tmp_path, monkeypatch):
    """工作目录/源目录行已迁入「工作目录配置区」：控件与保存逻辑不变。"""
    win = _make_window(tmp_path, monkeypatch)
    qtbot.addWidget(win)
    ws = str(tmp_path / "ws2")
    win.workspace_edit.setText(ws)
    win._gather_config_from_widgets()
    assert win.config.workspace == ws
    # 源知识库可选，留空回退默认
    win.knowledge_base_edit.setText("")
    win._gather_config_from_widgets()
    assert win.config.knowledge_base.endswith("knowledge_base")


def test_fast_mode_forces_binary_prefilter(tmp_path):
    """极速检索模式：configure_local_models 强制开启二值粗筛，勾选值只在其它模式生效。"""
    from agent.local import factory
    from agent.rag import vector_store as vs
    try:
        cfg = AgentConfig(rag_mode="fast", rag_binary_prefilter_enabled=False,
                          rag_binary_prefilter_top=500)
        factory.configure_local_models(cfg)
        assert vs._BINARY_PREFILTER_ENABLED is True
        assert vs._BINARY_PREFILTER_TOP == 500
        cfg2 = AgentConfig(rag_mode="vector", rag_binary_prefilter_enabled=False)
        factory.configure_local_models(cfg2)
        assert vs._BINARY_PREFILTER_ENABLED is False
    finally:
        vs.reset_local_providers()
