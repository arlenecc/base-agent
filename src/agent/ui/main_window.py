"""PyQt6 main window: top bar with config/log entries, chat column, and
plan/thinking column.

The agent runs in a background QThread; a signal Bridge carries streaming
events to the UI thread. Blocking confirm/ask_user dialogs are synchronised
with threading.Event so the worker blocks until the user answers.

布局（本次调整）：
    对话标题行      「对话」+ 清空对话 / 终止对话 + ⚙ 配置 / 日志（全部并入一行）
    左栏            对话区（占满）→ token 速度（居中）→ 发送框 + 发送按钮（贴底）
    右栏            执行计划面板（上）→ 思考过程（下）

原顶部配置区已整体移入 ``ConfigDialog``；原右栏日志面板移入 ``LogWindow``；
思考过程调到右栏原日志的位置，左栏整块都给对话区；token 速度/总量居中放在
发送框与发送按钮上方。配置 / 日志入口并入对话标题行，不再单独占一条顶部工具条。
"""
from __future__ import annotations

import io
import copy
import logging
import os
import queue
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from PyQt6.QtCore import Qt, QThread, pyqtSignal, QObject, QTimer
from PyQt6.QtGui import QFont, QTextCursor, QKeyEvent
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSplitter, QLabel, QLineEdit, QPushButton, QComboBox, QTextEdit,
    QMessageBox, QInputDialog, QPlainTextEdit, QProgressBar,
    QStatusBar, QFileDialog, QDialog, QGroupBox, QCheckBox, QScrollArea,
    QSpinBox,
)

from ..agent import Agent, AgentCallbacks
from ..config import AgentConfig, DEFAULT_CONFIG_PATH
from ..llm_client import LLMClient, LLMError
from ..skills import Skill
from ..tools import ToolRegistry
from ..tools.rag_mcp_service import RagMcpService
from ..rag.engine import RAGEngine, effective_embedding_model
from ..rag.vector_store import DEFAULT_EMBEDDING_MODEL, DEFAULT_RERANK_MODEL
from .ocr_test_dialog import OcrTestDialog
from .convert_tool_dialog import ConvertToolDialog
from .chunk_viewer import ChunkViewerDialog


CONFIG_PATH = DEFAULT_CONFIG_PATH

logger = logging.getLogger(__name__)

# 配置窗口「模型类型」下拉标签 ↔ 本地后端标识的映射。
# 用户可见标签用 MLX-LM / MLX-VLM / ONNX / GGUF（旧的 llama_cpp 已改名 GGUF）。
_LLM_TYPE_TO_BACKEND = {"MLX-LM": "mlx", "MLX-VLM": "mlx", "ONNX": "onnx", "GGUF": "gguf"}
_BACKEND_TO_LLM_TYPE = {"mlx": "MLX-LM", "onnx": "ONNX", "gguf": "GGUF"}

# PDF 解析引擎下拉标签 ↔ 内部标识（#133：rag_pdf_engine 取值 docling/marker/ovis）。
_PDF_DISPLAY_TO_VALUE = {"docling": "docling", "marker": "marker", "OvisOCR": "ovis"}
_PDF_VALUE_TO_DISPLAY = {"docling": "docling", "marker": "marker", "ovis": "OvisOCR"}
# Apple Vision 识别级别：显示中文 + 内部值，config 里仍存 accurate/fast。
_OCR_VISION_DISPLAY_TO_VALUE = {
    "精确 (accurate)": "accurate",
    "快速 (fast)": "fast",
}
_OCR_VISION_VALUE_TO_DISPLAY = {
    "accurate": "精确 (accurate)",
    "fast": "快速 (fast)",
}

# RAG 检索模式（四选一）与决策模型后端：显示标签 ↔ 内部值。
_RAG_MODE_DISPLAY_TO_VALUE = {
    "向量检索模式": "vector",
    "极速检索模式": "fast",
    "决策判定模式": "decision",
    "wiki模式": "wiki",
}
_RAG_MODE_VALUE_TO_DISPLAY = {
    "vector": "向量检索模式",
    "fast": "极速检索模式",
    "decision": "决策判定模式",
    "wiki": "wiki模式",
}
_DECISION_BACKEND_DISPLAY_TO_VALUE = {
    "MLX-VLM": "mlx-vlm", "VALEN": "valen",
    "MLX-LM": "mlx-lm", "GGUF": "gguf"}
_DECISION_BACKEND_TO_DISPLAY = {
    "mlx-vlm": "MLX-VLM", "valen": "VALEN",
    "mlx-lm": "MLX-LM", "gguf": "GGUF"}

# KG 三元组抽取方案下拉标签 ↔ 内部标识（rag_kg_extractor：llm_raw/llm_pydantic/gliner）。
_KG_EXTRACTOR_DISPLAY = {
    "llm_raw": "LLM 行解析（自实现）",
    "llm_pydantic": "LLM 结构化（pydantic）",
    "gliner": "GLiNER（本地 NER）",
}

# 本地模型加载成功后的按钮样式：文字改为「重新加载」+ 绿色背景，代表模型可用。
_MODEL_READY_STYLE = "font-weight:600; background-color:#16a34a; color:#ffffff;"
_MODEL_IDLE_STYLE = "font-weight:600;"


def _impl_to_provider_backend(impl: str):
    """Embedding/Reranker 实现下拉标签 → (provider, backend)。

    fastembed → 走网络基线（provider=api）；mlx/onnx/gguf → 本地加载。
    """
    if impl == "fastembed":
        return "api", "mlx"
    return "local", impl


def _provider_backend_to_impl(provider: str, backend: str) -> str:
    """(provider, backend) → Embedding/Reranker 实现下拉标签。"""
    return backend if provider == "local" else "fastembed"


# RAG / sync 相关模块的 logger 名称前缀，用于 UI 日志面板过滤
# 覆盖 RAG 全链路：同步引擎、向量库、解析器、清洗器、切片器、依赖检查、工具调用
#
# logger 名取自各模块的 __name__，而包名随运行方式变化：
#   - python main.py / pip 安装 / PyInstaller 冻结 → "agent.rag.engine"
#   - 从仓库根目录以 src.agent 导入（如部分测试）   → "src.agent.rag.engine"
# 这里从本模块的 __name__ 动态推导包根，写死 "src.agent.*" 会导致
# 生产环境（包名为 agent.*）下过滤器和临时 handler 永远匹配不到任何
# 日志记录，UI 日志面板静默丢失全部 RAG 日志。
_PKG_ROOT = __name__.rsplit(".ui", 1)[0]
_RAG_LOG_PREFIXES = (
    f"{_PKG_ROOT}.rag",
    f"{_PKG_ROOT}.tools.rag_tool",
    f"{_PKG_ROOT}.tools.base",
    f"{_PKG_ROOT}.ui.main_window",
    # 本地模型推理/加载日志：KV 命中、GGUF/MLX prefill 进度、降级原因。
    # 这些是用户判断「为什么这一句慢」的直接证据，必须能进 UI 日志面板。
    f"{_PKG_ROOT}.local",
)
# RAG 子模块 logger 全名（同步 worker 临时 handler / 日志桥接 level 设置共用）
_RAG_SUB_LOGGERS = tuple(
    f"{_PKG_ROOT}.rag.{m}"
    for m in ("engine", "vector_store", "chunker", "cleaner", "parsers", "deps")
)

# QSignalLogHandler 实例引用，保存在模块级别以便 closeEvent 清理。
# _setup_log_bridge() 创建并赋值，closeEvent() 从 root logger 移除。
_LOG_HANDLER: Optional[Any] = None

# 「终止对话」看门狗：协作式取消在这个时长内没生效就强制结束线程。
# 太长会让用户以为卡死，太短会在正常的长工具调用（如 30s 的 code_run）里误杀。
_STOP_FORCE_AFTER_MS = 30_000

# 流式文本的合并刷新间隔（ms）。~25fps —— 再低肉眼可见卡顿，再高则失去
# 流式观感。目的是把每秒数百次 QTextDocument 操作压到每秒 25 次。
_STREAM_FLUSH_MS = 40


class QSignalLogHandler(logging.Handler, QObject):
    """将 Python logging 日志桥接到 Qt UI 的 log_view。

    通过 pyqtSignal 将日志消息安全地传递到 UI 线程，避免跨线程
    直接操作 QPlainTextEdit 导致的崩溃。

    必须同时继承 QObject 和 logging.Handler，因为 pyqtSignal
    需要 QObject 作为基类才能正常工作。
    """

    message_received = pyqtSignal(str)

    def __init__(self) -> None:
        # 同时继承 QObject 和 logging.Handler 时，super().__init__() 只调用
        # MRO 中第一个父类的 __init__。logging.Handler.__init__() 不会调用
        # super().__init__()，因此 QObject.__init__() 被跳过，导致 pyqtSignal
        # 初始化失败。必须显式调用两个父类的 __init__。
        QObject.__init__(self)
        logging.Handler.__init__(self)
        self.setFormatter(logging.Formatter("[%(name)s] %(levelname)s: %(message)s"))
        self._emit_count = 0
        self._emit_errors = 0
        self._sync_active = False  # 同步期间为 True，跳过 RAG 日志避免并发崩溃

    def close(self) -> None:
        """Override close() to also remove this handler from
        logging._handlerList IN-PLACE.

        The base Handler.close() only removes the handler from the _handlers
        dict (by name) and sets _closed = True.  But logging.shutdown() —
        registered via atexit — iterates _handlerList, a global list of weak
        references.  If the underlying Qt C++ object has already been
        deleted by the time atexit fires, getattr(h, 'flushOnClose') raises
        RuntimeError: wrapped C/C++ object has been deleted.

        Note: we must use slice assignment (_handlerList[:] = [...]) to
        mutate the list in-place, because shutdown()'s default argument
        binds to the list object at function definition time.  Replacing
        _handlerList with a new list would leave the default argument
        pointing at the stale list.
        """
        try:
            import logging as _logging
            _logging._handlerList[:] = [
                wr for wr in _logging._handlerList
                if wr() is not self
            ]
        except Exception:
            pass
        try:
            super().close()
        except RuntimeError:
            pass

    def emit(self, record: logging.LogRecord) -> None:
        try:
            # 同步期间跳过 RAG 日志——这些日志由 _log_buffer + QTimer 处理，
            # 避免 QSignalLogHandler 的 queued signal 和 _poll_sync_logs 的
            # appendPlainText 同时操作 log_view 导致的并发崩溃。
            if self._sync_active and any(
                record.name.startswith(p) for p in _RAG_LOG_PREFIXES
            ):
                return
            msg = self.format(record)
            self._emit_count += 1
            self.message_received.emit(msg)
        except RuntimeError:
            # Qt 对象在 atexit/logging.shutdown 时可能已被销毁，
            # 忽略以避免 "wrapped C/C++ object has been deleted" 异常。
            pass
        except Exception:
            self._emit_errors += 1
            self.handleError(record)

    def flush(self) -> None:
        """Override flush to prevent RuntimeError during logging.shutdown."""
        try:
            super().flush()
        except RuntimeError:
            pass


def _sanitize_stream_text(text: str) -> str:
    """Normalize line endings and drop overstrike carriage returns.

    Some reasoning models emit bare ``\\r`` characters (spinner / line-overwrite
    animation). Inserting those into a text widget returns the cursor to the
    start of the current line, so subsequent text overprints what is already
    there -> visual overlap. We turn CRLF into ``\\n`` and any lone ``\\r`` into
    ``\\n`` so each chunk lands on its own line and nothing overprints.
    """
    if not text:
        return ""
    return text.replace("\r\n", "\n").replace("\r", "\n")


# ---------------------------------------------------------------------------
# 执行计划面板：plan 快照 → 带状态标记的 HTML / 进度摘要
#
# 数据来自 Bridge.plan 信号携带的**快照**（不能去读 agent.session：工作线程
# 的 update_plan 工具会原地改 step dict，跨线程读共享可变状态会渲染出半新半旧
# 的中间态）。渲染与 kernel.session.render_plan_dict 的纯文本格式逐行对应，
# 额外按状态着色并把「正在进行」的步骤高亮。
# ---------------------------------------------------------------------------

# 终态（计入完成数）与非终态
_PLAN_DONE_STATES = ("done", "blocked", "skipped")
_PLAN_OPEN_STATES = ("pending", "doing")

# 状态 → (标记, 颜色)
_PLAN_STATUS_STYLE = {
    "done": ("✓", "#059669"),      # 绿：已完成
    "doing": ("▶", "#b45309"),     # 琥珀：正在进行（高亮）
    "pending": (" ", "#6b7280"),
    "blocked": ("✗", "#dc2626"),
    "skipped": ("⊘", "#6b7280"),
}


def _plan_steps(plan: Any) -> List[Dict[str, Any]]:
    if not isinstance(plan, dict):
        return []
    return [s for s in (plan.get("steps") or []) if isinstance(s, dict)]


def _plan_status(step: Dict[str, Any]) -> str:
    return str(step.get("status", "pending") or "pending").strip().lower()


def _plan_html(plan: Any) -> str:
    """把 plan 快照渲染成带状态标记的 HTML（右栏「执行计划」面板）。"""
    steps = _plan_steps(plan)
    goal = str(plan.get("goal") or "").strip() if isinstance(plan, dict) else ""
    if not goal and not steps:
        return ""
    import html as _html

    def esc(value: Any) -> str:
        return _html.escape(str(value))

    lines: List[str] = []
    if goal:
        lines.append(f'<p style="margin:2px 0;"><b>Goal:</b> {esc(goal)}</p>')
    doing_step: Optional[Dict[str, Any]] = None
    for s in steps:
        status = _plan_status(s)
        mark, color = _PLAN_STATUS_STYLE.get(status, _PLAN_STATUS_STYLE["pending"])
        title = str(s.get("title", "") or "")
        note = str(s.get("note", "") or "")
        line = f"- [{mark}] {esc(s.get('id', '?'))}. {esc(title)}"
        if note:
            # 两个前导空格必须原样保留（与纯文本版 render_plan_dict 一致），
            # HTML 默认折叠连续空白 → 用 white-space:pre-wrap 保住。
            line += (
                '<span style="white-space:pre-wrap;color:#6b7280;">'
                f'  # {esc(note)}</span>'
            )
        if status == "doing" and doing_step is None:
            doing_step = s
            # 当前正在进行的步骤：琥珀底纹 + 明确标记
            lines.append(
                '<p style="margin:2px 0; padding:1px 4px; background:#fef3c7; '
                f'color:#b45309; font-weight:600;">{line}  ◀ 正在进行</p>'
            )
        else:
            lines.append(f'<p style="margin:2px 0; color:{color};">{line}</p>')
    if doing_step is not None:
        now = f"{doing_step.get('id', '?')}. {doing_step.get('title', '')}"
        lines.append(f'<p style="margin:2px 0; color:#b45309;"><b>Now:</b> {esc(now)}</p>')
    open_steps = [s for s in steps if _plan_status(s) in _PLAN_OPEN_STATES]
    if open_steps:
        lines.append(
            '<p style="margin:2px 0; color:#6b7280;">'
            f"Remaining: {len(open_steps)} step(s) not finished</p>"
        )
    if steps:
        done = sum(1 for s in steps if _plan_status(s) in _PLAN_DONE_STATES)
        lines.append(
            '<p style="margin:2px 0; color:#374151;"><b>进度:</b> '
            f"{done}/{len(steps)} 步已完成</p>"
        )
    return "\n".join(lines)


def _plan_progress_text(plan: Any) -> str:
    """计划面板标题栏的进度摘要：``2/5 步完成 · 进行中：部署``。"""
    steps = _plan_steps(plan)
    if not steps:
        return ""
    done = sum(1 for s in steps if _plan_status(s) in _PLAN_DONE_STATES)
    text = f"{done}/{len(steps)} 步完成"
    doing = next((s for s in steps if _plan_status(s) == "doing"), None)
    if doing is not None:
        title = str(doing.get("title", "") or "")
        if len(title) > 16:
            title = title[:16] + "…"
        text += f" · 进行中：{title}"
    return text


# ===========================================================================
# Bridge: thread-safe signal channel between worker and UI
# ===========================================================================


class _BlankShrinker:
    """收缩流式正文里的大片空白：>2 的连续换行压成 2，消息开头空行丢弃。

    本地小模型常退化成连吐换行（或思考段裁剪后残留成片空行），原样
    ``insertText`` 会在对话框里留下几百行空白。跨 chunk 状态化：尾部连续
    换行先暂扣（最多展示 max 个），等下一块非换行内容到达再决定保留几个；
    回合结束 ``flush`` 时把暂扣的按上限吐出。只动 ``\\n`` 的连续数量，
    行首缩进空格等正文内容不碰。
    """

    def __init__(self, max_blank: int = 2) -> None:
        self._max = max_blank
        self._held = 0         # 尾部暂扣的连续换行数
        self._started = False  # 是否已输出过非换行内容

    def feed(self, text: str) -> str:
        if not text:
            return ""
        out: List[str] = []
        for ch in text:
            if ch == "\n":
                self._held += 1
                continue
            if not self._started:
                # 消息开头（尚无任何正文）的空行整段丢弃
                self._started = True
                self._held = 0
            else:
                self._started = True
                if self._held > self._max:
                    self._held = self._max
                out.append("\n" * self._held)
                self._held = 0
            out.append(ch)
        # 尾部暂扣的换行不吐：等下一块（可能是回合结束 flush）
        return "".join(out)

    def flush(self) -> str:
        n = min(self._held, self._max if self._started else 0)
        self._held = 0
        return "\n" * n

    def reset(self) -> None:
        self._held = 0
        self._started = False


class _SummaryStripper:
    """把协议标签 ``<summary>…</summary>`` 从流式文本里剔掉。

    协议要求模型在回复**开头**输出这个标签（L2 摘要的原料），但它是给内核
    用的机器标记，不该出现在对话气泡里。流式场景下标签可能跨 chunk 到达，
    因此用一个带 carry 的小状态机处理，并对末尾「可能是标签前缀」的片段
    做保留，避免把 ``<summ`` 当成正文输出、下一 chunk 又来一个 ``ary>``。

    标签**内部**的内容先缓存而不是立刻丢弃：若到回合结束标签始终没闭合
    （模型没遵守协议），说明它根本不是标签，要把吞掉的内容还给用户——
    直接丢弃会让整条回复凭空消失。
    """

    _OPEN = "<summary>"
    _CLOSE = "</summary>"

    def __init__(self) -> None:
        self._inside = False
        self._carry = ""
        self._inside_buf: List[str] = []

    def feed(self, text: str) -> str:
        buf = self._carry + (text or "")
        self._carry = ""
        if not buf:
            return ""
        out: List[str] = []
        i, n = 0, len(buf)
        while i < n:
            if self._inside:
                # 等闭合标签
                j = buf.find(self._CLOSE, i)
                if j >= 0:
                    self._inside = False
                    self._inside_buf = []           # 正常闭合 → 摘要正文丢弃
                    i = j + len(self._CLOSE)
                    continue
                # 未闭合：除尾部可能的部分闭合标签外，全部吞进摘要缓冲
                rest, carry = self._split_partial(buf, i, self._CLOSE)
                self._carry = carry
                self._inside_buf.append(rest)
                break
            # 未在摘要内：吞掉孤立的闭合标签（开标签落在推理流里时会出现）
            if buf.startswith(self._CLOSE, i):
                i += len(self._CLOSE)
                continue
            j = buf.find(self._OPEN, i)
            jc = buf.find(self._CLOSE, i)
            if jc != -1 and (j == -1 or jc < j):
                out.append(buf[i:jc])
                i = jc + len(self._CLOSE)
                continue
            if j >= 0:
                out.append(buf[i:j])
                self._inside = True
                i = j + len(self._OPEN)
                continue
            # 无完整标签：尾部可能是任一标签的**任意长度**真前缀
            rest, carry = self._split_partial(buf, i, self._OPEN, self._CLOSE)
            self._carry = carry
            out.append(rest)
            break
        return "".join(out)

    @staticmethod
    def _split_partial(buf: str, i: int, *tags: str) -> Tuple[str, str]:
        """返回 (可安全输出的部分, 尾部 carry)。

        流式 delta 可能把标签在**任意位置**切碎（如 ``…<sum`` + ``mary>…``）。
        carry 取 buf 尾部最长的、且是任一 tag 真前缀的后缀——旧实现只检查
        「恰好占满 tag_len-1 窗口」的情况，短前缀会把半个标签当正文发出，
        下一 chunk 的 ``mary>`` 就再也拼不回去。
        """
        n = len(buf)
        best = 0
        for tag in tags:
            for plen in range(min(len(tag) - 1, n - i), 0, -1):
                if tag.startswith(buf[n - plen:]):
                    if plen > best:
                        best = plen
                    break
        return buf[i:n - best], (buf[n - best:] if best else "")

    def flush(self) -> str:
        """收尾：标签始终没闭合时，把吞进去的内容还回去。"""
        c, self._carry = self._carry, ""
        if self._inside:
            self._inside = False
            rescued = "".join(self._inside_buf) + c
            self._inside_buf = []
            return rescued
        self._inside_buf = []
        return c


class Bridge(QObject):
    content = pyqtSignal(str)
    reasoning = pyqtSignal(str)
    tool_start = pyqtSignal(str, object)
    tool_end = pyqtSignal(str, object)
    log = pyqtSignal(str)
    usage = pyqtSignal(dict)
    speed = pyqtSignal(int, float)
    skill = pyqtSignal(object)
    plan = pyqtSignal(object)
    finished = pyqtSignal()
    error = pyqtSignal(str)
    # 通用状态栏提示（worker / 预加载线程 → 主线程底部状态栏，跨线程安全入队）。
    status = pyqtSignal(str)
    # 主模型「预热结束」的单一收口信号：worker.run() 用 try/finally 保证无论
    # 预热成功/失败/跳过、队列是否有消息都 emit 一次，UI 据此解锁发送按钮并
    # 显示最终「已就绪，可对话」。避免旧的「权重加载完就报已就绪」与预热状态
    # 互相打架（用户看到已就绪就发消息 → 队列非空 → 整段跳过预热 → 首句 45s）。
    # 参数是「发出者」：worker 传 self；没有 worker 可预热时的兜底传 None（强制
    # 解锁）。UI 只接受当前 worker 的信号——预热期间重建 agent 时，旧 worker
    # 迟到的收尾信号不能把新一轮预热提前解锁。
    warmup_done = pyqtSignal(object)
    # 一轮的【最终答复】。内核/agent 事后构造的兜底文本（问候收尾、工具失败
    # 熔断占位、MAX_TURNS、关思考兜底作答、空回复提示）只写进 session 与
    # agent.run() 返回值，从未经过 on_content 流式通道 → UI 对话气泡一片空白，
    # 用户看到「想了半天最后什么也没回答」。Agent.run() 的 finally 在
    # on_finished 之前经 BridgeCallbacks emit 本信号；两者都是 worker → UI
    # 的 queued 信号，FIFO 保序。UI 据此在「本轮没有可见正文」时补显示一次。
    final_answer = pyqtSignal(str)
    # blocking requests (worker -> UI)
    confirm_request = pyqtSignal(str)
    ask_request = pyqtSignal(str)


class BridgeCallbacks(AgentCallbacks):
    """AgentCallbacks that forwards everything through the Bridge."""

    def __init__(self, bridge: Bridge):
        self.bridge = bridge
        self._confirm_event = threading.Event()
        self._ask_event = threading.Event()
        self._lock = threading.Lock()
        # 默认「拒绝」而不是「同意」：确认弹窗用于 shell_run / code_run 等
        # 高风险操作，若对话框因任何原因没有回话（超时、事件循环被卡住、
        # 信号丢失），安全的一侧是拒绝执行，而不是默默放行。
        self._confirm_result: bool = False
        self._ask_result: Optional[str] = None
        self._cancelled = False

    # streaming
    def on_content(self, text: str) -> None:
        self.bridge.content.emit(text)
    def on_reasoning(self, text: str) -> None:
        self.bridge.reasoning.emit(text)
    def on_tool_start(self, name: str, args: Dict[str, Any]) -> None:
        self.bridge.tool_start.emit(name, args)
    def on_tool_end(self, name: str, result) -> None:
        self.bridge.tool_end.emit(name, result)
    def on_log(self, line: str) -> None:
        self.bridge.log.emit(line)
        # 诊断开关：BASE_AGENT_KERNEL_LOG=1 时把内核每轮决策日志落盘，
        # 便于复现「问候语卡在反思门循环」类问题（不会进 stdout，不影响正常 UI）。
        if os.environ.get("BASE_AGENT_KERNEL_LOG"):
            try:
                with open("/tmp/base-agent-kernel.log", "a", encoding="utf-8") as _fk:
                    _fk.write(line + "\n")
            except Exception:
                pass
    def on_usage(self, usage: Dict[str, int]) -> None:
        self.bridge.usage.emit(usage)
    def on_token_speed(self, total_tokens: int, speed: float) -> None:
        self.bridge.speed.emit(total_tokens, speed)
    def on_skill_suggested(self, skill) -> None:
        self.bridge.skill.emit(skill)
    def on_plan_updated(self, plan) -> None:
        self.bridge.plan.emit(plan)
    def on_error(self, message: str) -> None:
        self.bridge.error.emit(message)
    def on_finished(self) -> None:
        self.bridge.finished.emit()
    def on_final_answer(self, text: str) -> None:
        self.bridge.final_answer.emit(text)

    # blocking dialogs (called from worker thread)
    # 等待用户回话的最长时间（秒）。超过则视为未获授权 → 拒绝 / 无回答。
    # 600s 太长：用户离开工位时整个回合停在这里空等（期间预填的 KV 也可能
    # 被后台任务冲掉）。120s 足够读完一个确认框；ask_user 场景用户真要离开
    # 会主动点「终止对话」，超时按安全侧处理（拒绝/无回答）。
    _DIALOG_TIMEOUT = 120.0

    def confirm(self, message: str) -> bool:
        if self._cancelled:
            return False
        self._confirm_event.clear()
        with self._lock:
            self._confirm_result = False
        self.bridge.confirm_request.emit(message)
        # Event.wait() 返回 False 表示超时——此时绝不能沿用默认/上一次结果，
        # 否则高风险操作会在用户没点确认的情况下被执行。
        if not self._confirm_event.wait(timeout=self._DIALOG_TIMEOUT):
            return False
        with self._lock:
            return self._confirm_result

    def ask_user(self, prompt: str) -> Optional[str]:
        if self._cancelled:
            return None
        self._ask_event.clear()
        with self._lock:
            self._ask_result = None
        self.bridge.ask_request.emit(prompt)
        if not self._ask_event.wait(timeout=self._DIALOG_TIMEOUT):
            return None
        with self._lock:
            return self._ask_result

    # setters called from UI thread
    def set_confirm_result(self, val: bool) -> None:
        with self._lock:
            self._confirm_result = val
        self._confirm_event.set()

    def set_ask_result(self, val: Optional[str]) -> None:
        with self._lock:
            self._ask_result = val
        self._ask_event.set()

    def reset(self) -> None:
        """Clear per-run state so the next turn starts from a clean slate.

        Without this, ``_cancelled`` stays True after 「终止对话」 and every
        later confirm/ask would be auto-declined; the stale ``_ask_result``
        would also be returned again for the next question.
        """
        self._cancelled = False
        with self._lock:
            self._confirm_result = False
            self._ask_result = None
        self._confirm_event.clear()
        self._ask_event.clear()

    def is_cancelled(self) -> bool:
        """供 Agent.run() 在流式/迭代/工具边界轮询（协作式取消）。"""
        return self._cancelled

    def cancel(self) -> None:
        self._cancelled = True
        self._confirm_event.set()
        self._ask_event.set()


# ===========================================================================
# Worker: runs the agent in a background thread
# ===========================================================================


class AgentWorker(QThread):
    """常驻工作线程：所有用户消息都在**同一条线程**上执行 agent.run()。

    旧实现每回合新建 QThread。这不只是开销问题：MLX 的 KV 缓存绑定创建线程
    的 GPU stream（跨线程复用会抛 "There is no Stream(gpu, N) in current
    thread"，llm.py 据此按线程隔离缓存），每回合换线程 → 缓存每回合都被判定
    跨线程而丢弃 → 多轮对话退回全量预填充。常驻线程让 KV 复用真正命中
    （多轮场景 6.5s → 0.2s 量级）。

    生命周期：
    · ``set_input()`` 入队一条用户消息；``run()`` 循环逐条执行，每条结束
      emit ``bridge.finished``（UI 的 ``_on_finished`` 靠它复位 ``_busy``）。
    · ``shutdown()`` 入队哨兵让循环退出（closeEvent / 重建 agent 时调用）。
      正在执行的回合不受影响——协作取消交给 ``callbacks.cancel()``。
    · 强杀（``_force_stop_agent`` 的 terminate）会让线程死掉但 QThread 对象
      还在：置 ``_dead`` 后 ``set_input`` 拒绝新任务，``_on_send`` 换新线程。
    """

    def __init__(self, agent: Agent, callbacks: BridgeCallbacks):
        super().__init__()
        self._agent = agent
        self._callbacks = callbacks
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._dead = False

    def set_input(self, text: str) -> bool:
        """入队一条用户消息。线程已被强杀时返回 False（调用方需换新 worker）。"""
        if self._dead:
            return False
        self._queue.put(text)
        return True

    def shutdown(self) -> None:
        """请求常驻循环退出；正在执行的回合结束后生效。"""
        self._dead = True
        self._queue.put(None)

    def disconnect_bridge(self) -> None:
        """断开 ``_callbacks.bridge`` 的所有信号连接。

        AgentWorker 自身**不定义任何 pyqtSignal**——``run()`` 里 emit 的是
        ``self._callbacks.bridge.*``（Bridge 的信号）。强杀 / 关窗口时若
        worker 线程还在跑并 emit bridge 信号，会打到已删除的 C++ 对象
        （``RuntimeError: wrapped C/C++ object has been deleted``，PyQt6 下
        可能直接 qFatal）。要断的必须是 bridge。

        **必须逐信号断开**：PyQt6 下 ``bridge.disconnect()``（无参全断）是
        静默 no-op——只打一条 ``wildcard call disconnects from destroyed
        signal`` 警告，实测断开前后 emit 行为完全一样（旧实现因此从未真正
        断开过）。逐信号调用在重复断开时抛 TypeError，属预期，吞掉即可。
        """
        bridge = getattr(getattr(self, "_callbacks", None), "bridge", None)
        if bridge is None:
            return
        for sig in (bridge.content, bridge.reasoning, bridge.tool_start,
                    bridge.tool_end, bridge.log, bridge.usage, bridge.speed,
                    bridge.skill, bridge.plan, bridge.finished, bridge.error,
                    bridge.confirm_request, bridge.ask_request,
                    bridge.status, bridge.warmup_done, bridge.final_answer):
            try:
                sig.disconnect()
            except (TypeError, RuntimeError):
                pass    # 未连接 / C++ 对象已销毁：本就无需再断

    def run(self) -> None:  # type: ignore[override]
        # 模型加载完成后本线程即启动，先做「空闲期预热」，跑在 worker 线程、
        # 与真实生成同线程（缓存不被线程隔离丢弃），串行避免并发抢同一份权重
        # （MLX 前向非线程安全）：
        #  warm_up 先跑：MLX 用真实形状（tools + 易变上下文）推理一次，触发
        #    按序列长度惰性编译的计算图，编译成本锁在启动期而非落在第一句；
        #    GGUF/ONNX 无图编译，内部直接返回。
        #  preload_kv 后跑：把系统提示 eval 进上下文，使首句 prompt 是缓存的
        #    严格扩展 → 命中 form①，跳过数千 token 全量预填充。
        #
        # 关键：预热**无条件执行**。旧实现在「队列已有消息」时整段跳过预热，
        # 理由是不让用户干等，但代价是首句自己承担图编译 + 全量预填充（实测
        # 45s），而用户又常因状态栏过早显示「已就绪」而抢跑 → 预热几乎必然被
        # 跳过、形同虚设。现在 UI 在预热完成前就禁用发送（_warming），队列正常
        # 为空；即便真有消息排队，也先预热再处理，状态机只有一条路径。
        try:
            try:
                # 先预填 system 段：preload_kv 会建立主对话缓存并把 4k+ token
                # 的 prefill 图跑热；随后的 warm_up 只需一个短 prompt 编译
                # decode 形状，不再重复整段 6k prompt 的前向（旧顺序是
                # warm_up 全量 + preload 全量，启动预热约翻倍）。
                self._callbacks.bridge.status.emit(
                    "系统提示预填中（预填上下文 KV，请稍候）")
                self._agent.preload_kv()
            except Exception as e:
                logger.warning("系统提示预热失败(忽略): %s", e)
                self._callbacks.bridge.status.emit("系统提示预热失败（首句会偏慢）")
            try:
                self._callbacks.bridge.status.emit(
                    "主模型预热中（首次推理 / 计算图编译，请稍候）")
                self._agent.warm_up()
            except Exception as e:
                logger.warning("主模型预热失败(忽略): %s", e)
                self._callbacks.bridge.status.emit(
                    "预热失败，但仍可对话（首句会偏慢）")
        finally:
            # 无论预热成功/失败/异常，都必须解锁发送按钮并显示最终态。
            # 漏掉这一步会把 UI 永久锁在「预热中」，比预热本身失效更糟。
            # 传 self 让 UI 能识别「已被替换的旧 worker」的迟到信号。
            self._callbacks.bridge.warmup_done.emit(self)

        # 决策模型（计划评审/收尾拦截/RAG 决策模式）后台预热：首次调用时
        # 同步加载 0.8B 权重需要 1.5~4.6s，会直接卡住第一次 update_plan。
        # 放在 warmup_done 之后、用户空闲时加载，避免与主模型首句抢 GPU。
        def _preload_decision_model() -> None:
            try:
                time.sleep(1.0)
                if not self._queue.empty():
                    logger.debug("决策模型后台预热跳过：已有待处理消息")
                    return
                # 主模型正在生成时不要抢 GPU（决策模型也是 MLX 前向）。
                lock = getattr(getattr(self._agent, "llm", None),
                               "_gen_lock", None)
                if lock is not None:
                    if not lock.acquire(blocking=False):
                        logger.debug("决策模型后台预热跳过：主模型正在生成")
                        return
                    lock.release()
                from ..plan_review import load_plan_model
                load_plan_model(self._agent.config)
                logger.info("决策模型后台预热完成")
            except Exception as e:
                logger.debug("决策模型后台预热跳过: %s", e)

        threading.Thread(target=_preload_decision_model, daemon=True,
                         name="decision-preload").start()
        while True:
            text = self._queue.get()
            if text is None:
                break
            try:
                self._agent.run(text)
            except Exception as e:
                self._callbacks.bridge.error.emit(f"{type(e).__name__}: {e}")
            finally:
                self._callbacks.bridge.finished.emit()


class FetchModelsWorker(QThread):
    fetched = pyqtSignal(list)
    failed = pyqtSignal(str)

    def __init__(self, base_url: str, api_key: str):
        super().__init__()
        self._base_url = base_url
        self._api_key = api_key

    def run(self) -> None:  # type: ignore[override]
        client = None
        try:
            client = LLMClient(base_url=self._base_url, api_key=self._api_key, model="",
                               timeout=30.0, max_tokens=1)
            models = client.list_models()
            # 先取结果再 emit：emit 之后 close 若抛异常，错误会出现在
            # finished 之后无法显示。
            client.close()
            client = None
            self.fetched.emit(models)
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")
        finally:
            # close 不放进 try 的正常路径：list_models 对 4xx/5xx、网络错误
            # 都会抛异常，旧实现此时跳过了 close，httpx 连接池（socket +
            # 线程池）依赖 GC 兜底——每次「获取模型失败」泄漏一个。
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass


class RsiImproveWorker(QThread):
    """后台执行显式 RSI 改进（可能数分钟），不阻塞 UI 事件循环。"""

    rsi_done = pyqtSignal(str)

    def __init__(self, agent, task: str):
        super().__init__()
        self._agent = agent
        self._task = task

    def run(self) -> None:  # type: ignore[override]
        try:
            msg = self._agent.rsi_improve(self._task)
        except Exception as e:
            msg = f"RSI 改进失败: {type(e).__name__}: {e}"
        self.rsi_done.emit(msg or "RSI 改进已完成")


class HarnessHistoryWorker(QThread):
    """后台读 harness git 历史，避免 UI 线程被 git log 卡住。"""

    history_done = pyqtSignal(object)
    history_failed = pyqtSignal(str)

    def __init__(self, agent):
        super().__init__()
        self._agent = agent

    def run(self) -> None:  # type: ignore[override]
        try:
            self.history_done.emit(self._agent.harness_history(limit=20))
        except Exception as e:
            self.history_failed.emit(f"{type(e).__name__}: {e}")


class HarnessRollbackWorker(QThread):
    """后台执行 harness 回滚（git reset 可能耗时）。"""

    rollback_done = pyqtSignal(str)

    def __init__(self, agent, target: str = ""):
        super().__init__()
        self._agent = agent
        self._target = target

    def run(self) -> None:  # type: ignore[override]
        try:
            msg = self._agent.harness_rollback(self._target)
        except Exception as e:
            msg = f"回滚失败: {type(e).__name__}: {e}"
        self.rollback_done.emit(msg)


class VectorDedupWorker(QThread):
    """后台执行向量库去重：清理内容完全相同的重复向量。

    每组同文本只保留「入库时间早」的一份（markdown 缓存 mtime 为代理），
    其余删除，降低同段内容在检索里的双倍召回。全程只读 id/text/source/
    chunk_index 四列（不加载向量），分批删除。

    自定义信号统一 ``dedup_`` 前缀——绝不声明 ``finished``：那会 shadow
    QThread 内建 finished，挂在上面的 deleteLater 会在 run() 执行途中
    销毁线程对象（见 SyncKnowledgeWorker 的同款警告）。
    """

    dedup_log = pyqtSignal(str)
    dedup_progress = pyqtSignal(int, int, str)   # cur, total, msg
    dedup_finished = pyqtSignal(dict)            # {"scanned","groups","removed"}
    dedup_failed = pyqtSignal(str)

    def __init__(self, config, parent=None, partition: str = ""):
        super().__init__(parent)
        self._config = config
        self._partition = partition or ""

    def run(self):
        try:
            from ..rag.engine import RAGEngine
            eng = RAGEngine(
                workspace=self._config.workspace,
                knowledge_base=self._config.knowledge_base,
                embedding_model=getattr(self._config, "rag_embedding_model",
                                        DEFAULT_EMBEDDING_MODEL),
                rag_partitions=str(getattr(self._config, "rag_partitions", "") or ""),
            )
            scope = self._partition or "所有启用分区"
            self.dedup_log.emit(f"[dedup] 开始扫描向量库（{scope}，只读文本列，不加载向量）…")
            # partition 非空 → 仅该分区；空 → 遍历所有启用分区
            stats = eng.dedup_vectors(progress_callback=self._on_progress,
                                      partition=self._partition)
            self.dedup_finished.emit(stats)
        except Exception as e:
            logger.warning("VectorDedupWorker failed: %s", e)
            self.dedup_failed.emit(str(e))

    def _on_progress(self, cur: int, total: int, msg: str) -> None:
        self.dedup_progress.emit(cur, total, msg)


class BuildKGWorker(QThread):
    """后台构建知识图谱（spec 第九步）。

    流程：加载辅助模型（未启用则报错）→ RAGEngine → 遍历切片抽取
    实体/关系 → 聚合入库 → 向量化 → 内存图 + JSON 快照。
    信号前缀 ``kg_``（避免遮蔽 QThread 内建 finished，原因同 SyncKnowledgeWorker）。
    """

    kg_finished = pyqtSignal(dict)     # stats dict
    kg_failed = pyqtSignal(str)        # error message
    kg_progress = pyqtSignal(int, int, str)  # done, total, message
    kg_fallback_notice = pyqtSignal()  # 辅助模型不可用→改走主模型（需提醒用户）

    def __init__(self, workspace: str, knowledge_base: str, config=None,
                 fallback_main_client=None, notice_shown: bool = False):
        super().__init__()
        self._workspace = workspace
        self._knowledge_base = knowledge_base
        self._config = config
        # 辅助模型不可用时的兜底：主线程传入的主模型 client（共享实例，
        # 构建结束绝不 close）；None 表示不允许兜底。
        self._fallback_main_client = fallback_main_client
        self._notice_shown = notice_shown   # 主线程已弹过提示则不重复
        self._engine: Optional[RAGEngine] = None
        self._cancel = threading.Event()
        self._log_buffer: list = []
        self._log_buffer_lock = threading.Lock()

    def _emit_log(self, msg: str) -> None:
        with self._log_buffer_lock:
            self._log_buffer.append(msg)

    def cancel(self) -> None:
        self._cancel.set()

    def _extraction_client(self):
        """KG 抽取用 LLM 客户端，返回 (client, 标签, owns_client)。

        优先辅助模型（独立实例、构建结束 close 释放，不占主模型）；辅助模型
        不可用时退回主线程传入的主模型 client（共享实例，owns=False，绝不
        close），抽取走 kv_group="kg" 隔离，不污染主对话 KV。主模型兜底会让
        对话响应变慢，已在主线程提前弹框告知用户。
        """
        from ..local.factory import build_aux_llm_client
        if bool(getattr(self._config, "aux_llm_enabled", False)):
            try:
                return build_aux_llm_client(self._config), "辅助模型", True
            except Exception as e:
                logger.warning("辅助模型构建失败，尝试主模型兜底: %s", e)
        if self._fallback_main_client is not None:
            return self._fallback_main_client, "主模型（兜底，响应可能变慢）", False
        raise RuntimeError(
            "知识图谱抽取需要辅助模型；辅助模型不可用且没有可用的主模型兜底。"
            "请在「辅助模型」区域启用并加载（建议 ≥4B），或切换为 GLiNER 方案")

    def run(self) -> None:  # type: ignore[override]
        emit_stats = None
        emit_error = None
        aux_client = None
        owns_client = False
        try:
            from ..rag.kg import KGBuilder, KGCancellation, create_extractor
            # 抽取方案：LLM 两种方案构建期必须有 LLM；GLiNER 不依赖。
            scheme = str(getattr(self._config, "rag_kg_extractor", "llm_raw")
                         or "llm_raw").lower()
            if scheme != "gliner":
                aux_client, label, owns_client = self._extraction_client()
                self._emit_log(f"[kg] 抽取使用{label}（首次加载可能需要编译/下载）...")
                if (not owns_client and aux_client is not None
                        and not self._notice_shown):
                    self.kg_fallback_notice.emit()
            else:
                self._emit_log("[kg] GLiNER 方案：不依赖辅助模型，加载本地 NER 模型...")
            self._engine = RAGEngine(
                workspace=self._workspace,
                knowledge_base=self._knowledge_base,
                embedding_model="",
                rerank_model=getattr(self._config, "rag_rerank_model",
                                     DEFAULT_RERANK_MODEL),
                rerank_enabled=False,
                chunk_size=getattr(self._config, "rag_chunk_size", 800),
                chunk_overlap=getattr(self._config, "rag_chunk_overlap", 50),
                overlap_percent=getattr(self._config, "rag_chunk_overlap_percent", 0.05),
                semantic_threshold=getattr(
                    self._config, "rag_chunk_semantic_threshold", 0.55),
                use_semantic=getattr(self._config, "rag_chunk_semantic", True),
                clamp_model=effective_embedding_model(self._config),
                # 多知识分区：各分区的切片一并抽取，统一进同一张图谱
                rag_partitions=str(getattr(self._config, "rag_partitions", "") or ""),
            )
            store = self._engine._get_store()
            # 汇总所有启用分区（含极速检索模式使用的库）；全空才报错
            stores = []
            for p in (self._engine._enabled_partitions() or [None]):
                name = p["name"] if p else ""
                try:
                    s = self._engine._get_store(name or None)
                    if s.count() > 0:
                        stores.append((name, s))
                except Exception as e:
                    self._emit_log(f"[kg] ⚠ 分区「{name or '默认'}」切片检查失败: {e}")
            if not stores:
                raise RuntimeError("知识库为空：请先同步知识库（有切片才能抽取实体/关系）")
            if len(stores) > 1:
                self._emit_log("[kg] 多分区统一抽取 %d 个库: %s" % (
                    len(stores), ", ".join(n or "默认" for n, _ in stores)))
            extractor = create_extractor(
                scheme, aux_client,
                max_entities=int(getattr(self._config, "rag_kg_max_entities", 20)),
                max_relations=int(getattr(self._config, "rag_kg_max_relations", 50)),
                max_desc_chars=int(getattr(
                    self._config, "rag_kg_max_description_chars", 100)),
                glean=bool(getattr(self._config, "rag_kg_glean_enabled", True)),
                raw_json=bool(getattr(self._config, "rag_kg_llm_raw_json", False)),
                constrained=bool(getattr(
                    self._config, "rag_kg_constrained_decode", True)),
                raw_constrained_json=bool(getattr(
                    self._config, "rag_kg_raw_constrained_json", True)),
                raw_constrained_delim=bool(getattr(
                    self._config, "rag_kg_raw_constrained_delim", False)))
            if not extractor.available:
                raise RuntimeError(getattr(extractor, "unavailable_reason", "")
                                   or "抽取器不可用")
            builder = KGBuilder(
                self._engine._rag_dir, store, extractor, stores=stores,
                progress_callback=lambda d, t, m: self.kg_progress.emit(d, t, m),
                cancel_event=self._cancel,
                log_callback=self._emit_log,
            )
            try:
                # UI 按钮是「全量重建」语义：清空旧图谱数据后按当前抽取方案
                # 重建（切换方案/修数据；按文档增量走 MCP ingest_knowledge）。
                stats = builder.build(rebuild=True)
            finally:
                builder.close()
            emit_stats = stats
        except KGCancellation:
            self._emit_log("[kg] 构建已取消")
            emit_error = "构建已取消"
        except Exception as e:
            self._emit_log(f"[kg] ❌ 构建失败: {e}")
            logger.error("BuildKGWorker failed: %s", e, exc_info=True)
            emit_error = f"{type(e).__name__}: {e}"
        finally:
            if self._engine is not None:
                try:
                    self._engine.close()
                except Exception as e:
                    logger.warning("BuildKGWorker: engine close failed: %s", e)
            try:
                if owns_client and aux_client is not None:
                    # 仅释放自建的辅助模型实例（4B 占 2-3GB）；主模型兜底是
                    # 共享实例，close 会令 UI 对话持有的 client 失效，必须跳过。
                    for name in ("unload", "close"):
                        fn = getattr(aux_client, name, None)
                        if callable(fn):
                            fn()
                            break
            except Exception:
                pass
            if emit_error is not None:
                self.kg_failed.emit(emit_error)
            elif emit_stats is not None:
                self.kg_finished.emit(emit_stats)


class ConsolidateKGWorker(QThread):
    """后台语义向量消歧：对库内现有实体做对齐与合并（构建期规则消歧的补位）。

    不依赖 LLM/辅助模型——直接复用构建期算好的实体向量（kg_vectors，
    name+description 文本向量），余弦相似度找出「写法不同但语义同一」的
    实体对齐合并，完成后重建图快照。信号与 BuildKGWorker 同一套（kg_ 前缀，
    避免遮蔽 QThread.finished），UI 槽函数完全复用。
    """

    kg_finished = pyqtSignal(dict)     # stats dict: scanned/merged/threshold
    kg_failed = pyqtSignal(str)        # error message
    kg_progress = pyqtSignal(int, int, str)  # done, total, message

    kind = "consolidate"  # _on_kg_progress/_on_kg_failed 据此区分状态文案

    def __init__(self, workspace: str, knowledge_base: str, config=None):
        super().__init__()
        self._workspace = workspace
        self._knowledge_base = knowledge_base
        self._config = config
        self._engine: Optional[RAGEngine] = None
        self._cancel = threading.Event()
        self._log_buffer: list = []
        self._log_buffer_lock = threading.Lock()

    def _emit_log(self, msg: str) -> None:
        with self._log_buffer_lock:
            self._log_buffer.append(msg)

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:  # type: ignore[override]
        emit_stats = None
        emit_error = None
        try:
            from ..rag.kg import KGCancellation
            self._emit_log("[kg] 语义消歧开始：先补齐缺失实体向量 …")
            self._engine = RAGEngine(
                workspace=self._workspace,
                knowledge_base=self._knowledge_base,
                embedding_model="",
                rerank_model=getattr(self._config, "rag_rerank_model",
                                     DEFAULT_RERANK_MODEL),
                rerank_enabled=False,
                chunk_size=getattr(self._config, "rag_chunk_size", 800),
                chunk_overlap=getattr(self._config, "rag_chunk_overlap", 50),
                overlap_percent=getattr(self._config, "rag_chunk_overlap_percent", 0.05),
                semantic_threshold=getattr(
                    self._config, "rag_chunk_semantic_threshold", 0.55),
                use_semantic=getattr(self._config, "rag_chunk_semantic", True),
                clamp_model=effective_embedding_model(self._config),
            )
            stats = self._engine.kg_semantic_consolidate(
                progress_callback=lambda d, t, m: self.kg_progress.emit(d, t, m),
                cancel_event=self._cancel,
            )
            emit_stats = stats
        except KGCancellation:
            self._emit_log("[kg] 消歧已取消")
            emit_error = "消歧已取消"
        except Exception as e:
            self._emit_log(f"[kg] ❌ 消歧失败: {e}")
            logger.error("ConsolidateKGWorker failed: %s", e, exc_info=True)
            emit_error = f"{type(e).__name__}: {e}"
        finally:
            if self._engine is not None:
                try:
                    self._engine.close()
                except Exception as e:
                    logger.warning("ConsolidateKGWorker: engine close failed: %s", e)
            if emit_error is not None:
                self.kg_failed.emit(emit_error)
            elif emit_stats is not None:
                self.kg_finished.emit(emit_stats)


class SyncKnowledgeWorker(QThread):
    """Background worker for RAG knowledge base ingestion.

    IMPORTANT: Custom signals are prefixed with `sync_` to avoid shadowing
    QThread's built-in `finished` signal. Shadowing `finished` breaks Qt's
    thread lifecycle management — `deleteLater` connected to the custom
    signal fires *inside* run() (before cleanup), while the built-in
    `finished` (emitted after run() returns) is left with no listeners.
    """
    sync_finished = pyqtSignal(dict)   # stats dict
    sync_failed = pyqtSignal(str)       # error message
    sync_progress = pyqtSignal(int, int, str)  # done, total, current_file

    def __init__(self, workspace: str, knowledge_base: str, embedding_model: str = "",
                 force: bool = False, config=None, partition: str = ""):
        super().__init__()
        self._workspace = workspace
        self._knowledge_base = knowledge_base
        self._embedding_model = embedding_model
        self._force = force
        self._config = config
        # 多知识分区："" = 同步所有启用分区（主按钮）；分区名 = 仅同步该分区
        # （分区行「同步」按钮）。引擎侧 rag_partitions 携带分区定义。
        self._partition = partition
        self._engine: Optional[RAGEngine] = None
        # 日志缓冲区：子线程写入，主线程在 _poll_sync_logs 中消费。
        # 用 Lock 保护，避免多 worker 线程 append 与主线程清空之间的竞态。
        self._log_buffer: list = []
        self._log_buffer_lock = threading.Lock()

    def _emit_log(self, msg: str) -> None:
        """将日志追加到缓冲区，由 _poll_sync_logs 消费写入日志面板。"""
        with self._log_buffer_lock:
            self._log_buffer.append(msg)

    def run(self) -> None:  # type: ignore[override]
        self._emit_log("[rag] ────────── 同步引擎启动 ──────────")
        logger.info(
            "SyncKnowledgeWorker start: workspace=%s kb=%s force=%s embedding=%s",
            self._workspace, self._knowledge_base, self._force,
            self._embedding_model or "(default)",
        )
        # 安装临时 handler：捕获 RAG 各模块通过 logging 输出的日志
        # （如 vector_store 的向量化过程日志），写入 _log_buffer。
        # engine.py 的 _log() 则直接通过 log_callback 写 buffer，
        # 不依赖 logging handler。
        #
        # IMPORTANT: 临时 handler 只挂在父 logger `agent.rag` 上，利用 logging
        # 的传播机制捕获所有子模块（engine / vector_store / ...）的日志。
        # 若同时给父 logger 和每个子 logger 都挂 handler，子 logger 的消息
        # 会被自己的 handler 捕获一次，再传播到父 logger 的 handler 捕获一次，
        # 导致每条日志重复输出两遍（叠加 log_callback 即三遍）。
        _tmp_handler = logging.StreamHandler(io.StringIO())
        _tmp_handler.setLevel(logging.INFO)
        _tmp_handler.setFormatter(
            logging.Formatter("%(message)s")
        )
        def _on_rag_log(record):
            msg = _tmp_handler.format(record)
            with self._log_buffer_lock:
                self._log_buffer.append(msg)
        _tmp_handler.emit = _on_rag_log
        # 只挂父 logger；子 logger 保持 NOTSET（默认传播到父 logger）。
        _rag_loggers = [f"{_PKG_ROOT}.rag"]
        for _name in _rag_loggers:
            _l = logging.getLogger(_name)
            _l.setLevel(logging.INFO)
            _l.addHandler(_tmp_handler)
        emit_stats = None
        emit_error = None
        try:
            # 同步前先归还 MLX 的空闲缓冲：GUI 里主/辅模型常驻（MLX 统一内存
            # 不可换出），其推理留下的缓存会占用几百 MB~1GB 水位。同步本身
            # 还要叠加嵌入（~2GB）与扫描件 OCR（数 GB），起步水位越低越不容
            # 易触发系统内存压力。只清空闲缓冲，不影响已加载的模型权重。
            try:
                from ..rag.engine import configure_mlx_memory_limits, release_mlx_pool
                # MLX 默认 cache_limit = 统一内存的 ~75%，空闲 Metal buffer 会
                # 一路涨到上限才归还——16GB 机器上光缓存就能到 ~12GB（实测
                # 同步峰值 footprint 19GB 的主因）。按配置压到指定上限（默认
                # 2GB），空闲即还；2GB 比 1GB 给编译核更宽松缓存、略提速度。
                _cache_mb = int(getattr(self.config, "mlx_cache_limit_mb", 2000))
                configure_mlx_memory_limits(_cache_mb * 1_000_000)
                release_mlx_pool()
            except Exception as e:  # 防御：清理失败不该中断同步
                logger.debug("SyncKnowledgeWorker: pre-sync mlx cleanup failed: %s", e)
            # 解析并发说明：docling 转换器现为**并行实例池**（`_DOCLING_POOL_SIZE`，
            # 本机 16GB 默认 1）。2 个 MPS 实例与 MLX embedding 并发抢 GPU 会触发 GPU 重置
            # → torch-MPS 状态损坏 → 原生 SIGSEGV 硬崩（2026-10-25 实测多次，崩溃报告
            # Malloc 仅 3.8G、非 OOM），故 16GB 默认回到 1（1 个 MPS 实例稳定）。
            # ⚠️ 约束是 GPU 稳定性不是内存（每实例常驻权重约 3-3.5GB）；≥32GB 可试 2、
            # ≥64GB 可 4。embedding 已改为单实例（self._ef 共享单例，多实例无收益且有
            # 死锁/线程安全风险），store 仍串行。
            self._engine = RAGEngine(
                workspace=self._workspace,
                knowledge_base=self._knowledge_base,
                embedding_model=self._embedding_model,
                rerank_model=getattr(self._config, "rag_rerank_model",
                                     DEFAULT_RERANK_MODEL),
                rerank_enabled=bool(getattr(self._config, "rag_rerank_enabled", True)),
                # 切片大小/重叠从 config 接线（此前 GUI 同步路径没传，导致引擎
                # 用默认 1000，远超 bge 的 512 窗口、切片被静默截断——见
                # _clamp_chunk_size_to_model_window 兜底，但这里仍尊重用户配置）。
                chunk_size=getattr(self._config, "rag_chunk_size", 800),
                chunk_overlap=getattr(self._config, "rag_chunk_overlap", 50),
                overlap_percent=getattr(self._config, "rag_chunk_overlap_percent", 0.05),
                semantic_threshold=getattr(
                    self._config, "rag_chunk_semantic_threshold", 0.55),
                use_semantic=getattr(self._config, "rag_chunk_semantic", True),
                # 窗口夹紧用实际生效的本地模型（local 模式取 local_embedding_model），
                # 避免 rag_embedding_model 的遗留值（如 bge 目录名）把 800 夹成 510。
                clamp_model=effective_embedding_model(self._config),
                # 检索阅读模式：Markdown 之后全部交给 ColBERT 三表。
                # 阅读模式不再由独立开关决定：极速检索模式固定使用 ColBERT
                # 阅读模式；向量/决策模式即使用旧配置开关为 true 也不启用。
                reading_mode=(
                    str(getattr(self._config, "rag_mode", "vector")
                        or "vector").strip().lower() == "fast"),
                reading_quant_bits=int(getattr(
                    self._config, "rag_reading_quant_bits", 4) or 4),
                reading_coarse_k=int(getattr(
                    self._config, "rag_reading_coarse_k", 50) or 50),
                reading_top_n=int(getattr(
                    self._config, "rag_reading_top_n", 3) or 3),
                reading_min_score=float(getattr(
                    self._config, "rag_reading_min_score", 0.61) or 0.0),
                reading_use_ann=bool(getattr(
                    self._config, "rag_reading_use_ann", False)),
                reading_model_dir=str(getattr(
                    self._config, "rag_reading_model_dir", "") or ""),
                reading_chunk_max=int(getattr(
                    self._config, "rag_reading_chunk_max", 3000) or 3000),
                reading_chunk_min=int(getattr(
                    self._config, "rag_reading_chunk_min", 2500) or 2500),
                reading_semantic_threshold=float(getattr(
                    self._config, "rag_reading_semantic_threshold", 0.55)),
                embed_background=bool(getattr(
                    self._config, "rag_embed_background", True)),
                # RAG 检索模式三选一 + 决策判定参数（检索期消费；同步管线与
                # normal 一致，签名沿用，不触发重建）。
                rag_mode=str(getattr(self._config, "rag_mode", "vector") or "vector"),
                rag_wiki_dir=str(getattr(self._config, "rag_wiki_dir", "") or ""),
                wiki_two_stage=bool(getattr(
                    self._config, "rag_wiki_two_stage", True)),
                wiki_refine_delay_seconds=float(getattr(
                    self._config, "rag_wiki_refine_delay_seconds", 2.0) or 0),
                wiki_refine_batch=int(getattr(
                    self._config, "rag_wiki_refine_batch", 10) or 10),
                wiki_dream_enabled=bool(getattr(
                    self._config, "rag_wiki_dream_enabled", True)),
                wiki_dream_interval_hours=float(getattr(
                    self._config, "rag_wiki_dream_interval_hours", 24.0) or 0),
                wiki_dream_sample_size=int(getattr(
                    self._config, "rag_wiki_dream_sample_size", 5) or 0),
                wiki_dream_max_patches=int(getattr(
                    self._config, "rag_wiki_dream_max_patches", 10) or 0),
                rag_decision_model_backend=str(getattr(
                    self._config, "rag_decision_model_backend", "mlx-vlm") or "mlx-vlm"),
                rag_decision_model_path=str(getattr(
                    self._config, "rag_decision_model_path", "") or ""),
                rag_decision_coarse_k=int(getattr(
                    self._config, "rag_decision_coarse_k", 50) or 50),
                rag_decision_use_core_sentences=bool(getattr(
                    self._config, "rag_decision_use_core_sentences", True)),
                rag_decision_core_top=int(getattr(
                    self._config, "rag_decision_core_top", 3) or 3),
                rag_decision_top_n=int(getattr(
                    self._config, "rag_decision_top_n", 5) or 5),
                rag_partitions=str(getattr(self._config, "rag_partitions", "") or ""),
            )
            self._emit_log("[rag] RAG 引擎初始化完成，开始同步...")
            stats = self._engine.ingest(
                force=self._force,
                progress_callback=self._on_progress,
                log_callback=self._emit_log,
                partition=self._partition or "",
            )
            logger.info(
                "SyncKnowledgeWorker done: found=%d extracted=%d skipped=%d deleted=%d duplicated=%d chunks=%d errors=%d cancelled=%s",
                stats.get("files_found", 0), stats.get("files_extracted", 0),
                stats.get("files_skipped", 0), stats.get("files_deleted", 0),
                stats.get("files_duplicated", 0),
                stats.get("chunks", 0), len(stats.get("errors", [])),
                stats.get("cancelled", False),
            )
            self._emit_log(
                f"[rag] 同步完成: 扫描{stats.get('files_found',0)}文件, "
                f"提取{stats.get('files_extracted',0)}, 跳过{stats.get('files_skipped',0)}, "
                f"切片{stats.get('chunks',0)}"
            )
            emit_stats = stats
        except Exception as e:
            self._emit_log(f"[rag] ❌ 同步失败: {e}")
            logger.error("SyncKnowledgeWorker failed: %s", e, exc_info=True)
            emit_error = f"{type(e).__name__}: {e}"
        finally:
            # 移除临时 handler
            for _name in _rag_loggers:
                try:
                    logging.getLogger(_name).removeHandler(_tmp_handler)
                except Exception:
                    pass
            # Release the VectorStore's resources (LanceDB connection, FastEmbed
            # ONNX model ~130MB, BGE reranker ~500MB). Without this, every sync
            # run leaks ~600MB of C++ heap memory because the ONNX Runtime
            # InferenceSession is not promptly GC'd by Python.
            if self._engine is not None:
                try:
                    self._engine.close()
                    logger.info("SyncKnowledgeWorker: RAG engine closed")
                except Exception as e:
                    logger.warning("SyncKnowledgeWorker: engine close failed: %s", e)
            # Emit the signal only after cleanup is complete so the main
            # thread's UI reset / reload_rag() runs against a fully released
            # worker-side engine.
            if emit_error is not None:
                logger.info("SyncKnowledgeWorker: emitting sync_failed")
                self.sync_failed.emit(emit_error)
            elif emit_stats is not None:
                logger.info("SyncKnowledgeWorker: emitting sync_finished with stats keys=%s",
                            list(emit_stats.keys()) if isinstance(emit_stats, dict) else type(emit_stats))
                self.sync_finished.emit(emit_stats)
            else:
                # 防御：如果 emit_error 和 emit_stats 都是 None（极端情况：
                # RAGEngine 构造或 ingest 抛出非 Exception 的 BaseException，
                # 如 KeyboardInterrupt），确保 UI 不会永远卡在"同步中"。
                logger.error(
                    "SyncKnowledgeWorker: BOTH emit_error and emit_stats are None! "
                    "Emitting sync_failed as fallback to unblock UI."
                )
                self.sync_failed.emit("Unknown sync error (no stats or error captured)")

    def cancel(self) -> None:
        """请求取消 ingest（在当前文件/批处理完成后生效）。"""
        if self._engine is not None:
            self._engine.cancel()

    def _on_progress(self, done: int, total: int, current: str) -> None:
        self.sync_progress.emit(done, total, current)


class InstallDepsWorker(QThread):
    """Background worker for checking and installing missing RAG dependencies.

    IMPORTANT: the completion signal is named ``deps_finished``, NOT
    ``finished``.  ``QThread`` already defines a built-in ``finished`` signal
    that is emitted *after* ``run()`` returns; declaring a custom signal with
    the same name shadows it, so anything connected to it (e.g.
    ``deleteLater``) fires from inside ``run()`` — deleting the QThread while
    it is still running.  See the same note on SyncKnowledgeWorker.
    """
    progress = pyqtSignal(str)
    deps_finished = pyqtSignal(object)  # DependencyReport

    def __init__(self, kb_path: str):
        super().__init__()
        self._kb_path = kb_path
        self._cancelled = threading.Event()

    def cancel(self) -> None:
        """Signal the worker to stop (best-effort, pip install can't be interrupted)."""
        self._cancelled.set()

    def run(self) -> None:  # type: ignore[override]
        try:
            if self._cancelled.is_set():
                self.progress.emit("依赖检查已取消")
                self.deps_finished.emit(None)
                return
            from ..rag.deps import ensure_dependencies
            report = ensure_dependencies(
                self._kb_path,
                auto_install=True,
                include_core=True,
                progress_callback=self.progress.emit,
            )
            if self._cancelled.is_set():
                self.progress.emit("依赖检查已取消")
                self.deps_finished.emit(None)
                return
            self.deps_finished.emit(report)
        except Exception as e:
            self.progress.emit(f"依赖检查异常: {e}")
            self.deps_finished.emit(None)


# ===========================================================================
# Hosted-panel dialogs: config window / log window
# ===========================================================================


class _HostedPanelDialog(QDialog):
    """承载「主窗口长期持有的面板控件树」的对话框基类。

    面板在对话框与主窗口的隐藏宿主之间搬移：打开窗口时挂进对话框，关闭时移回
    宿主。控件对象因此全程常驻 —— 主窗口里各处引用（``self.base_url_edit`` /
    ``self.log_view`` …）不必关心父窗口是谁，也不必在每次开关窗口时重建：
    重建会丢掉用户已填未应用的输入，也会丢掉还没被查看的日志。
    """

    def __init__(self, title: str, min_w: int, min_h: int,
                 panel: Optional[QWidget] = None,
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(10, 10, 10, 10)
        self._lay.setSpacing(8)
        self._panel: Optional[QWidget] = None
        self.setWindowTitle(title)
        self.setMinimumSize(min_w, min_h)
        if panel is not None:
            self.attach(panel)
        self._build_footer(self._lay)

    def _build_footer(self, lay: QVBoxLayout) -> None:
        """对话框底部按钮行（子类可覆盖）。"""
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        close_btn = QPushButton("关闭")
        close_btn.setFixedWidth(96)
        close_btn.clicked.connect(self.close)
        btn_row.addWidget(close_btn)
        lay.addLayout(btn_row)

    def attach(self, panel: QWidget) -> None:
        """把面板挂进对话框（重复调用只是移动父窗口，不重建控件）。"""
        self._panel = panel
        self._lay.addWidget(panel)
        panel.show()

    def detach(self, host: QWidget) -> None:
        """把面板移回隐藏宿主，避免它随对话框一起被销毁。"""
        panel = self._panel
        self._panel = None
        if panel is None:
            return
        host_lay = host.layout()
        if host_lay is not None:
            host_lay.addWidget(panel)
        else:
            panel.setParent(host)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        parent = self.parent()
        host = getattr(parent, self._host_attr, None)
        if host is not None:
            self.detach(host)
        super().closeEvent(event)

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        self._center_on_parent()

    def _center_on_parent(self) -> None:
        parent = self.parent()
        if parent is None:
            return
        try:
            geo = parent.geometry()
            self.move(geo.center().x() - self.width() // 2,
                      geo.center().y() - self.height() // 2)
        except Exception:
            pass


class ReadingIndexWorker(QThread):
    """后台构建/续建 ColBERT 中心向量 ANN 索引（不加载 587MB 模型）。"""

    done = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, workspace: str, model_dir: str = "",
                 parent: Optional[QObject] = None):
        super().__init__(parent)
        self._workspace = workspace
        self._model_dir = model_dir

    def run(self) -> None:  # type: ignore[override]
        try:
            from ..rag.colbert_store import get_store_for_workspace
            store = get_store_for_workspace(self._workspace,
                                            model_dir=self._model_dir)
            self.done.emit(store.build_ann_index(rebuild=True))
        except Exception as e:
            logger.error("ReadingIndexWorker failed: %s", e, exc_info=True)
            self.failed.emit(f"{type(e).__name__}: {e}")


class ConfigDialog(_HostedPanelDialog):
    """配置窗口：承载原主窗口顶部配置区的全部内容。

    配置项较多（含检索阅读模式）时面板高度会超过小屏窗口，必须放在
    QScrollArea 里，否则底部区域会被裁掉、用户看不到也无法操作。
    """

    _host_attr = "_config_host"

    def __init__(self, panel: QWidget, parent: Optional[QWidget] = None):
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll_added = False
        super().__init__("配置", 900, 700, panel, parent)

    def _build_footer(self, lay: QVBoxLayout) -> None:
        """底部按钮行：关闭前增加「应用配置」，避免改动未保存直接退出。"""
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        apply_btn = QPushButton("应用配置")
        apply_btn.setFixedWidth(96)
        apply_btn.setStyleSheet("font-weight:600;")
        apply_btn.setToolTip("保存当前全部配置（含知识分区行）并重建 Agent")
        parent = self.parent()
        if parent is not None and hasattr(parent, "_on_apply_config"):
            apply_btn.clicked.connect(parent._on_apply_config)
        btn_row.addWidget(apply_btn)
        restore_btn = QPushButton("恢复上次配置")
        restore_btn.setToolTip("从最近一次自动备份恢复 config.json")
        if parent is not None and hasattr(parent, "_on_restore_config"):
            restore_btn.clicked.connect(parent._on_restore_config)
        btn_row.addWidget(restore_btn)
        close_btn = QPushButton("关闭")
        close_btn.setFixedWidth(96)
        close_btn.clicked.connect(self.close)
        btn_row.addWidget(close_btn)
        lay.addLayout(btn_row)

    def attach(self, panel: QWidget) -> None:
        self._panel = panel
        self._scroll.setWidget(panel)
        if not self._scroll_added:
            self._lay.addWidget(self._scroll, 1)
            self._scroll_added = True
        panel.show()

    def detach(self, host: QWidget) -> None:
        panel = self._panel
        self._panel = None
        if panel is not None and self._scroll.widget() is panel:
            self._scroll.takeWidget()
        if panel is None:
            return
        host_lay = host.layout()
        if host_lay is not None:
            host_lay.addWidget(panel)
        else:
            panel.setParent(host)


class LogWindow(_HostedPanelDialog):
    """日志窗口：承载原右栏的日志面板（右上角「日志」按钮打开）。

    窗口关闭期间日志仍会持续写入面板（``_append_log`` / 知识库同步轮询都直接
    写 ``self.log_view``），重新打开即可看到完整历史，不会丢行。
    """

    _host_attr = "_log_host"

    def __init__(self, panel: QWidget, parent: Optional[QWidget] = None):
        super().__init__("日志", 900, 620, panel, parent)


# ===========================================================================
# 对话区：可点击的参考切片气泡
# ===========================================================================


class _ChatView(QTextEdit):
    """对话区。QTextEdit 不自带 anchorClicked，这里把气泡链接转成信号。

    只拦截 ``chunk://`` 链接：其余 HTML 保持原有行为（选中/滚动/拖拽）。
    """

    chunk_clicked = pyqtSignal(str)

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            href = self.anchorAt(event.position().toPoint())
            if href.startswith("chunk://"):
                self.chunk_clicked.emit(href)
                event.accept()
                return
        super().mousePressEvent(event)


# ===========================================================================
# Keyed plain text editor: Enter sends, Shift+Enter newline
# ===========================================================================


class SendEditor(QPlainTextEdit):
    send_requested = pyqtSignal()

    def keyPressEvent(self, e: QKeyEvent) -> None:  # type: ignore[override]
        # 裸 Enter/Return 发送；Shift/Ctrl/Meta+Enter 走 super()（换行）。
        #
        # IME 预编辑态按回车是「确认候选词」而非「发送」：此时 Return 事件的
        # text() 为空；普通回车的 text() 为 "\r"（非空）。用「text 非空」区分
        # 二者——旧实现多写了 .strip("\r\n")，把普通回车的 "\r" 也剥成空，
        # 导致普通回车永远不进入发送分支、回车发送彻底失效（只能点按钮）。
        if (e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                and not (e.modifiers() & ~Qt.KeyboardModifier.KeypadModifier)
                and (e.text() or "") != ""):
            self.send_requested.emit()
            e.accept()
            return
        super().keyPressEvent(e)


# ===========================================================================
# 首次启动 · 默认模型自动下载（hf-mirror.com，断点续传 + 进度）
# ===========================================================================


class _ModelDownloadWorker(QThread):
    """后台下载缺失的默认本地模型（不阻塞 UI 线程，进度经信号投递）。"""

    # done_bytes / total_bytes / 当前文件描述
    progress = pyqtSignal(int, int, str)
    finished_ok = pyqtSignal(list)   # 每个模型的下载统计
    failed = pyqtSignal(str)         # 错误信息（"__cancelled__" 表示用户取消）

    def __init__(self, config: AgentConfig, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._config = config
        self.cancel = threading.Event()

    def run(self) -> None:
        from ..local import model_downloader as _md
        try:
            # 每次尝试都重查缺失：重试时已完成的模型（目录完整）自动跳过。
            missing = _md.check_missing_models(self._config)
            if not missing:
                self.finished_ok.emit([])
                return
            results = _md.download_missing_models(
                self._config,
                progress_cb=lambda d, t, s: self.progress.emit(d, t, s),
                cancel_event=self.cancel)
            self.finished_ok.emit(results)
        except _md.ModelDownloadCancelled:
            self.failed.emit("__cancelled__")
        except Exception as e:  # 网络/HTTP/校验等一切失败
            logger.error("默认模型下载失败: %s", e)
            self.failed.emit(str(e))


class ModelDownloadDialog(QDialog):
    """首次启动的模态下载对话框：下载完成前软件不可用。

    显示总体字节进度、当前文件与实时速度；失败时可重试（已下载部分经
    ``.part`` + Range 断点续传，不会重头来）；「取消并退出」终止整个应用。
    """

    def __init__(self, config: AgentConfig,
                 missing: list, parent: Optional[QWidget] = None):
        super().__init__(parent)
        from ..local import model_downloader as _md
        self._md = _md
        self._config = config
        self._missing = missing
        self._worker: Optional[_ModelDownloadWorker] = None
        self._last_tick = 0.0
        self._last_bytes = 0
        self._speed = 0.0

        self.setWindowTitle("首次使用 · 需要联网下载模型")
        self.setModal(True)
        self.setMinimumWidth(620)

        lay = QVBoxLayout(self)
        names = "\n".join(
            f"  • {t.display_name}：{t.repo_name}" for t in missing)
        base = getattr(config, "hf_mirror_base_url", "") or _md.DEFAULT_BASE_URL
        ns = getattr(config, "hf_model_namespace", "") or _md.DEFAULT_NAMESPACE
        info = QLabel(
            "检测到默认本地模型尚未就绪：\n"
            f"{names}\n\n"
            f"将从 {base}（{ns}/<模型名>）下载运行所需的文件到 models/ 目录。\n"
            "下载完成前软件无法使用，请保持网络连接；中断后重试会自动断点续传。")
        info.setWordWrap(True)
        lay.addWidget(info)

        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setValue(0)
        lay.addWidget(self._bar)

        self._status = QLabel("正在获取文件清单…")
        self._status.setWordWrap(True)
        lay.addWidget(self._status)

        self._err = QLabel("")
        self._err.setWordWrap(True)
        self._err.setStyleSheet("color: #c0392b;")
        self._err.hide()
        lay.addWidget(self._err)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self._retry_btn = QPushButton("重试")
        self._retry_btn.hide()
        self._retry_btn.clicked.connect(self._start)
        self._quit_btn = QPushButton("取消并退出")
        self._quit_btn.clicked.connect(self._on_cancel)
        btn_row.addWidget(self._retry_btn)
        btn_row.addWidget(self._quit_btn)
        lay.addLayout(btn_row)

        self._start()

    # -- 下载控制 ----------------------------------------------------------

    def _start(self) -> None:
        self._err.hide()
        self._retry_btn.hide()
        self._quit_btn.setText("取消并退出")
        self._bar.setValue(0)
        self._status.setText("正在获取文件清单…")
        self._worker = _ModelDownloadWorker(self._config, parent=self)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._last_tick = time.monotonic()
        self._last_bytes = 0
        self._worker.start()

    def _on_cancel(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel.set()
            self._quit_btn.setEnabled(False)
            self._quit_btn.setText("正在取消…")
            return
        QApplication.quit()

    def _on_progress(self, done: int, total: int, current: str) -> None:
        if total > 0:
            self._bar.setRange(0, 100)
            self._bar.setValue(min(100, int(done * 100 / total)))
        now = time.monotonic()
        dt = now - self._last_tick
        if dt >= 0.5:
            inst = (done - self._last_bytes) / dt if dt > 0 else 0.0
            # 指数平滑，避免速度数字跳动
            self._speed = inst if self._speed <= 0 else self._speed * 0.6 + inst * 0.4
            self._last_tick = now
            self._last_bytes = done
        speed = (f"{self._speed / 1e6:.1f} MB/s"
                 if self._speed >= 1e6 else f"{self._speed / 1e3:.0f} KB/s")
        self._status.setText(
            f"{current}\n"
            f"{done / 1e9:.2f} / {total / 1e9:.2f} GB    {speed}")

    def _on_done(self, results: list) -> None:
        self._worker = None
        self.accept()

    def _on_failed(self, msg: str) -> None:
        self._worker = None
        if msg == "__cancelled__":
            # 用户取消 → 退出应用（下载完成前不可使用）
            QApplication.quit()
            return
        self._err.setText(f"下载失败：{msg}\n"
                          "可重试（已下载部分自动续传），或取消并退出软件。")
        self._err.show()
        self._retry_btn.show()
        self._quit_btn.setText("退出软件")

    def closeEvent(self, e) -> None:  # noqa: N802 (Qt 命名)
        # 模态期间不允许点右上角 × 绕过「下载完成才能使用」；只能走按钮。
        if self._worker is not None and self._worker.isRunning():
            e.ignore()
            return
        super().closeEvent(e)


# ===========================================================================
# Main window
# ===========================================================================


class MainWindow(QMainWindow):
    # 本地模型后台预加载完成（跨线程）→ UI 线程更新按钮态：key=「main」/「aux」，success=是否成功。
    model_loaded = pyqtSignal(str, bool)
    # 预热阶段的状态提示：后台预加载线程 → 主线程底部状态栏。
    # 预热在子线程阻塞跑，不能直接碰 QWidgets（跨线程崩溃），统一走信号
    # queued 投到 UI 线程更新 status_label。
    warmup_status = pyqtSignal(str)
    # 定时任务（scheduler 线程 → UI 线程）：
    #   sched_result(name, text)：tool 任务执行结果，追加到对话气泡；
    #   sched_agent(name, prompt)：agent 任务，投递到常驻对话线程执行；
    #   sched_log(line)：调度器日志（任务在 worker/scheduler 线程创建/执行，
    #   不能直接碰 log_view）。
    sched_result = pyqtSignal(str, str)
    sched_agent = pyqtSignal(str, str)
    sched_log = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        # 关窗竞态闸门：预加载线程 finish 后据此拒绝新建 worker / 发信号。
        self._closing = False
        self.model_loaded.connect(self._on_model_loaded)
        self.warmup_status.connect(self._on_warmup_status)
        self.sched_result.connect(self._on_scheduled_result)
        self.sched_agent.connect(self._on_scheduled_agent)
        self.sched_log.connect(self._append_log)
        self.setWindowTitle("Base Augment Agent")
        self.resize(1280, 820)

        self.config = AgentConfig.load(CONFIG_PATH)
        self.config.ensure_workspace()
        # 让 RAG 解析层感知 OCR 配置开关（CoreML EP / 预处理）。
        # _OCR_CONFIG 是模块级全局，SyncKnowledgeWorker 同进程运行，全局注入一次即可生效。
        from agent.rag import parsers as _rag_parsers
        _rag_parsers.set_ocr_config(self.config)
        # docling 转换器池大小（UI「并发实例」），默认 1。
        from agent.rag.docling_parser import set_docling_pool_size
        set_docling_pool_size(getattr(self.config, "rag_docling_pool_size", 1))
        # PDF 统一解析引擎选择（docling | marker | ovis），同上全局注入一次。
        from agent.rag import engine as _rag_engine_mod
        _rag_engine_mod.set_pdf_engine(getattr(self.config, "rag_pdf_engine", "docling"))
        # OvisOCR2 模型配置（#133，ovis 引擎用；docling/marker 模式下不加载）。
        _rag_engine_mod.set_ovis_model_config(
            getattr(self.config, "rag_ocr_engine", "mlx-vlm"),
            getattr(self.config, "rag_ocr_model_name", "OvisOCR2-0.8B-MLX-4bit"),
            getattr(self.config, "rag_ocr_model_path", ""),
            getattr(self.config, "rag_ocr_mmproj_path", ""),
            getattr(self.config, "rag_ocr_tokenizer_path", ""),
        )
        # docling OCR scale 配置（#132：固定值默认 2.0，动态策略默认关）。
        from agent.rag.docling_parser import set_ocr_scale_config
        set_ocr_scale_config(
            base=getattr(self.config, "rag_ocr_scale_base", 2.0),
            dynamic=getattr(self.config, "rag_ocr_scale_dynamic", False),
            table=getattr(self.config, "rag_ocr_scale_table", 2.5),
            vision_level=getattr(self.config, "rag_ocr_vision_level", "accurate"),
        )
        self._bridge = Bridge()
        self._callbacks = BridgeCallbacks(self._bridge)
        # bridge 的全部信号连接统一走 _connect_bridge()（在 _wire_signals 里
        # 调用）：强杀会整组断开再重连，连接清单分散在两处必然出现「断开清单
        # 含 X、重连清单漏 X」的失联。这里不再单独 connect。
        self._llm: Optional[LLMClient] = None
        self._agent: Optional[Agent] = None
        self._worker: Optional[AgentWorker] = None
        self._fetch_worker: Optional[FetchModelsWorker] = None
        self._sync_worker: Optional[SyncKnowledgeWorker] = None
        self._dedup_worker: Optional[VectorDedupWorker] = None
        self._deps_worker: Optional[InstallDepsWorker] = None
        self._deps_cancelled: bool = False  # True if user cancelled during deps check
        # 定时任务：服务对象 + 待执行的 agent 任务队列（当前对话忙时排队）。
        self._scheduler = None
        self._pending_scheduled: List[Tuple[str, str, str]] = []
        self._streaming_assistant = False  # True while appending content to current assistant bubble
        # 本轮是否真的往对话气泡写入过可见正文（_summary_stripper 剥离后）。
        # 内核事后构造的兜底答复不走 on_content，气泡会一片空白；收尾时若本标志
        # 仍为 False，就用 _pending_final_answer 补显示一次。
        self._turn_has_visible = False
        self._pending_final_answer = ""
        # 检索即展示：本轮工具返回的切片附件（只在 UI 侧流转，不进上下文），
        # 回合结束后渲染成气泡；token → 附件 供点击时取原文。
        self._turn_attachments: List[Dict[str, Any]] = []
        self._chunk_refs: Dict[str, Dict[str, Any]] = {}
        self._chunk_ref_seq = 0
        self._busy = False
        # True = 主模型权重加载/预热尚未结束。此时发送按钮禁用、_on_send 拒绝
        # 入队：否则用户看到「已就绪」就发消息，worker.run() 会因队列非空整段
        # 跳过预热，图编译 + 全量预填充全压在首句（实测 45s）。由 warmup_done
        # 信号（worker.run() 的 try/finally）统一复位，保证不会永久锁死。
        self._warming = False
        self._total_tokens = 0
        # 工作线程被 terminate() 强杀后置位：此后不能再走任何需要取锁的
        # 资源释放（tools.shutdown 等）—— 被杀线程持有的锁永远不会被释放。
        self._worker_terminated = False
        # wait 超时的 QThread 孤儿：最后一个 Python 引用归零会触发 sip 析构
        # → qFatal。保留引用到进程退出，closeEvent 时再统一 wait 一次。
        self._orphan_workers: list = []
        self._preload_threads: dict = {}  # key(main/aux) → 预加载线程，见 _preload_client
        # 同步进行中标志：供 _set_controls_busy 判定是否跳过对同步控件的重置。
        self._sync_active = False
        self._stop_watchdog: Optional[QTimer] = None
        # 流式输出缓冲（配合 _stream_timer 合并刷新）
        self._pending_content: List[str] = []
        self._pending_reasoning: List[str] = []
        self._stream_timer: Optional[QTimer] = None
        # 协议标签剥离器（每个 assistant 回合重建）
        self._summary_stripper = _SummaryStripper()
        # 流式正文大片空白收缩器（与 stripper 同生命周期）
        self._blank_shrinker = _BlankShrinker()
        # 日志轮询定时器：每 100ms 检查 sync_worker._log_buffer，
        # 把新日志追加到 log_view。绕过 Qt queued signal 机制，
        # 避免在 GIL 竞争下信号无法被主线程处理的问题。
        self._log_poll_timer = QTimer()
        self._log_poll_timer.setInterval(100)  # 100ms
        self._log_poll_timer.timeout.connect(self._poll_sync_logs)
        # 闲时后台逐章摘要调度器（rag/chapter_summarizer.py）：agent 空闲且
        # 无同步类 worker 运行时，每 15 分钟（复用已加载辅助引擎）/ 5 分钟
        # （临时加载）为知识库书籍补一章摘要。无论辅助引擎是否「启用」都会
        # 执行——未加载时临时加载、用完即卸载。全部依赖经 callable 注入，
        # 调度器不持有 UI/引擎/辅助引擎强引用。
        from ..rag.chapter_summarizer import ChapterSummaryScheduler
        self._summary_scheduler = ChapterSummaryScheduler(
            get_config=lambda: self.config,
            get_engine=lambda: (
                self._agent.tools.get_rag_engine()
                if (getattr(self, "_agent", None) is not None
                    and getattr(self._agent, "tools", None) is not None)
                else None),
            get_shared_aux=lambda: getattr(self, "_aux_llm", None),
            wiki_refresh=lambda: (
                self._agent.tools.get_rag_engine().refresh_wiki()
                if (getattr(self, "_agent", None) is not None
                    and getattr(self._agent, "tools", None) is not None
                    and getattr(self._agent.tools, "get_rag_engine", None)
                    is not None)
                else None),
            is_idle=lambda: (
                not self._busy
                and not self._sync_active
                and not self._is_worker_running(getattr(self, "_sync_worker", None))
                and not self._is_worker_running(getattr(self, "_deps_worker", None))
                and not self._is_worker_running(getattr(self, "_dedup_worker", None))
                and not self._is_worker_running(getattr(self, "_fetch_worker", None))
                # 知识图谱构建/消歧正在跑时不让摘要抢辅助模型：两者都用同一份
                # 本地权重，并发只会互相拖慢，且构建期需要稳定的抽取吞吐。
                and not self._is_worker_running(getattr(self, "_kg_worker", None))
            ),
        )
        self._summary_scheduler.start()
        # Pending skill suggestion — cached when the agent emits
        # on_skill_suggested during a run, and shown as a dialog AFTER the
        # run finishes. Showing a modal dialog during streaming would block
        # the UI event loop and prevent content/reasoning chunks from
        # rendering, making the app look frozen.
        self._pending_skill: Optional[Skill] = None

        self._build_ui()
        self._wire_signals()
        self._setup_log_bridge()
        self._apply_config_to_widgets()
        # 定时任务服务：工具层通过 scheduler.get_scheduler() 取用；必须在
        # _rebuild_agent 之前就绪（模型可能一开始就调用 schedule_tools）。
        self._init_scheduler()
        # 首次启动：默认本地模型缺失 → 模态联网下载（hf-mirror.com），完成后才继续
        # 初始化（_rebuild_agent 会加载 embedding/reranker，缺权重必然报错）。
        self._ensure_default_models()
        self._rebuild_agent()
        # 启动主动加载：本地模式自动加载主模型；辅助模型仅在勾选「启用」时加载。
        self._auto_load_startup()

    # ------------------------------------------------------------------
    # 首次启动：默认本地模型自动下载（先确认处置方式，模态，完成前不可用）
    # ------------------------------------------------------------------
    def _ensure_default_models(self) -> None:
        """默认本地模型（embedding/reranker，provider=local）缺失时先确认再下载。

        检查本身只读文件系统（毫秒级），在 UI 线程执行；确有缺失先弹**处置方式
        确认**：自动下载补全（模态进度对话框，下载在 QThread 里跑）或用户自行
        下载并指定模型（不启动自动下载，继续启动流程）。选择自动下载后，下载
        完成前对话框不可关闭——用户要么等下载完成，要么「取消并退出」。检查器
        自身异常不拦截启动：让后续模型加载给出明确报错（避免下载器 bug 变成
        无法启动的软锁）。
        """
        if not getattr(self.config, "model_auto_download", True):
            return
        from ..local import model_downloader as _md
        try:
            missing = _md.check_missing_models(self.config)
        except Exception as e:
            logger.warning("默认模型完整性检查失败（跳过自动下载）: %s", e)
            return
        if not missing:
            return
        logger.info("检测到缺失的默认本地模型: %s",
                    [t.repo_name for t in missing])
        if not self._confirm_model_download(missing):
            # 用户选择「自行下载并指定」：不启动自动下载，继续初始化——
            # 用户手动把模型放到 models/（或在配置窗口指定各阶段模型）后可用。
            logger.info("用户选择自行下载并指定模型，跳过自动下载")
            return
        dlg = ModelDownloadDialog(self.config, missing, parent=self)
        dlg.exec()

    def _confirm_model_download(self, missing: list) -> bool:
        """缺失模型处置方式确认：True=自动下载补全；False=用户自行下载并指定。

        确认框给出两种方式的具体含义（镜像源 / 断点续传 / 手动放置位置），
        由用户显式选择，杜绝未经同意的联网下载。
        """
        names = "\n".join(f"  • {t.display_name}：{t.repo_name}"
                          for t in missing)
        base = (getattr(self.config, "hf_mirror_base_url", "")
                or "https://hf-mirror.com")
        ns = (getattr(self.config, "hf_model_namespace", "") or "arlenecc")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("缺少默认本地模型")
        box.setText(
            "检测到以下默认本地模型尚未就绪：\n"
            f"{names}\n\n"
            "请选择处理方式：\n"
            f"  • 自动下载补全 —— 从 {base}（{ns}/<模型名>）拉取运行所需文件，\n"
            "    支持断点续传，下载完成前软件不可用；\n"
            "  • 自行下载并指定 —— 不自动下载；你手动下载模型放到 models/ 目录\n"
            "    （或在配置窗口为各阶段指定要用的模型），之后正常使用。")
        auto_btn = box.addButton("自动下载补全",
                                 QMessageBox.ButtonRole.AcceptRole)
        box.addButton("自行下载并指定", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(auto_btn)
        box.exec()
        return box.clickedButton() is auto_btn

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)

        # ---- Body: chat column (left) + plan/thinking column (right) ----
        # 配置 / 日志入口并入对话区上方的标题行（见 _build_chat_panel）：原先单独
        # 一条顶部工具条在去掉标题文本后左侧只剩空条，是多余的视觉噪音。
        body_split = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(body_split, 1)
        body_split.addWidget(self._build_chat_panel())
        body_split.addWidget(self._build_side_panel())
        body_split.setStretchFactor(0, 4)
        body_split.setStretchFactor(1, 1)
        body_split.setSizes([1000, 300])

        # 配置面板与日志面板都不进入主布局：各自托管在一个隐藏宿主里，打开对应
        # 窗口时挂进对话框，关闭时移回宿主 —— 控件对象常驻，主窗口各处引用无需
        # 感知父窗口变化。
        self._config_host = QWidget(self)
        host_lay = QVBoxLayout(self._config_host)
        host_lay.setContentsMargins(0, 0, 0, 0)
        self._config_panel = self._build_config_panel()
        host_lay.addWidget(self._config_panel)
        # RAG MCP 服务生命周期（2025 streamable-HTTP）：默认关闭；若配置启用则随应用自启。
        self._rag_mcp_service = RagMcpService()
        if getattr(self.config, "rag_mcp_enabled", False):
            try:
                self._rag_mcp_service.start(
                    scope=getattr(self.config, "rag_mcp_scope", "localhost"),
                    port=getattr(self.config, "rag_mcp_port", 8080))
            except Exception as e:  # noqa: BLE001
                logger.warning("RAG MCP 服务自启失败: %s", e)
            self._refresh_rag_mcp_status()
        # 宿主仅是面板在「对话框 ↔ 主窗口」间 reparent 的中间容器，本身不进任何布局，
        # 必须隐藏——否则会作为浮动控件出现在主窗口 (0,0) 左上角（盖住对话区）。
        self._config_host.hide()
        self._config_dialog: Optional[ConfigDialog] = None
        # OCR 识别测试窗口（配置面板「识别测试」打开）：控件由对话框自己持有，
        # 关闭即销毁，这里只保存引用以便重复打开时复用同一个实例。
        self._ocr_test_dialog: Optional[OcrTestDialog] = None
        # 文件转 Markdown 转换工具窗口（配置面板「转换工具」打开）。
        self._convert_tool_dialog = None

        self._log_host = QWidget(self)
        log_host_lay = QVBoxLayout(self._log_host)
        log_host_lay.setContentsMargins(0, 0, 0, 0)
        self._log_panel = self._build_log_panel()
        log_host_lay.addWidget(self._log_panel)
        self._log_host.hide()
        self._log_window: Optional[LogWindow] = None

        # Status bar with progress
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.progress = QProgressBar()
        self.progress.setFixedWidth(220)
        self.progress.setRange(0, 0)  # indeterminate off by default
        self.progress.setRange(0, 1)
        self.status.addPermanentWidget(QLabel(""))
        self.status.addPermanentWidget(self.progress)
        self.status_label = QLabel("就绪")
        self.status.addWidget(self.status_label)

    def _on_open_config(self) -> None:
        """右上角「⚙ 配置」：打开独立配置窗口。

        不做「打开时刷新」：控件里的值本来就是上次「应用配置」后的生效值
        （``__init__`` / ``_gather_config_from_widgets`` 都会同步），再刷一次
        只会把用户改到一半、还没点应用的编辑冲掉。
        """
        if self._config_dialog is None:
            self._config_dialog = ConfigDialog(self._config_panel, self)
        else:
            # 上一次关闭时面板已移回宿主，这里重新挂进对话框。
            self._config_dialog.attach(self._config_panel)
        self._config_dialog.show()
        self._config_dialog.raise_()
        self._config_dialog.activateWindow()

    def _on_open_log(self) -> None:
        """右上角「日志」：打开独立日志窗口（原右栏日志面板迁入）。

        与配置窗口同理不做「打开时刷新」：日志在窗口关闭期间持续写入面板，
        重新打开看到的就是完整历史。
        """
        if self._log_window is None:
            self._log_window = LogWindow(self._log_panel, self)
        else:
            # 上一次关闭时面板已移回宿主，这里重新挂进窗口。
            self._log_window.attach(self._log_panel)
        self._log_window.show()
        self._log_window.raise_()
        self._log_window.activateWindow()

    def _on_save_ocr_settings(self) -> None:
        """保存自定义 OCR 设置：落盘 + 注入 RAG 层 + 刷新测试窗口下拉。

        只动 OCR 这一段（不触发整个 RAG 重建）。下拉第四项「自定义OCR」的名字
        取自保存路径，所以保存后立刻在识别测试窗口看到该模型。
        """
        engine = self.ocr_impl_combo.currentText().strip() or "mlx-vlm"
        path = self.ocr_path_edit.text().strip()
        mmproj = self.ocr_mmproj_edit.text().strip()
        tokenizer = self.ocr_tokenizer_edit.text().strip()
        self.config.rag_ocr_engine = engine
        self.config.rag_ocr_model_path = path
        self.config.rag_ocr_mmproj_path = mmproj
        self.config.rag_ocr_tokenizer_path = tokenizer
        name = getattr(self.config, "rag_ocr_model_name",
                      "OvisOCR2-0.8B-MLX-4bit")
        self._gather_partitions()   # 防止陈旧 rag_partitions 覆盖新增分区行
        if not self._save_config_or_warn():
            return
        try:
            from agent.rag import engine as _rag_engine_mod
            _rag_engine_mod.set_ovis_model_config(
                engine, name, path, mmproj, tokenizer)
        except Exception as e:  # pragma: no cover - 注入失败不阻塞
            logger.debug("注入 OCR 模型配置失败（忽略）: %s", e)
        dlg = getattr(self, "_ocr_test_dialog", None)
        if dlg is not None:
            dlg.refresh_engine_items()
        QMessageBox.information(
            self, "已保存",
            "自定义 OCR 设置已保存。识别测试下拉框已更新，可立即用它识别。")

    def _on_open_ocr_test(self) -> None:
        """配置面板「识别测试」：打开 OCR 识别测试窗口。

        打开前先把面板里**当前填写**的 OCR 模型设置（后端 / 路径 / mmproj /
        tokenizer）注入 RAG 层——用户填完路径就想立刻试效果，不该被要求先点
        「应用配置」。配置确实变了会触发 release_model()，旧权重先卸掉，测试
        用的必定是新配置。
        """
        try:
            from agent.rag import engine as _rag_engine_mod
            _rag_engine_mod.set_ovis_model_config(
                self.ocr_impl_combo.currentText().strip() or "mlx-vlm",
                getattr(self.config, "rag_ocr_model_name",
                        "OvisOCR2-0.8B-MLX-4bit"),
                self.ocr_path_edit.text().strip(),
                self.ocr_mmproj_edit.text().strip(),
                self.ocr_tokenizer_edit.text().strip(),
            )
        except Exception as e:  # pragma: no cover - 注入失败不阻塞开窗
            logger.debug("OCR 测试：注入模型配置失败（忽略）: %s", e)
        if self._ocr_test_dialog is None:
            self._ocr_test_dialog = OcrTestDialog(self.config, self)
        self._ocr_test_dialog.show()
        self._ocr_test_dialog.raise_()
        self._ocr_test_dialog.activateWindow()

    def _on_open_convert_tool(self) -> None:
        """配置面板「转换工具」：打开「文件转 Markdown」独立窗口。

        转换窗口在「开始转换」时会调用 :meth:`sync_rag_config_to_rag_layer`
        自动采用当前面板里的 PDF 引擎 / OCR 模型等设置，所以这里无需提前注入，
        只负责创建 / 置顶窗口。
        """
        if getattr(self, "_convert_tool_dialog", None) is None:
            self._convert_tool_dialog = ConvertToolDialog(self, self)
        self._convert_tool_dialog.show()
        self._convert_tool_dialog.raise_()
        self._convert_tool_dialog.activateWindow()

    def sync_rag_config_to_rag_layer(self) -> None:
        """把面板当前控件值写入 config 并重新注入 RAG 解析层全局（不重建 Agent）。

        转换工具「开始转换」时调用：用户可能改了 PDF 引擎 / OCR 模型等却还没点
        「应用配置」，这里把最新面板值落进 config 对象并重新注入 ``rag`` 层的
        模块级全局（set_pdf_engine / set_ovis_model_config / set_ocr_config /
        set_ocr_scale_config），确保转换过程与「应用配置」后完全一致。与
        ``_rebuild_agent`` 内的同款注入一致，但不触发 Agent 重建（解析链路与
        LLM Agent 互不依赖）。
        """
        self._gather_config_from_widgets()
        try:
            from agent.rag import engine as _rag_engine_mod
            _rag_engine_mod.set_pdf_engine(
                getattr(self.config, "rag_pdf_engine", "docling"))
            _rag_engine_mod.set_ovis_model_config(
                getattr(self.config, "rag_ocr_engine", "mlx-vlm"),
                getattr(self.config, "rag_ocr_model_name",
                        "OvisOCR2-0.8B-MLX-4bit"),
                getattr(self.config, "rag_ocr_model_path", ""),
                getattr(self.config, "rag_ocr_mmproj_path", ""),
                getattr(self.config, "rag_ocr_tokenizer_path", ""),
            )
            from agent.rag import parsers as _rag_parsers
            _rag_parsers.set_ocr_config(self.config)
            from agent.rag.docling_parser import set_docling_pool_size
            set_docling_pool_size(getattr(self.config, "rag_docling_pool_size", 1))
            from agent.rag.docling_parser import set_ocr_scale_config
            set_ocr_scale_config(
                base=getattr(self.config, "rag_ocr_scale_base", 2.0),
                dynamic=getattr(self.config, "rag_ocr_scale_dynamic", False),
                table=getattr(self.config, "rag_ocr_scale_table", 2.5),
                vision_level=getattr(self.config, "rag_ocr_vision_level", "accurate"),
            )
        except Exception as e:  # pragma: no cover - 注入失败不阻塞转换
            logger.debug("转换工具：RAG 配置注入失败（忽略）: %s", e)

    def _build_config_panel(self) -> QWidget:
        """配置窗口内容：两大区 —— Agent 模型配置 / 知识同步配置。"""
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(10)

        def _combo(items, min_w=None):
            c = QComboBox()
            c.addItems(items)
            if min_w:
                c.setMinimumWidth(min_w)
            return c

        def _path(placeholder="", min_w=200):
            e = QLineEdit(placeholderText=placeholder)
            if min_w:
                e.setMinimumWidth(min_w)
            return e

        def _num(text, width=56):
            e = QLineEdit(text)
            e.setFixedWidth(width)
            return e

        def _pick_btn(edit, combo=None):
            b = QPushButton("选择")
            b.setFixedWidth(56)
            b.setToolTip("选择本地模型：GGUF/ONNX 选权重文件，MLX/fastembed 选目录")
            b.clicked.connect(lambda: self._pick_model_path(edit, combo))
            return b

        def _pick_dir_btn(edit):
            b = QPushButton("选择")
            b.setFixedWidth(56)
            b.setToolTip("选择目录（tokenizer 等所在目录）")
            b.clicked.connect(lambda: self._pick_dir_path(edit))
            return b

        def _params_widget(mt, temp, tp, mp, tk, rp, thinking, *extras):
            w = QWidget()
            row = QHBoxLayout(w)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            row.addWidget(QLabel("context")); row.addWidget(mt)
            row.addWidget(QLabel("Temp"));     row.addWidget(temp)
            row.addWidget(QLabel("top_p"));    row.addWidget(tp)
            row.addWidget(QLabel("min_p"));    row.addWidget(mp)
            row.addWidget(QLabel("top_k"));    row.addWidget(tk)
            row.addWidget(QLabel("repeat-penalty")); row.addWidget(rp)
            row.addWidget(thinking)
            for ex in extras:
                if ex is not None:
                    row.addWidget(ex)
            return w

        # ==================================================================
        # 区一：Agent 模型配置（主模型 + 辅助模型）
        # ==================================================================
        agent_box = QGroupBox("Agent 模型配置")
        alay = QVBoxLayout(agent_box)
        alay.setContentsMargins(10, 8, 10, 8)
        alay.setSpacing(8)

        # ---- 主模型：模式切换（本地模式 / OpenAI 兼容接口）----
        mode_row = QHBoxLayout(); mode_row.setSpacing(8)
        mode_row.addWidget(QLabel("主模型"))
        mode_row.addSpacing(8)
        mode_row.addWidget(QLabel("模式:"))
        self.main_mode_combo = _combo(["本地模式", "OpenAI兼容接口"])
        mode_row.addWidget(self.main_mode_combo)
        mode_row.addStretch(1)
        alay.addLayout(mode_row)

        # 主模型 - 本地模式 row1：模型类型 + 本地路径 + 选择
        self.main_type_combo = _combo(["MLX-LM", "MLX-VLM", "ONNX", "GGUF"], 110)
        self.local_llm_model_edit = _path("留空=默认 qwen3.5-4b-agentic-coder-v4-4bit-mlx")
        self.main_local_row1_w = QWidget()
        r = QHBoxLayout(self.main_local_row1_w); r.setContentsMargins(0, 0, 0, 0); r.setSpacing(8)
        r.addWidget(QLabel("模型类型")); r.addWidget(self.main_type_combo)
        r.addWidget(QLabel("本地路径")); r.addWidget(self.local_llm_model_edit, 1)
        r.addWidget(_pick_btn(self.local_llm_model_edit, self.main_type_combo))
        alay.addWidget(self.main_local_row1_w)

        # 主模型 - 第二路径（gguf→mmproj 视觉塔 / onnx→tokenizer 目录），按类型显隐
        self.main_second_label = QLabel("mmproj 路径")
        self.main_mmproj_edit = _path("mmproj 视觉塔路径（可选，多模态才需要）")
        self.main_mmproj_pick = _pick_btn(self.main_mmproj_edit, self.main_type_combo)
        self.main_tokenizer_edit = _path("tokenizer 路径（可选）")
        self.main_tokenizer_pick = _pick_dir_btn(self.main_tokenizer_edit)
        self.main_second_w = QWidget()
        r = QHBoxLayout(self.main_second_w); r.setContentsMargins(0, 0, 0, 0); r.setSpacing(8)
        r.addWidget(self.main_second_label)
        r.addWidget(self.main_mmproj_edit, 1); r.addWidget(self.main_mmproj_pick)
        r.addWidget(self.main_tokenizer_edit, 1); r.addWidget(self.main_tokenizer_pick)
        alay.addWidget(self.main_second_w)
        self.main_type_combo.currentTextChanged.connect(
            lambda _: self._sync_second_path(
                self.main_second_w, self.main_type_combo, self.main_second_label,
                self.main_mmproj_edit, self.main_mmproj_pick,
                self.main_tokenizer_edit, self.main_tokenizer_pick))

        # 主模型 - OpenAI 模式 row1：Base URL + API Key + 模型 + 获取模型
        self.base_url_edit = QLineEdit(placeholderText="https://api.openai.com/v1")
        self.api_key_edit = QLineEdit(placeholderText="sk-...", echoMode=QLineEdit.EchoMode.Password)
        self.model_combo = QComboBox(editable=True); self.model_combo.setMinimumWidth(180)
        self.fetch_btn = QPushButton("获取模型")
        self.main_openai_row1_w = QWidget()
        r = QHBoxLayout(self.main_openai_row1_w); r.setContentsMargins(0, 0, 0, 0); r.setSpacing(8)
        r.addWidget(QLabel("Base URL")); r.addWidget(self.base_url_edit, 3)
        r.addWidget(QLabel("API Key")); r.addWidget(self.api_key_edit, 2)
        r.addWidget(QLabel("模型")); r.addWidget(self.model_combo, 2)
        r.addWidget(self.fetch_btn)
        alay.addWidget(self.main_openai_row1_w)

        # 主模型 - 参数行（两模式共用）+ 动作按钮（本地: 加载/卸载；API: 应用配置）
        self.max_tokens_edit = _num("32768", 80)
        self.temp_edit = _num("0.7")
        self.top_p_edit = _num("0.95")
        self.min_p_edit = _num("0.05")
        self.top_k_edit = _num("20")
        self.repeat_penalty_edit = _num("1.0")
        self.thinking_check = QCheckBox("思考模式")
        self.thinking_check.setToolTip(
            "启用 Qwen3 系思考模式（enable_thinking）。关闭后模型跳过思考直接作答，"
            "首字延迟显著降低，但复杂任务的推理质量可能下降。")
        self.kv_reuse_check = QCheckBox("跨轮复用")
        self.kv_reuse_check.setToolTip(
            "跨轮 KV / 前缀复用：系统提示与历史不变的部分直接复用上一轮算好的 KV，"
            "多轮对话首字延迟显著下降（MLX 与 GGUF 后端都生效）。\n"
            "关闭后每轮整体重建（全量预填充，最慢但最保守）——用于排查前缀错位导致"
            "的罕见乱码，或在上下文/显存极紧张时以时间换空间。")
        self.kv_quant_check = QCheckBox("KV量化")
        self.kv_quant_check.setToolTip(
            "KV cache INT8 量化（省显存，质量近乎无损）：同等上下文长度下 KV 显存约"
            "减半。MLX 按层处理——标准 KV 层量化，线性注意力层的 ArraysCache 原样"
            "保留（Qwen3.5 等混合模型的全注意力层同样会量化）；GGUF 通过 "
            "llama.cpp 的 type_k/type_v=q8_0 生效。主模型与辅助模型都启用。")
        self.flash_attn_check = QCheckBox("FA")
        self.flash_attn_check.setToolTip(
            "Flash attention（融合注意力），默认启用：长上下文与显存受限设备收益明显，"
            "GGUF 上 Metal compute buffer 约省 19%。\n"
            "GGUF 通过 llama.cpp 的 flash_attn=True 生效；某些构建/量化组合不支持时"
            "会自动逐级降级（关闭 FA 或 KV 量化），不会导致加载失败。\n"
            "MLX 由 mlx-lm 原生使用 mx.fast.scaled_dot_product_attention（即融合"
            "注意力），没有独立开关，此选项对 MLX 不产生影响。")
        self.main_params_w = QWidget()
        r = QHBoxLayout(self.main_params_w); r.setContentsMargins(0, 0, 0, 0); r.setSpacing(6)
        r.addWidget(_params_widget(self.max_tokens_edit, self.temp_edit, self.top_p_edit,
                                   self.min_p_edit, self.top_k_edit, self.repeat_penalty_edit,
                                   self.thinking_check,
                                   self.kv_reuse_check, self.kv_quant_check,
                                   self.flash_attn_check))
        r.addStretch(1)
        self.load_main_btn = QPushButton("加载模型")
        self.load_main_btn.setStyleSheet("font-weight:600;")
        self.unload_main_btn = QPushButton("卸载")
        self.connect_btn = QPushButton("应用配置")
        self.connect_btn.setStyleSheet("font-weight:600;")
        r.addWidget(self.load_main_btn); r.addWidget(self.unload_main_btn); r.addWidget(self.connect_btn)
        alay.addWidget(self.main_params_w)

        # ---- 辅助模型（本地专用）----
        aux_head = QHBoxLayout(); aux_head.setSpacing(8)
        aux_head.addWidget(QLabel("辅助模型（本地专用，用于事实抽取等轻量子任务）"))
        aux_head.addStretch(1)
        # 启用开关：默认不启用。关闭时应用启动不自动加载、知识库同步结束后
        # 不自动重载（开始/停止同步链路都会检查此选择）；「加载模型」按钮
        # 仍可手动临时加载。
        self.aux_enabled_check = QCheckBox("启用")
        self.aux_enabled_check.setChecked(False)
        self.aux_enabled_check.setToolTip(
            "启用后才会自动加载辅助模型（事实抽取 / RAG 检索结果归纳 / 投机解码草稿）。\n"
            "关闭时：应用启动不自动加载，知识库同步结束后也不会自动重载；\n"
            "「加载模型」按钮仍可手动临时加载。")
        aux_head.addWidget(self.aux_enabled_check)
        alay.addLayout(aux_head)
        self.aux_type_combo = _combo(["MLX-LM", "MLX-VLM", "ONNX", "GGUF"], 110)
        self.aux_local_llm_model_edit = _path("留空=默认 Qwen3.5-2B-MLX-4bit")
        r = QHBoxLayout(); r.setSpacing(8)
        r.addWidget(QLabel("模型类型")); r.addWidget(self.aux_type_combo)
        r.addWidget(QLabel("本地路径")); r.addWidget(self.aux_local_llm_model_edit, 1)
        r.addWidget(_pick_btn(self.aux_local_llm_model_edit, self.aux_type_combo))
        alay.addLayout(r)
        # 辅助模型 - 第二路径（gguf→mmproj / onnx→tokenizer），按类型显隐
        self.aux_second_label = QLabel("mmproj 路径")
        self.aux_mmproj_edit = _path("mmproj 视觉塔路径（可选，多模态才需要）")
        self.aux_mmproj_pick = _pick_btn(self.aux_mmproj_edit, self.aux_type_combo)
        self.aux_tokenizer_edit = _path("tokenizer 路径（可选）")
        self.aux_tokenizer_pick = _pick_dir_btn(self.aux_tokenizer_edit)
        self.aux_second_w = QWidget()
        r = QHBoxLayout(self.aux_second_w); r.setContentsMargins(0, 0, 0, 0); r.setSpacing(8)
        r.addWidget(self.aux_second_label)
        r.addWidget(self.aux_mmproj_edit, 1); r.addWidget(self.aux_mmproj_pick)
        r.addWidget(self.aux_tokenizer_edit, 1); r.addWidget(self.aux_tokenizer_pick)
        alay.addWidget(self.aux_second_w)
        self.aux_type_combo.currentTextChanged.connect(
            lambda _: self._sync_second_path(
                self.aux_second_w, self.aux_type_combo, self.aux_second_label,
                self.aux_mmproj_edit, self.aux_mmproj_pick,
                self.aux_tokenizer_edit, self.aux_tokenizer_pick))
        self.aux_max_tokens_edit = _num("8192", 80)
        self.aux_temp_edit = _num("0.3")
        self.aux_top_p_edit = _num("0.95")
        self.aux_min_p_edit = _num("0.05")
        self.aux_top_k_edit = _num("20")
        self.aux_repeat_penalty_edit = _num("1.1")
        self.aux_thinking_check = QCheckBox("思考模式")
        self.aux_thinking_check.setToolTip(self.thinking_check.toolTip())
        # 辅助模型同样暴露 KV 复用 / KV INT8 量化开关（与主模型同款）。
        self.aux_kv_reuse_check = QCheckBox("跨轮复用")
        self.aux_kv_reuse_check.setToolTip(self.kv_reuse_check.toolTip())
        self.aux_kv_quant_check = QCheckBox("KV量化")
        self.aux_kv_quant_check.setToolTip(self.kv_quant_check.toolTip())
        self.aux_flash_attn_check = QCheckBox("FA")
        self.aux_flash_attn_check.setToolTip(self.flash_attn_check.toolTip())
        r = QHBoxLayout(); r.setSpacing(6)
        r.addWidget(_params_widget(self.aux_max_tokens_edit, self.aux_temp_edit, self.aux_top_p_edit,
                                   self.aux_min_p_edit, self.aux_top_k_edit, self.aux_repeat_penalty_edit,
                                   self.aux_thinking_check,
                                   self.aux_kv_reuse_check, self.aux_kv_quant_check,
                                   self.aux_flash_attn_check))
        r.addStretch(1)
        self.load_aux_btn = QPushButton("加载模型")
        self.load_aux_btn.setStyleSheet("font-weight:600;")
        self.unload_aux_btn = QPushButton("卸载")
        r.addWidget(self.load_aux_btn); r.addWidget(self.unload_aux_btn)
        alay.addLayout(r)

        lay.addWidget(agent_box)

        # ==================================================================
        # 区一·五：工作目录配置区（从知识同步配置区移入）
        # ==================================================================
        ws_box = QGroupBox("工作目录配置区")
        wslay = QVBoxLayout(ws_box)
        wslay.setContentsMargins(10, 8, 10, 8)
        wslay.setSpacing(8)

        # row1: 工作目录 + 多知识分区行（按钮连接见 _wire_signals，勿在此重复连接）
        self.workspace_edit = QLineEdit()
        self.workspace_btn = QPushButton("…"); self.workspace_btn.setFixedWidth(28)
        r = QHBoxLayout(); r.setSpacing(8)
        r.addWidget(QLabel("工作目录")); r.addWidget(self.workspace_edit, 1); r.addWidget(self.workspace_btn)
        wslay.addLayout(r)

        # 全局知识库操作行：每个分区行自带单库操作，这里统一提供「所有库」
        # 语义。去掉了原「应用配置」（行内「应用」+ 配置窗口底部已有入口）。
        # 控件属性名保留（大量状态/信号代码引用），仅改文案与语义。
        self.sync_knowledge_btn = QPushButton("同步所有")
        self.sync_knowledge_btn.setToolTip(
            "同步所有启用的知识分区（解析→切片→入库→向量回填）\n"
            "左键：增量同步（只处理新增/修改的文件）\n"
            "右键：强制全量重新处理"
        )
        self.sync_knowledge_btn.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)
        self._force_sync_action = self.sync_knowledge_btn.addAction("强制全量重新处理")
        self._force_sync_action.triggered.connect(lambda: self._on_sync_knowledge(force=True))

        self.stop_sync_btn = QPushButton("停止所有")
        self.stop_sync_btn.setEnabled(False)
        self.stop_sync_btn.setToolTip("停止当前正在进行的知识同步任务（所有库）")
        self.stop_sync_btn.clicked.connect(self._on_stop_sync)

        self.dedup_vectors_btn = QPushButton("所有库去重")
        self.dedup_vectors_btn.setToolTip(
            "扫描所有启用分区的向量库，清理内容完全相同的重复向量\n"
            "（每组只保留最早入库的一份，降低检索噪声）"
        )
        self.dedup_vectors_btn.clicked.connect(self._on_dedup_vectors)

        r = QHBoxLayout(); r.setSpacing(8); r.setContentsMargins(0, 0, 0, 0)
        r.addStretch(1)
        r.addWidget(self.sync_knowledge_btn)
        r.addWidget(self.stop_sync_btn)
        r.addWidget(self.dedup_vectors_btn)
        wslay.addLayout(r)

        # 兼容镜像：旧代码 7 处读取 knowledge_base_edit（同步/去重/outline 的
        # kb 路径）。真实 UI 是分区行，此隐藏控件由分区序列化回写（= 默认分区
        # 源目录），保证既有读取点零改动。
        self.knowledge_base_edit = QLineEdit()
        self.knowledge_base_edit.setVisible(False)
        self.knowledge_base_btn = QPushButton("…"); self.knowledge_base_btn.setFixedWidth(28)
        self.knowledge_base_btn.setVisible(False)

        # 多知识分区行：每行 = [启用框][设为默认][知识库名][源目录][…][同步]
        self._partitions_lay = QVBoxLayout()
        self._partitions_lay.setContentsMargins(0, 0, 0, 0)
        self._partitions_lay.setSpacing(6)
        wslay.addLayout(self._partitions_lay)
        self._partition_rows: List[Dict[str, Any]] = []

        # 「添加新知识库」：复制最后一行配置块生成新行（名称留空待用户填写）
        self.add_partition_btn = QPushButton("添加新知识库")
        self.add_partition_btn.setToolTip(
            "新增一个知识分区：每分区指向一个源目录，数据存储相互独立，\n"
            "可单独同步；检索时由决策模型按领域名路由到相关分区联合检索。")
        self.add_partition_btn.clicked.connect(self._on_add_partition_row)

        lay.addWidget(ws_box)

        # ==================================================================
        # 区二：RAG模式配置（三选一：向量检索 / 极速检索 / 决策判定）
        # ==================================================================
        kb_box = QGroupBox("RAG模式配置")
        klay = QVBoxLayout(kb_box)
        klay.setContentsMargins(10, 8, 10, 8)
        klay.setSpacing(8)

        # row0: 检索模式下拉（默认向量检索模式）
        r = QHBoxLayout(); r.setSpacing(8)
        r.addWidget(QLabel("检索模式"))
        r.addSpacing(8)
        self.rag_mode_combo = _combo(
            ["向量检索模式", "极速检索模式", "决策判定模式", "wiki模式"], 150)
        self.rag_mode_combo.setCurrentText(_RAG_MODE_VALUE_TO_DISPLAY.get(
            str(getattr(self.config, "rag_mode", "vector") or "vector"),
            "向量检索模式"))
        self.rag_mode_combo.setToolTip(
            "RAG 检索召回路径四选一：\n"
            "· 向量检索模式（默认）：Embedding 向量 + BM25 混合召回 + Reranker 精排；\n"
            "· 极速检索模式：固定使用检索阅读模式（ColBERT 长文档旁路），\n"
            "  大库显著更快；选中即启用，无需额外开关；\n"
            "· 决策判定模式：BM25 粗筛 → 字符级 BM25 选核心句 → 本地决策模型逐片\n"
            "  判定相关性，返回 TopN 相关切片（不走向量检索与 Reranker）。\n"
            "· wiki模式：把知识库整理成 Markdown 词条（<workspace>/wiki/），\n"
            "  以 SQLite FTS5 BM25 加权检索，命中后返回词条 Markdown 原文。\n"
            "切换模式后点「应用配置」生效；极速模式自动开启阅读模式，\n"
            "向量/决策/wiki 模式自动关闭阅读模式。")
        r.addWidget(self.rag_mode_combo)
        r.addStretch(1)
        klay.addLayout(r)

        # 向量检索模式组：Embedding 行 + Reranker 行（原样保留）。
        self.rag_vector_w = QWidget()
        vlay = QVBoxLayout(self.rag_vector_w)
        vlay.setContentsMargins(0, 0, 0, 0)
        vlay.setSpacing(8)

        # 知识同步动作行（应用配置 / 开始同步 / 停止同步 / 向量去重）已移入
        # 「工作目录配置区」，见区一·五；按钮的 clicked 连接仍在 _wire_signals
        # 与创建处，控件属性引用不变。

        # PDF 解析引擎 + 自定义 OCR 配置行已整体移入「高级配置区」。

        # row2: Embedding（实现下拉 + 模型名 + 本地路径选择 + 同步知识）
        self.embedding_impl_combo = _combo(["fastembed", "mlx", "onnx", "gguf"], 110)
        self.embedding_model_name_edit = _path("模型名（fastembed 模型 id）", 200)
        self.embedding_path_edit = _path("本地路径（mlx/onnx/gguf 时选用）", 160)
        r = QHBoxLayout(); r.setSpacing(8)
        r.addWidget(QLabel("Embedding")); r.addWidget(self.embedding_impl_combo)
        r.addWidget(self.embedding_model_name_edit, 2)
        r.addWidget(self.embedding_path_edit, 2); r.addWidget(_pick_btn(self.embedding_path_edit, self.embedding_impl_combo))
        # 模型名只在 fastembed（网络模型 id）模式有意义；本地模式由「路径」决定
        # 模型，显示一个用不到又允许编辑的字段只会制造拼写错误（实测用户把
        # reranker 名写成 -mx-fp8，加载直接失败）。按实现下拉显隐。
        self.embedding_impl_combo.currentTextChanged.connect(
            lambda _t: self._sync_impl_fields(self.embedding_impl_combo,
                                              self.embedding_model_name_edit,
                                              self.embedding_path_edit))
        # 切片参数（语义切片开关 + 大小 / 重叠，单位 token）：与 Embedding 同处切片
        # 链路，故置于 Embedding 行内——模型目录选择框后、向量去重前。切片大小 /
        # 重叠同步到所有分片环节（递归 / 语义 / 混合分片 + 预算收口）；关闭语义
        # 切片时直接按字数递归切分，不加载任何嵌入模型。
        self.semantic_chunk_chk = QCheckBox("语义切片")
        self.semantic_chunk_chk.setChecked(
            bool(getattr(self.config, "rag_chunk_semantic", True)))
        self.semantic_chunk_chk.setToolTip(
            "勾选（默认）：按语义边界切分（混合分片 → 语义分片 → 递归分片三级回退，"
            "会使用嵌入模型）。\n取消勾选：不做语义切片，直接按字数（token）递归切分，"
            "确定性、可离线、不加载任何嵌入模型。")
        r.addWidget(self.semantic_chunk_chk)
        r.addSpacing(8)
        r.addWidget(QLabel("切片大小"))
        self.chunk_size_edit = _num(str(getattr(self.config, "rag_chunk_size", 800)), 64)
        self.chunk_size_edit.setToolTip(
            "切片大小（单位：token）。送入 embedding 前的单块预算上限；\n"
            "实际切片 = 正文预算 + 重叠头，均不超过该值。\n"
            "若 embedding 模型上下文窗口较小（如 bge 512），引擎会自动夹紧到窗口上限，"
            "避免嵌入阶段静默截断。")
        r.addWidget(self.chunk_size_edit)
        r.addSpacing(6)
        r.addWidget(QLabel("重叠"))
        self.chunk_overlap_edit = _num(str(getattr(self.config, "rag_chunk_overlap", 50)), 64)
        self.chunk_overlap_edit.setToolTip(
            "相邻分片重叠（单位：token）。用于保持分片边界处的上下文连续性；\n"
            "值过大会浪费嵌入算力，过小会丢失跨边界语义。建议为切片大小的 5%~15%。")
        r.addWidget(self.chunk_overlap_edit)
        r.addSpacing(6)
        self.matryoshka_chk = QCheckBox("Matryoshka")
        self.matryoshka_chk.setChecked(
            bool(getattr(self.config, "rag_matryoshka_enabled", True)))
        self.matryoshka_chk.setToolTip(
            "对支持 Matryoshka（俄罗斯套娃）表示的 embedding 模型\n"
            "（nomic-embed-text-v1.5、jina-embeddings-v3 等）启用维度裁剪：\n"
            "截取前 N 维、**重新 L2 归一化**后量化到 int8 入库/查询。\n"
            "关闭则保留模型原始维度（仍做 int8 量化）。")
        r.addWidget(self.matryoshka_chk)
        r.addSpacing(6)
        r.addWidget(QLabel("裁剪维度"))
        self.embedding_dims_combo = _combo(["128", "256", "512"])
        _dims_init = str(getattr(self.config, "rag_embedding_dims", 256))
        if _dims_init not in ("128", "256", "512"):
            _dims_init = "256"
        self.embedding_dims_combo.setCurrentText(_dims_init)
        self.embedding_dims_combo.setToolTip(
            "Matryoshka 裁剪维度（仅对支持 Matryoshka 的模型生效）：\n"
            "128：最小体积/最快，检索质量最低；\n"
            "256：体积与质量均衡（默认）；\n"
            "512：质量最高，体积最大。\n"
            "设置后自动完成 L2 归一化 + int8 量化，入库与查询同步。\n"
            "改动后旧向量库需清空重建。")
        r.addWidget(self.embedding_dims_combo)
        vlay.addLayout(r)

        # row3: Reranker（实现下拉 + 模型名 + 本地路径选择）——向量检索模式组
        self.reranker_impl_combo = _combo(["fastembed", "mlx", "onnx", "gguf"], 110)
        self.reranker_model_name_edit = _path("模型名（fastembed 模型 id）", 200)
        self.reranker_path_edit = _path("本地路径（mlx/onnx/gguf 时选用）", 160)
        r = QHBoxLayout(); r.setSpacing(8)
        r.addWidget(QLabel("Reranker")); r.addWidget(self.reranker_impl_combo)
        r.addWidget(self.reranker_model_name_edit, 2)
        r.addWidget(self.reranker_path_edit, 2); r.addWidget(_pick_btn(self.reranker_path_edit, self.reranker_impl_combo))
        self.reranker_impl_combo.currentTextChanged.connect(
            lambda _t: self._sync_impl_fields(self.reranker_impl_combo,
                                              self.reranker_model_name_edit,
                                              self.reranker_path_edit))
        # TopN：reranker 重排后最终保留的结果条数（对应 rag_search_top_k，
        # engine.search(top_k=...) → store.search_with_rerank(top_k=...)）。
        # 模型未显式传 top_k 时，rag_search 默认就用这一配置值。
        r.addWidget(QLabel("TopN"))
        self.reranker_topn_edit = _num(
            str(getattr(self.config, "rag_search_top_k", 5)), 56)
        self.reranker_topn_edit.setToolTip(
            "重排序（及最终检索）后保留的结果条数。\n"
            "对应 rag_search_top_k（默认 5）；检索时若未显式指定 top_k 即采用此值。\n"
            "取值 1~10（引擎在检索时会夹紧到该范围）。")
        r.addWidget(self.reranker_topn_edit)
        r.addSpacing(8)
        # 快速粗筛（二值量化两段式）+ 粗筛候选数——从极速检索模式组移回本行末尾。
        self.bin_prefilter_chk = QCheckBox("快速粗筛（二值量化两段式）")
        self.bin_prefilter_chk.setChecked(
            bool(getattr(self.config, "rag_binary_prefilter_enabled", False)))
        self.bin_prefilter_chk.setToolTip(
            "先用查询向量的二进制表示（sign 量化 + 位打包）对全表做 XOR+Popcount\n"
            "汉明距离扫描，极速选出 top 候选，再在候选集内重算余弦相似度 + BM25\n"
            "交给 reranker 精排。大向量库（数十万行+）显著更快。\n"
            "极速检索模式下强制开启；向量检索模式下仍可按此勾选启用。\n"
            "旧向量库首次检索前会自动迁移补二进制列（从已存向量派生，无需重嵌入）。")
        r.addWidget(self.bin_prefilter_chk)
        r.addSpacing(8)
        r.addWidget(QLabel("粗筛候选数"))
        self.bin_prefilter_top_combo = _combo(["100", "200", "500"], 80)
        _bin_top = str(int(getattr(self.config, "rag_binary_prefilter_top", 200) or 200))
        self.bin_prefilter_top_combo.setCurrentText(
            _bin_top if _bin_top in ("100", "200", "500") else "200")
        self.bin_prefilter_top_combo.setToolTip(
            "二值粗筛第一阶段汉明距离保留的候选数（rag_binary_prefilter_top，默认 200）。")
        r.addWidget(self.bin_prefilter_top_combo)
        vlay.addLayout(r)

        # row4: 多库联合检索判定模式开关（仅多知识分区联合检索时生效）
        self.multi_decision_chk_vec = QCheckBox("多库联合检索使用判定模式")
        self.multi_decision_chk_vec.setChecked(
            bool(getattr(self.config, "rag_multi_decision_mode", False)))
        self.multi_decision_chk_vec.setToolTip(
            "多知识分区联合检索（向量检索/极速检索模式）的可选判定链路：\n"
            "· 开启：决策模型先判定去哪些库检索（路由选库）→ 各库粗筛 20 条 →\n"
            "  RRF 融合取前 20 → 决策模型对融合候选再判定一次 → 取前 3 返回；\n"
            "· 关闭（默认）：所有启用库各粗筛 20 条 → RRF 融合取前 20 →\n"
            "  沿用本模式原精排（向量模式 reranker / 极速模式二值量化两段式）→\n"
            "  取前 3 返回。\n"
            "判定模式需要本地决策模型可用；不可用时自动回退融合排序。")
        r4 = QHBoxLayout(); r4.setSpacing(8)
        r4.addWidget(self.multi_decision_chk_vec)
        r4.addStretch(1)
        vlay.addLayout(r4)
        klay.addWidget(self.rag_vector_w)

        # ---- 极速检索模式组：检索阅读模式（ColBERT）子分组 ----
        # 快速粗筛（二值量化两段式）与粗筛候选数已移回向量检索模式的 Reranker 行。
        self.rag_fast_w = QWidget()
        flay = QVBoxLayout(self.rag_fast_w)
        flay.setContentsMargins(0, 0, 0, 0)
        flay.setSpacing(8)
        # 多库联合检索判定模式开关（与向量检索模式组同一配置项，镜像显示）
        self.multi_decision_chk_fast = QCheckBox("多库联合检索使用判定模式")
        self.multi_decision_chk_fast.setChecked(
            bool(getattr(self.config, "rag_multi_decision_mode", False)))
        self.multi_decision_chk_fast.setToolTip(
            self.multi_decision_chk_vec.toolTip())
        # 两个模式组的开关镜像同一配置项：任一变化同步到另一个
        self.multi_decision_chk_fast.toggled.connect(
            self.multi_decision_chk_vec.setChecked)
        self.multi_decision_chk_vec.toggled.connect(
            self.multi_decision_chk_fast.setChecked)
        fr = QHBoxLayout(); fr.setSpacing(8)
        fr.addWidget(self.multi_decision_chk_fast)
        fr.addStretch(1)
        flay.addLayout(fr)
        klay.addWidget(self.rag_fast_w)

        # ---- 决策判定模式组：决策模型 / 粗筛数量 / 核心句 / TopN ----
        self.rag_decision_w = QWidget()
        dlay = QVBoxLayout(self.rag_decision_w)
        dlay.setContentsMargins(0, 0, 0, 0)
        dlay.setSpacing(8)
        # 行1：决策模型（后端下拉 + 模型路径 + 选择）
        self.decision_backend_combo = _combo(
            ["MLX-VLM", "VALEN", "MLX-LM", "GGUF"], 110)
        self.decision_backend_combo.setToolTip(
            "决策模型后端（rag_decision_model_backend）：\n"
            "· MLX-VLM（默认）：PKU-KCL-Meteor-0.8B readout 判定头；\n"
            "  路径指向 Valen 目录（decision_head.*）时自动切换 MixerHead 协议；\n"
            "· VALEN：Valen-Decision MixerHead 协议（block 注意力 + 决策头）；\n"
            "· MLX-LM：生成式判定（输出 0-100 相关性数字）；\n"
            "· GGUF：同上，走 llama.cpp（需 .gguf 权重）。")
        self.decision_backend_combo.setCurrentText(
            _DECISION_BACKEND_TO_DISPLAY.get(
                str(getattr(self.config, "rag_decision_model_backend",
                            "mlx-vlm") or "mlx-vlm"), "MLX-VLM"))
        self.decision_path_edit = _path(
            "留空=自动使用 models/PKU-KCL-Meteor-0.8B-mlx-int4"
            "（VALEN 后端用 models/Valen-Decision-1.5-0.8B-mlx-int4）", 200)
        self.decision_path_edit.setText(
            str(getattr(self.config, "rag_decision_model_path", "") or ""))
        r = QHBoxLayout(); r.setSpacing(8)
        r.addWidget(QLabel("决策模型")); r.addWidget(self.decision_backend_combo)
        r.addWidget(QLabel("模型路径")); r.addWidget(self.decision_path_edit, 1)
        r.addWidget(_pick_btn(self.decision_path_edit, self.decision_backend_combo))
        dlay.addLayout(r)
        # 行2：粗筛数量（BM25 粗筛候选切片数）
        r = QHBoxLayout(); r.setSpacing(8)
        r.addWidget(QLabel("粗筛数量"))
        self.decision_coarse_combo = _combo(["20", "50", "100"], 70)
        self.decision_coarse_combo.setToolTip(
            "决策判定模式第一阶段：对普通向量库切片表做 BM25 全文检索，\n"
            "召回该数量的候选切片（rag_decision_coarse_k，默认 50）。")
        _dcoarse = str(int(getattr(self.config, "rag_decision_coarse_k", 50) or 50))
        self.decision_coarse_combo.setCurrentText(
            _dcoarse if _dcoarse in ("20", "50", "100") else "50")
        r.addWidget(self.decision_coarse_combo)
        r.addSpacing(12)
        # 行2b：使用核心句判定 + 核心句数量
        self.decision_core_chk = QCheckBox("使用核心句判定")
        self.decision_core_chk.setChecked(bool(getattr(
            self.config, "rag_decision_use_core_sentences", True)))
        self.decision_core_chk.setToolTip(
            "开启（默认）：用字符级 BM25（3 字滑窗、K1=1.6、b=0.4）给切片内每个\n"
            "句子打分，取最高分句子代表整片送决策模型——截短输入，判定更快更聚焦。\n"
            "关闭：整片文本直接送判定。")
        r.addWidget(self.decision_core_chk)
        r.addWidget(QLabel("核心句数量"))
        self.decision_core_top_combo = _combo(["3", "5"], 60)
        self.decision_core_top_combo.setToolTip(
            "每片参与判定的核心句数（rag_decision_core_top，默认 3）；\n"
            "核心句按切片内出现顺序拼接。")
        _dcore = str(int(getattr(self.config, "rag_decision_core_top", 3) or 3))
        self.decision_core_top_combo.setCurrentText(
            _dcore if _dcore in ("3", "5") else "3")
        r.addWidget(self.decision_core_top_combo)
        r.addSpacing(12)
        # 判定返回 TopN（并入本行末尾）
        r.addWidget(QLabel("判定返回TopN"))
        self.decision_topn_combo = _combo(["3", "5", "10"], 70)
        self.decision_topn_combo.setToolTip(
            "决策模型判定后返回的相关切片数（rag_decision_top_n，默认 5）。")
        _dtopn = str(int(getattr(self.config, "rag_decision_top_n", 5) or 5))
        self.decision_topn_combo.setCurrentText(
            _dtopn if _dtopn in ("3", "5", "10") else "5")
        r.addWidget(self.decision_topn_combo)
        r.addStretch(1)
        dlay.addLayout(r)
        klay.addWidget(self.rag_decision_w)

        # ---- Wiki 模式组：无额外模型参数，首次检索时按需构建 wiki 索引 ----
        self.rag_wiki_w = QGroupBox("Wiki 模式")
        wlay = QVBoxLayout(self.rag_wiki_w)
        wlay.setContentsMargins(10, 8, 10, 8)
        wlay.setSpacing(6)
        wiki_hint = QLabel(
            "检索路径：知识库 Markdown → Wiki 词条（YAML frontmatter + [[双链]]）"
            " → 质检/组织（重复合并、stub 清理、_index.md / SKILL.md）"
            " → <workspace>/wiki/ → SQLite FTS5 BM25"
            "（title 10 / tags 5 / links 3 / body 1）。\n"
            "构建时运行 10 类 wiki_lint 检查；优先辅助模型，不可用时主模型隔离 KV 兜底。"
            "两阶段生成：先按目录/章节摘要/全书摘要快速出 draft，再后台用全切片"
            "细化 final；双轨检索命中的文档进入热点优先队列，dreaming 空闲时也"
            "按热点优先推进，抽检回补关键事实。"
            "命中后返回词条 Markdown 原文供模型总结。")
        wiki_hint.setWordWrap(True)
        wlay.addWidget(wiki_hint)
        klay.addWidget(self.rag_wiki_w)

        self.rag_mode_combo.currentTextChanged.connect(
            lambda _t: self._sync_rag_mode_controls())
        self._sync_rag_mode_controls()

        lay.addWidget(kb_box)

        # ==================================================================
        # 区三：高级配置（RAG MCP 服务对外暴露，2025 streamable-HTTP）
        # ==================================================================
        adv_box = QGroupBox("高级配置")
        adv_lay = QVBoxLayout(adv_box)
        adv_lay.setContentsMargins(10, 8, 10, 8)
        adv_lay.setSpacing(8)

        # 多级记忆管理常驻提示：默认关闭，避免 L0/L1 每轮占用上下文预算。
        # 关闭只影响 system prompt 注入；记忆工具与磁盘数据仍可用。
        mem_row = QHBoxLayout(); mem_row.setSpacing(8)
        self.memory_system_chk = QCheckBox("启用多级记忆管理（L0/L1 常驻）")
        self.memory_system_chk.setChecked(
            bool(getattr(self.config, "memory_system_enabled", False)))
        self.memory_system_chk.setToolTip(
            "开启后：L0 META-SOP + L1 全局索引常驻 system prompt（约 1~2k token），\n"
            "模型每轮都能直接看到记忆公理、层级索引与写入规则。\n"
            "关闭（默认）：不注入 L0/L1，节省长期上下文占用；\n"
            "update_working_checkpoint 仍正常写 key_info；\n"
            "start_long_term_update 仍可用，并在调用时按需物化 L0 全文、\n"
            "回执自带决策树与写入规则，不依赖 L0/L1 常驻。\n"
            "L2/L3/L4 磁盘数据与后台维护保持原行为。")
        mem_row.addWidget(self.memory_system_chk)
        mem_row.addStretch(1)
        adv_lay.addLayout(mem_row)

        # RSI（递归自我改进）总开关：勾选=启用；取消=off（默认，零开销）。
        # 点「应用配置」重建 Agent 后生效（rsi_mode → RSIManager 初始化）。
        rsi_row = QHBoxLayout(); rsi_row.setSpacing(8)
        self.rsi_enable_chk = QCheckBox("启用RSI")
        self.rsi_enable_chk.setChecked(
            str(getattr(self.config, "rsi_mode", "off") or "off").strip().lower()
            != "off")
        self.rsi_enable_chk.setToolTip(
            "RSI（递归自我改进）：依据执行证据改进 harness（提示词/技能/规则），\n"
            "改进经验沉淀进领域库；采纳写回 harness/ 目录（.bak + git 可回退）。\n"
            "开启：任务失败信号时后台自动改进（受每日限额），也可显式触发；\n"
            "关闭（默认）：不初始化 RSI，零开销。\n"
            "点「应用配置」后生效。")
        rsi_row.addWidget(self.rsi_enable_chk)
        self.rsi_k_spin = QSpinBox()
        self.rsi_k_spin.setRange(1, 3)
        self.rsi_k_spin.setValue(int(getattr(self.config, "rsi_k", 1) or 1))
        self.rsi_k_spin.setToolTip("任务级递归 k：1=单对比步；2/3=多路递归（更贵）")
        rsi_row.addWidget(QLabel("递归 k"))
        rsi_row.addWidget(self.rsi_k_spin)
        # 显式改进入口：manual/on 模式不能只有 API 调用，用户必须能从 UI
        # 对“当前任务”发起一次完整双层递归（后台线程，避免冻结界面）。
        self.rsi_improve_btn = QPushButton("立即优化当前任务")
        self.rsi_improve_btn.setToolTip(
            "以最近一条用户任务为输入，立即跑一轮 RSI 自我改进；\n"
            "耗时可能数分钟，结果会写回 harness/ 并进入变更历史。")
        self.rsi_improve_btn.clicked.connect(self._on_rsi_improve)
        rsi_row.addWidget(self.rsi_improve_btn)
        # 变更历史 / 回滚入口：采纳写回后用户必须能回答「改了什么、为什么、
        # 怎么回退」。历史来自 harness 目录的 git 提交（无 git 时退回 .bak）。
        self.harness_hist_btn = QPushButton("变更历史/回滚")
        self.harness_hist_btn.setToolTip(
            "查看 harness 的采纳记录（提交说明 / 备份），并可一键回滚到上一个版本。\n"
            "回滚只影响 harness/ 目录（提示词、规则、技能），不影响对话历史。")
        self.harness_hist_btn.clicked.connect(self._show_harness_history)
        rsi_row.addWidget(self.harness_hist_btn)
        rsi_row.addStretch(1)
        adv_lay.addLayout(rsi_row)

        # 将 RAG 能力以 MCP 工具形式对外暴露，供其它大模型应用对接使用。
        mcp_row = QHBoxLayout(); mcp_row.setSpacing(8)
        mcp_row.addWidget(QLabel("RAG MCP 服务"))
        mcp_row.addSpacing(8)
        mcp_row.addWidget(QLabel("监听范围:"))
        self.rag_mcp_scope_combo = _combo(["仅限本机", "局域网可用"])
        self.rag_mcp_scope_combo.setCurrentText(
            "局域网可用" if getattr(self.config, "rag_mcp_scope", "localhost") == "lan"
            else "仅限本机")
        mcp_row.addWidget(self.rag_mcp_scope_combo)
        mcp_row.addWidget(QLabel("端口:"))
        self.rag_mcp_port_edit = _num(str(getattr(self.config, "rag_mcp_port", 8080)), width=64)
        mcp_row.addWidget(self.rag_mcp_port_edit)
        mcp_row.addWidget(QLabel("状态:"))
        self.rag_mcp_status_label = QLabel("未启动")
        mcp_row.addWidget(self.rag_mcp_status_label)
        mcp_row.addStretch(1)
        self.rag_mcp_start_btn = QPushButton("启动")
        self.rag_mcp_start_btn.setFixedWidth(56)
        self.rag_mcp_start_btn.clicked.connect(self._on_rag_mcp_start)
        mcp_row.addWidget(self.rag_mcp_start_btn)
        self.rag_mcp_stop_btn = QPushButton("停止")
        self.rag_mcp_stop_btn.setFixedWidth(56)
        self.rag_mcp_stop_btn.clicked.connect(self._on_rag_mcp_stop)
        mcp_row.addWidget(self.rag_mcp_stop_btn)
        adv_lay.addLayout(mcp_row)

        # stdio 接入命令（供其它大模型应用以子进程方式接入，无需端口）
        stdio_row = QHBoxLayout(); stdio_row.setSpacing(8)
        stdio_row.addWidget(QLabel("stdio 接入:"))
        self.rag_mcp_stdio_cmd_edit = QLineEdit(
            "python -m agent.tools.rag_mcp_server --transport stdio")
        self.rag_mcp_stdio_cmd_edit.setReadOnly(True)
        stdio_row.addWidget(self.rag_mcp_stdio_cmd_edit, 1)
        self.rag_mcp_stdio_copy_btn = QPushButton("复制")
        self.rag_mcp_stdio_copy_btn.setFixedWidth(56)
        self.rag_mcp_stdio_copy_btn.clicked.connect(self._on_copy_rag_mcp_stdio)
        stdio_row.addWidget(self.rag_mcp_stdio_copy_btn)
        adv_lay.addLayout(stdio_row)

        # ------------------------------------------------------------------
        # 知识图谱检索（spec 第八/九步）：策略下拉 + 构建按钮 + 状态
        # ------------------------------------------------------------------
        kg_row = QHBoxLayout(); kg_row.setSpacing(8)
        kg_row.addWidget(QLabel("知识图谱融合策略:"))
        self.kg_strategy_combo = _combo(
            ["naive（原文检索）", "local（实体细节）", "global（关系宏观）",
             "hybrid（实体+关系）", "mix（实体+关系+原文）"])
        _kg_map = {"naive": 0, "local": 1, "global": 2, "hybrid": 3, "mix": 4}
        self.kg_strategy_combo.setCurrentIndex(
            _kg_map.get(str(getattr(self.config, "rag_kg_strategy", "naive")), 0))
        self.kg_strategy_combo.setToolTip(
            "检索时使用的策略（spec：五种检索策略）：\n"
            "• naive（默认）：原始实现，只用原文 chunk 向量召回；\n"
            "• local：LLM 抽取低层实体关键词 → 命中实体拉邻边与关联实体（问细节）；\n"
            "• global：抽取高层主题关键词 → 命中关系反查两端实体与度数（跨文档宏观）；\n"
            "• hybrid：实体 + 关系两路；\n"
            "• mix：实体 + 关系 + 原文 chunk 全部。\n"
            "local/global/hybrid/mix 需要「构建知识图谱」完成后才生效；\n"
            "图谱未构建时检索自动回退 naive。")
        kg_row.addWidget(self.kg_strategy_combo)
        kg_row.addSpacing(12)
        # 后台异步填充向量（对向量检索模式与极速检索模式均适用：两者都走
        # 普通向量库 add_streaming(defer_embeddings=...)；仅 ColBERT 阅读模式不走）。
        self.embed_bg_chk = QCheckBox("后台异步填充向量")
        self.embed_bg_chk.setChecked(
            bool(getattr(self.config, "rag_embed_background", True)))
        self.embed_bg_chk.setToolTip(
            "向量检索模式 / 极速检索模式同步时，切片文本先行入库（无向量），\n"
            "同步立即完成：BM25/全文检索立即可用；后台线程分批回填 embedding，\n"
            "向量检索随填充逐步生效，全部填充完毕后完全生效。关闭则回退同步嵌入。\n"
            "（检索阅读模式走 ColBERT 三表，不受此开关影响。）")
        kg_row.addWidget(self.embed_bg_chk)
        kg_row.addStretch(1)
        adv_lay.addLayout(kg_row)
        # 抽取方案 / 构建知识图谱 / 实体消歧 / 状态已并入下一行 kg_limits_row。

        # 单片抽取上限（rag_kg_max_*）：既写入抽取 prompt 的约束，也在入库时
        # 兜底截断。默认 20 实体 / 50 关系 / 描述 100 字。
        kg_limits_row = QHBoxLayout()
        # 行首：三元组抽取方案（构建期 + 检索期关键词抽取共用，可随时切换重建）。
        kg_limits_row.addWidget(QLabel("抽取方案:"))
        self.kg_extractor_combo = _combo(list(_KG_EXTRACTOR_DISPLAY.values()))
        _kg_ext_fwd = {k: i for i, k in enumerate(_KG_EXTRACTOR_DISPLAY)}
        self.kg_extractor_combo.setCurrentIndex(
            _kg_ext_fwd.get(str(getattr(self.config, "rag_kg_extractor", "llm_raw")), 0))
        self.kg_extractor_combo.setToolTip(
            "三元组抽取方案（spec：三种方案可切换）：\n"
            "• LLM 行解析（自实现）：辅助模型输出 entity/relation 行，本地解析；\n"
            "• LLM 结构化（pydantic）：辅助模型输出严格 JSON，pydantic 校验入库；\n"
            "• GLiNER（本地 NER）：不基于 LLM，本地模型抽实体 + 同句共现连边，\n"
            "  无需启用辅助模型（需 pip install gliner，首次使用下载模型权重）。\n"
            "切换方案后需重新「构建知识图谱」才会以新方案重建图谱数据。")
        kg_limits_row.addWidget(self.kg_extractor_combo)
        kg_limits_row.addSpacing(10)
        # 单片上限
        kg_limits_row.addWidget(QLabel("单片上限"))
        kg_limits_row.addSpacing(8)
        self.kg_max_entities_edit = _num(
            str(getattr(self.config, "rag_kg_max_entities", 20)), 48)
        self.kg_max_entities_edit.setToolTip(
            "单个切片最多抽取的实体数（写入 prompt 约束 + 入库兜底截断）。\n"
            "调大可能抽出更多实体，但生成 token 更多、构建更慢。")
        kg_limits_row.addWidget(QLabel("实体"))
        kg_limits_row.addWidget(self.kg_max_entities_edit)
        kg_limits_row.addSpacing(8)
        self.kg_max_relations_edit = _num(
            str(getattr(self.config, "rag_kg_max_relations", 50)), 48)
        self.kg_max_relations_edit.setToolTip(
            "单个切片最多抽取的关系数（写入 prompt 约束 + 入库兜底截断）。")
        kg_limits_row.addWidget(QLabel("关系"))
        kg_limits_row.addWidget(self.kg_max_relations_edit)
        kg_limits_row.addSpacing(8)
        self.kg_max_desc_edit = _num(
            str(getattr(self.config, "rag_kg_max_description_chars", 100)), 56)
        self.kg_max_desc_edit.setToolTip(
            "单条实体/关系描述的最大字数（写入 prompt 约束 + 入库截断）。\n"
            "描述越长信息越全，但每个切片生成的 token 越多、构建越慢。")
        kg_limits_row.addWidget(QLabel("描述字数"))
        kg_limits_row.addWidget(self.kg_max_desc_edit)
        kg_limits_row.addSpacing(10)
        self.kg_glean_chk = QCheckBox("补漏轮")
        self.kg_glean_chk.setChecked(
            bool(getattr(self.config, "rag_kg_glean_enabled", True)))
        self.kg_glean_chk.setToolTip(
            "首轮抽取不完整时（被截断 / 零实体 / 有实体但零关系）带着上一轮\n"
            "结果再抽一次，只取新增或修正项。提升召回，代价是触发时每片\n"
            "多一次 LLM 调用（构建时间增加）。仅对两个 LLM 方案生效。")
        kg_limits_row.addWidget(self.kg_glean_chk)
        kg_limits_row.addSpacing(10)
        # 行尾：构建知识图谱 / 实体消歧 / 状态
        self.kg_build_btn = QPushButton("构建知识图谱")
        self.kg_build_btn.setToolTip(
            "按当前「抽取方案」**清空重建**知识图谱（实体表 + 关系表 + 向量 +\n"
            "内存图快照）：旧图谱数据先清空，可修复切换方案后的残留数据。\n"
            "需要先：① 同步知识库；② LLM 方案需在「辅助模型」启用并加载\n"
            "（不占用主模型；实测建议 ≥4B：0.8B 零产出、2B 超量且关系恒 0；\n"
            "GLiNER 方案不依赖 LLM）。按文档增量构建走 MCP ingest_knowledge。")
        self.kg_build_btn.clicked.connect(self._on_build_kg)
        kg_limits_row.addWidget(self.kg_build_btn)
        # 实体消歧：后期手动触发，对库内现有实体做语义向量消歧（对齐/合并）。
        self.kg_dedup_btn = QPushButton("实体消歧")
        self.kg_dedup_btn.setToolTip(
            "对库内现有实体做语义向量消歧（构建期只做规则消歧，这里补做深层对齐）：\n"
            "复用构建期算好的实体向量（实体名+描述），余弦相似度找出\n"
            "「写法不同但语义同一」的实体（如中英文/全称简称），自动合并实体、\n"
            "改写关系端点并重建图快照。不依赖 LLM/辅助模型。\n"
            "建议「构建知识图谱」完成后运行；可重复执行（幂等续跑）。")
        self.kg_dedup_btn.clicked.connect(self._on_consolidate_kg)
        kg_limits_row.addWidget(self.kg_dedup_btn)
        self.kg_status_label = QLabel("状态: 未构建")
        kg_limits_row.addWidget(self.kg_status_label)
        kg_limits_row.addStretch(1)
        adv_lay.addLayout(kg_limits_row)

        # PDF 解析引擎 + 自定义 OCR 模型（#133 统一引擎回退链）——从 RAG 模式
        # 配置区整体移入高级配置区；控件名 / 信号连接 / 配置读写均不变。
        self.pdf_engine_combo = _combo(["docling", "marker", "OvisOCR"], 110)
        self.pdf_engine_combo.setToolTip(
            "PDF/Office 统一解析引擎（rag_pdf_engine）：\n"
            "· docling（默认）：docling 统一管线，版面/表格良好\n"
            "· marker：marker-pdf 优先（需 pip install marker-pdf；未装静默回退 docling）\n"
            "· OvisOCR：OvisOCR2 VLM 转 Markdown（docling/marker 之外的兜底）"
        )
        # 并发实例：docling 转换器池大小（rag_docling_pool_size）。可选 1-6，默认 1。
        # 控制 docling 解析器同时 convert 几个文件；⚠️ docling 的 MPS 推理非线程安全，
        # 进程内多实例在 16GB 机器上会触发 GPU 重置硬崩——默认 1 最稳，≥32GB 可试 2-6。
        self.parse_concurrency_combo = _combo(["1", "2", "3", "4", "5", "6"], 56)
        self.parse_concurrency_combo.setToolTip(
            "docling 解析器的并发实例数（rag_docling_pool_size）：\n"
            "1 = 单实例串行（最省内存，默认，16GB 机器最稳）；\n"
            "2-6 = 多实例并发解析，吞吐更高但常驻显存/内存同比上升。\n"
            "⚠️ docling 的 MPS 推理非线程安全，进程内多实例在 16GB 机器上\n"
            "可能触发 GPU 重置硬崩；仅 ≥32GB 内存时建议尝试 2 及以上。")
        # OCR并发：RapidOCR 引擎池大小（rag_ocr_pool_size）。可选 1-6，默认 1。
        # 控制 ocrmac 透传页的 RapidOCR 并发识别数；纯 CPU EP，多实例安全。
        self.ocr_concurrency_combo = _combo(["1", "2", "3", "4", "5", "6"], 56)
        self.ocr_concurrency_combo.setToolTip(
            "OCR 并发数（rag_ocr_pool_size，RapidOCR 引擎池）：\n"
            "1 = 单实例串行（最省内存，默认）；\n"
            "2-6 = 多实例并发识别，吞吐更高但常驻内存同比上升。\n"
            "对扫描件/图片型 PDF 的 OCR 阶段收益最明显，纯文本 PDF 基本无感。")
        # Apple Vision 识别级别（rag_ocr_vision_level）：精确模式质量最好，
        # 快速模式更快但复杂版式/小字识别率略低。
        self.ocr_vision_combo = _combo(["精确 (accurate)", "快速 (fast)"], 116)
        self.ocr_vision_combo.setToolTip(
            "Apple Vision（ocrmac）识别级别（rag_ocr_vision_level）：\n"
            "· accurate（默认）：精确模式，中文/复杂版式质量最好；\n"
            "· fast：快速模式，速度更快，但小字/竖排/复杂表格识别率略低。\n"
            "同时作用于 docling 主解析链路和 ocrmac 兜底识别；"
            "切换后下一次同步/转换生效（已构建的 docling converter 会自动重建）。")
        self.ocr_impl_combo = _combo(["mlx-vlm", "onnx", "gguf"], 110)
        # 仅「类型 + 本地路径」：OCR 始终本地 VLM，模型名由 config 默认值
        # （rag_ocr_model_name=OvisOCR2-0.8B-MLX-4bit）决定，留空自动从
        # models/ 下解析；暴露可编辑的「模型名」只会制造拼写错误（同 reranker 旧
        # 的 -mx-fp8 笔误事故），故不显示在设置区。
        self.ocr_path_edit = _path("本地路径（留空自动用 models/ 下的模型名）", 160)
        # 「识别测试」：就地试跑各 OCR 引擎并左右对照原件与结果，避免每次验证
        # 效果都要走一遍完整知识库同步。打开的窗口直接用本行当前填写的配置。
        self.ocr_test_btn = QPushButton("识别测试")
        self.ocr_test_btn.setFixedWidth(84)
        self.ocr_test_btn.setToolTip(
            "打开 OCR 识别测试窗口：\n"
            "选一个图片/PDF，用 Apple OCR / OvisOCR2 / 混合（Vision+Ovis 表格）/"
            "自定义 OCR 试识别；\n左侧原件、右侧结果，多页 PDF 可逐页联动对照；"
            "确认可用后保存为 Markdown。")
        self.ocr_test_btn.clicked.connect(self._on_open_ocr_test)
        r = QHBoxLayout(); r.setSpacing(8)
        r.addWidget(QLabel("PDF解析引擎")); r.addWidget(self.pdf_engine_combo)
        r.addWidget(QLabel("并发实例")); r.addWidget(self.parse_concurrency_combo)
        r.addWidget(QLabel("OCR并发")); r.addWidget(self.ocr_concurrency_combo)
        r.addWidget(QLabel("Vision级别")); r.addWidget(self.ocr_vision_combo)
        r.addWidget(QLabel("自定义OCR")); r.addWidget(self.ocr_impl_combo)
        r.addWidget(self.ocr_path_edit, 2); r.addWidget(_pick_btn(self.ocr_path_edit, self.ocr_impl_combo))
        # 「保存设置」：把当前「自定义OCR」行的设置落盘，并让识别测试下拉框
        # 出现这个自定义模型（下拉第四项名字取自路径）。不重建整个 RAG。
        self.save_ocr_settings_btn = QPushButton("保存设置")
        self.save_ocr_settings_btn.setFixedWidth(84)
        self.save_ocr_settings_btn.setToolTip(
            "保存当前「自定义OCR」行的设置（后端/路径/mmproj/tokenizer）。\n"
            "保存后，识别测试窗口下拉框的「自定义OCR」项即显示为该模型，可立即用它识别。")
        self.save_ocr_settings_btn.clicked.connect(self._on_save_ocr_settings)
        r.addWidget(self.save_ocr_settings_btn)
        r.addWidget(self.ocr_test_btn)
        # 「转换工具」：打开独立的「文件转 Markdown」窗口，单独把各类文件批量
        # 提取转换成 Markdown 并保存到指定目录（解析/提取/图片识别/清洗/MD
        # 转换均复用 RAG 入库链路同一套处理逻辑）。
        self.convert_tool_btn = QPushButton("转换工具")
        self.convert_tool_btn.setFixedWidth(84)
        self.convert_tool_btn.setToolTip(
            "打开「文件转 Markdown 转换工具」：\n"
            "选单个文件或指定目录（支持 PDF/EPUB/Word/Excel/PPT/HTML/图片/TXT 等），"
            "设置保存目录后一键批量转换成 Markdown；\n"
            "自动采用当前配置面板里的 PDF 引擎 / OCR 模型等设置，进度条实时显示当前"
            "文件、处理环节与总进度。")
        self.convert_tool_btn.clicked.connect(self._on_open_convert_tool)
        r.addWidget(self.convert_tool_btn)
        adv_lay.addLayout(r)

        # OCR 第二路径（gguf→mmproj 视觉塔 / onnx→tokenizer），按类型显隐
        self.ocr_second_label = QLabel("mmproj 路径")
        self.ocr_mmproj_edit = _path("mmproj 视觉塔路径（可选，多模态才需要）")
        self.ocr_mmproj_pick = _pick_btn(self.ocr_mmproj_edit, self.ocr_impl_combo)
        self.ocr_tokenizer_edit = _path("tokenizer 路径（可选）")
        self.ocr_tokenizer_pick = _pick_dir_btn(self.ocr_tokenizer_edit)
        self.ocr_second_w = QWidget()
        r2 = QHBoxLayout(self.ocr_second_w); r2.setContentsMargins(0, 0, 0, 0); r2.setSpacing(8)
        r2.addWidget(self.ocr_second_label)
        r2.addWidget(self.ocr_mmproj_edit, 1); r2.addWidget(self.ocr_mmproj_pick)
        r2.addWidget(self.ocr_tokenizer_edit, 1); r2.addWidget(self.ocr_tokenizer_pick)
        # 注意：r2 已在上面通过 QHBoxLayout(self.ocr_second_w) 设为该容器的布局，
        # 这里必须 addWidget（添加容器控件），不能 addLayout(r2)——后者会把已有
        # 父对象的布局再挂到 adv_lay，触发 "QHBoxLayout already has a parent" 警告，
        # 且会让 ocr_second_w 变成没有布局的孤儿控件（显隐切换失效）。
        adv_lay.addWidget(self.ocr_second_w)
        self.ocr_impl_combo.currentTextChanged.connect(
            lambda _: self._sync_second_path(
                self.ocr_second_w, self.ocr_impl_combo, self.ocr_second_label,
                self.ocr_mmproj_edit, self.ocr_mmproj_pick,
                self.ocr_tokenizer_edit, self.ocr_tokenizer_pick))
        self.ocr_impl_combo.setToolTip(
            "OvisOCR2 VLM 后端：\n"
            "· mlx-vlm：目录含 model.safetensors（Apple Silicon 推荐）\n"
            "· gguf：目录含 主模型.gguf + mmproj*.gguf（llama-cpp 多模态）\n"
            "· onnx：目录含 genai_config.json（onnxruntime-genai 导出，"
            "需 pip install onnxruntime-genai）"
        )

        lay.addWidget(adv_box)

        # ==================================================================
        # 检索阅读模式（ColBERT 长文档旁路）
        # 并入「极速检索模式」组：仅选中「极速检索模式」时随 rag_fast_w 一起
        # 显示，其余两种检索模式下隐藏。已去掉原分组标题文字/边框（QWidget），
        # 控件直接平铺在极速模式组内；控件名/读写逻辑不变。
        # ==================================================================
        reading_box = QWidget()
        rlay = QVBoxLayout(reading_box)
        rlay.setContentsMargins(10, 8, 10, 8)
        rlay.setSpacing(8)

        # row1：启用 / 量化残差 / 粗筛候选 / 精选 topN / ANN / 构建索引
        r = QHBoxLayout(); r.setSpacing(8)
        # 是否启用阅读模式由「检索模式」下拉唯一决定：选中极速检索模式即
        # 自动启用（本组也只在该模式下显示），不再提供独立开关，避免
        # 「选了向量检索但阅读开关还开着」导致实际走阅读管线。
        self.reading_mode_label = QLabel("极速检索模式固定使用检索阅读模式（ColBERT）")
        self.reading_mode_label.setStyleSheet("font-weight:600;")
        self.reading_mode_label.setToolTip(
            "阅读模式不再单独开关：检索模式选择「极速检索模式」时自动启用，\n"
            "选择向量检索 / 决策判定模式时自动关闭。\n"
            "启用后，知识库同步在文档解析为 Markdown 之后，跳过原有\n"
            "「token 切片 → embedding → 向量库 → reranker」链路，改用\n"
            "Jina ColBERT v2（64 维 INT8）残差量化写 LanceDB 三表。\n"
            "召回时把所有切片抽取核心观点句后全部注入上下文供模型综合\n"
            "总结，完整原文作为回复末尾的可点击气泡展示。\n\n"
            "注意：目录/摘要等元数据按模式各存一份，两种模式的文档互相\n"
            "独立——切换到极速检索模式后需重新同步知识库，文件归属会随同步\n"
            "迁移（旧模式库中的对应数据自动清理）。")
        r.addWidget(self.reading_mode_label)
        r.addSpacing(10)
        r.addWidget(QLabel("量化残差:"))
        self.reading_quant_combo = _combo(["4bit", "2bit"])
        self.reading_quant_combo.setToolTip(
            "每个词向量相对中心向量的残差量化位数：\n"
            "4bit：两值/字节，精度更高（默认）；\n"
            "2bit：四值/字节，体积更小、精度略低。")
        r.addWidget(self.reading_quant_combo)
        r.addSpacing(8)
        r.addWidget(QLabel("粗筛候选:"))
        self.reading_coarse_combo = _combo(["10", "20", "50", "100"])
        self.reading_coarse_combo.setToolTip(
            "BM25 与中心向量两条通道各取该数量的候选，并集（≤2 倍）进入\n"
            "MaxSim 精排（默认 50；精排每候选约 0.2ms，加大几乎不增延迟）。")
        r.addWidget(self.reading_coarse_combo)
        r.addSpacing(8)
        r.addWidget(QLabel("精选 topN:"))
        self.reading_topn_combo = _combo(["1", "3", "5"])
        self.reading_topn_combo.setToolTip(
            "MaxSim 精排后返回、并以气泡展示的切片数（默认 3）。")
        r.addWidget(self.reading_topn_combo)
        r.addSpacing(10)
        self.reading_ann_chk = QCheckBox("使用ANN")
        self.reading_ann_chk.setChecked(
            bool(getattr(self.config, "rag_reading_use_ann", False)))
        self.reading_ann_chk.setToolTip(
            "勾选：中心向量检索使用 LanceDB ANN 索引（需先构建/续建索引）；\n"
            "不勾选：强制精确扫描（bypass_vector_index），结果更稳但库大时更慢。")
        r.addWidget(self.reading_ann_chk)
        self.reading_index_btn = QPushButton("构建/续建向量索引")
        self.reading_index_btn.setToolTip(
            "对 ColBERT 中心向量表构建/续建 LanceDB ANN 索引；\n"
            "先同步知识库产生切片，再点击本按钮。")
        self.reading_index_btn.clicked.connect(self._on_build_reading_index)
        r.addWidget(self.reading_index_btn)
        self.reading_index_status = QLabel("索引: 未检查")
        self.reading_index_status.setStyleSheet("color:#6b7280;")
        r.addWidget(self.reading_index_status)
        r.addStretch(1)
        rlay.addLayout(r)

        # 后台异步填充向量开关已移入高级配置区 RAG 检索策略行
        # （它对向量检索模式与极速检索模式均适用，与 ColBERT 阅读模式无关）。

        # row2：模型目录 / 切片长度 / 最小切片 / 语义阈值
        r2 = QHBoxLayout(); r2.setSpacing(8)
        r2.addWidget(QLabel("模型目录:"))
        self.reading_model_edit = QLineEdit(
            placeholderText="留空=自动使用/下载 "
                            "arlenecc/jina-colbert-v2-64-onnx-int8")
        self.reading_model_edit.setToolTip(
            "ColBERT 模型目录；留空时自动使用 "
            "~/.base-agent/models/jina-colbert-v2-64-onnx-int8。\n"
            "缺失时首次使用自动从 hf-mirror.com 下载 "
            "model_int8.onnx / tokenizer.json / config.json。")
        r2.addWidget(self.reading_model_edit, 2)
        self.reading_model_pick = _pick_dir_btn(self.reading_model_edit)
        r2.addWidget(self.reading_model_pick)
        r2.addSpacing(8)
        r2.addWidget(QLabel("切片长度:"))
        self.reading_chunk_max_edit = _num(
            str(getattr(self.config, "rag_reading_chunk_max", 3000)), 64)
        self.reading_chunk_max_edit.setToolTip(
            "检索阅读模式单个切片的最大字符数（默认 3000）。\n"
            "目标区间 2500~3000，章节优先、小节尽量不切分。")
        r2.addWidget(self.reading_chunk_max_edit)
        r2.addSpacing(6)
        r2.addWidget(QLabel("最小切片:"))
        self.reading_chunk_min_edit = _num(
            str(getattr(self.config, "rag_reading_chunk_min", 2500)), 64)
        self.reading_chunk_min_edit.setToolTip(
            "切片目标下限（默认 2500）；过小的碎片会与同章节相邻片合并。")
        r2.addWidget(self.reading_chunk_min_edit)
        r2.addSpacing(6)
        r2.addWidget(QLabel("语义阈值:"))
        self.reading_threshold_edit = _num(
            str(getattr(self.config, "rag_reading_semantic_threshold", 0.55)), 56)
        self.reading_threshold_edit.setToolTip(
            "章节内语义切分阈值（默认 0.55，按相似度分布自适应，下限 0.15）。\n"
            "越低越容易切，越高越倾向于保持整段。")
        r2.addWidget(self.reading_threshold_edit)
        r2.addSpacing(6)
        r2.addWidget(QLabel("相关度门限:"))
        self.reading_min_score_edit = _num(
            str(getattr(self.config, "rag_reading_min_score", 0.61)), 56)
        self.reading_min_score_edit.setToolTip(
            "每个查询词的平均最优相似度门限（MaxSim ÷ 查询 token 数）：\n"
            "低于该值的切片视为不相关、不返回（默认 0.61，0 = 关闭）。\n"
            "实测相关查询最低 0.615、无关查询中位数 0.590；调高更严格。")
        r2.addWidget(self.reading_min_score_edit)
        r2.addStretch(1)
        rlay.addLayout(r2)

        self.reading_mode_hint = QLabel(
            "选中「极速检索模式」后：解析出 Markdown 的全部后续处理（切片 / "
            "词向量 / 入库 / 检索召回 / MaxSim 精排）由 ColBERT 旁路接管；"
            "请重新执行一次「开始同步」以生成 ColBERT 索引；首次使用会自动从 "
            "hf-mirror.com 下载模型。")
        self.reading_mode_hint.setStyleSheet("color:#6b7280;")
        self.reading_mode_hint.setWordWrap(True)
        rlay.addWidget(self.reading_mode_hint)

        # 阅读模式分组并入「极速检索模式」组：随 rag_fast_w 一起显隐。
        flay.addWidget(reading_box)
        self._sync_reading_mode_controls(
            _RAG_MODE_DISPLAY_TO_VALUE.get(
                self.rag_mode_combo.currentText(), "vector") == "fast")
        lay.addStretch(1)

        # 主模型模式切换 & 加载/卸载按钮
        self.main_mode_combo.currentTextChanged.connect(self._on_main_mode_changed)
        self.load_main_btn.clicked.connect(self._on_load_main_model)
        self.unload_main_btn.clicked.connect(self._on_unload_main_model)
        self.load_aux_btn.clicked.connect(self._on_load_aux_model)
        self.unload_aux_btn.clicked.connect(self._on_unload_aux_model)

        return box

    # ---- RAG MCP 服务（2025 streamable-HTTP）启停 ----
    def _on_rag_mcp_start(self) -> None:
        scope = "lan" if self.rag_mcp_scope_combo.currentText() == "局域网可用" else "localhost"
        try:
            port = int(self.rag_mcp_port_edit.text() or "8080")
        except ValueError:
            QMessageBox.warning(self, "RAG MCP 服务", "端口必须是数字。")
            return
        if self._rag_mcp_service.is_running:
            QMessageBox.information(self, "RAG MCP 服务", "服务已在运行。")
            return
        try:
            self._rag_mcp_service.start(scope=scope, port=port)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "RAG MCP 服务", f"启动失败：{e}")
            return
        self.config.rag_mcp_scope = scope
        self.config.rag_mcp_port = port
        self.config.rag_mcp_enabled = True
        self._gather_partitions()   # 防止陈旧 rag_partitions 覆盖新增分区行
        if not self._save_config_or_warn():
            try:
                self._rag_mcp_service.stop()
            except Exception:
                pass
            self._refresh_rag_mcp_status()
            return
        self._refresh_rag_mcp_status()
        host = "0.0.0.0" if scope == "lan" else "127.0.0.1"
        QMessageBox.information(self, "RAG MCP 服务", f"已启动：http://{host}:{port}/mcp/")

    def _on_rag_mcp_stop(self) -> None:
        self._rag_mcp_service.stop()
        self.config.rag_mcp_enabled = False
        self._gather_partitions()   # 防止陈旧 rag_partitions 覆盖新增分区行
        if not self._save_config_or_warn():
            try:
                self._rag_mcp_service.start(
                    scope=str(getattr(self.config, "rag_mcp_scope", "localhost")),
                    port=int(getattr(self.config, "rag_mcp_port", 8080)))
            except Exception:
                pass
            self._refresh_rag_mcp_status()
            return
        self._refresh_rag_mcp_status()

    def _refresh_rag_mcp_status(self) -> None:
        running = self._rag_mcp_service.is_running
        if getattr(self, "rag_mcp_status_label", None) is not None:
            self.rag_mcp_status_label.setText("运行中" if running else "未启动")
        if getattr(self, "rag_mcp_start_btn", None) is not None:
            self.rag_mcp_start_btn.setEnabled(not running)
        if getattr(self, "rag_mcp_stop_btn", None) is not None:
            self.rag_mcp_stop_btn.setEnabled(running)

    def _on_copy_rag_mcp_stdio(self) -> None:
        text = self.rag_mcp_stdio_cmd_edit.text()
        QApplication.clipboard().setText(text)
        self.status_label.setText("已复制 RAG MCP stdio 接入命令")

    # ---- 检索阅读模式（ColBERT）配置区 ----

    def _current_rag_mode(self) -> str:
        """当前下拉选中的检索模式（内部值 vector/fast/decision）。"""
        return _RAG_MODE_DISPLAY_TO_VALUE.get(
            self.rag_mode_combo.currentText().strip(), "vector")

    def _sync_reading_mode_controls(self, enabled: bool) -> None:
        """阅读模式参数是否可编辑：仅在极速检索模式（自动启用阅读模式）下可编辑。"""
        for name in (
            "reading_quant_combo", "reading_coarse_combo",
            "reading_topn_combo", "reading_ann_chk",
            "reading_index_btn", "reading_model_edit",
            "reading_model_pick", "reading_chunk_max_edit",
            "reading_chunk_min_edit", "reading_threshold_edit",
            "reading_min_score_edit",
        ):
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setEnabled(bool(enabled))
        hint = getattr(self, "reading_mode_hint", None)
        if hint is not None:
            hint.setStyleSheet(
                "color:#6b7280;" if enabled else "color:#9ca3af;")

    def _sync_rag_mode_controls(self) -> None:
        """RAG 检索模式三选一联动：只显示当前模式对应的配置行。"""
        mode = self._current_rag_mode()
        groups = {
            "vector": getattr(self, "rag_vector_w", None),
            "fast": getattr(self, "rag_fast_w", None),
            "decision": getattr(self, "rag_decision_w", None),
            "wiki": getattr(self, "rag_wiki_w", None),
        }
        for key, widget in groups.items():
            if widget is not None:
                widget.setVisible(key == mode)
        # 阅读模式参数只在极速检索模式（= 自动启用阅读模式）下可编辑。
        self._sync_reading_mode_controls(mode == "fast")

    def _on_build_reading_index(self) -> None:
        """后台构建/续建 ColBERT 中心向量 ANN 索引。"""
        # 索引构建会优化/重建 LanceDB 表，必须避开 ingest 与正在进行的检索，
        # 否则可能撞上 table modified during query 或长时间等待写锁。
        if getattr(self, "_busy", False):
            QMessageBox.warning(
                self, "检索阅读模式",
                "Agent 正在执行（可能正在检索知识库）。请先「终止对话」"
                "再构建/续建索引。")
            return
        if self._is_worker_running(getattr(self, "_sync_worker", None)):
            QMessageBox.information(
                self, "检索阅读模式",
                "知识同步正在进行，请完成或停止同步后再构建/续建索引。")
            return
        self._gather_config_from_widgets()
        if self._current_rag_mode() != "fast":
            QMessageBox.information(
                self, "检索阅读模式",
                "检索阅读模式仅随「极速检索模式」启用。请先在「检索模式」"
                "下拉中选择「极速检索模式」，再构建向量索引。")
            return
        if getattr(self, "_reading_index_worker", None) is not None and \
                self._reading_index_worker.isRunning():
            return
        self.reading_index_btn.setEnabled(False)
        self.reading_index_status.setText("索引: 构建中…")
        self._append_log("[rag] 开始构建/续建 ColBERT 中心向量 ANN 索引…")
        worker = ReadingIndexWorker(
            self.config.workspace,
            model_dir=str(getattr(
                self.config, "rag_reading_model_dir", "") or ""),
            parent=self)
        worker.done.connect(self._on_reading_index_done)
        worker.failed.connect(self._on_reading_index_failed)
        worker.finished.connect(
            lambda: self.reading_index_btn.setEnabled(
                self._current_rag_mode() == "fast"))
        self._reading_index_worker = worker
        worker.start()

    def _on_reading_index_done(self, result: Dict[str, Any]) -> None:
        msg = str(result.get("message") or "")
        self._append_log(f"[rag] {msg}")
        self.status_label.setText(msg or "索引构建完成")
        self._refresh_reading_index_status()

    def _on_reading_index_failed(self, error: str) -> None:
        self._append_log(f"[rag] ❌ ANN 索引构建失败: {error}")
        self.status_label.setText("ANN 索引构建失败")
        self.reading_index_status.setText("索引: 构建失败")
        QMessageBox.warning(self, "检索阅读模式", f"索引构建失败：{error}")

    def _refresh_reading_index_status(self) -> None:
        """只读统计，不加载 ColBERT 模型。"""
        label = getattr(self, "reading_index_status", None)
        if label is None:
            return
        try:
            from ..rag.colbert_store import get_store_for_workspace
            store = get_store_for_workspace(
                self.config.workspace,
                model_dir=str(getattr(
                    self.config, "rag_reading_model_dir", "") or ""))
            stats = store.stats()
            label.setText(
                f"索引: {stats.get('documents', 0)} 切片 / "
                f"{stats.get('vectors', 0)} 中心向量")
        except Exception as e:
            label.setText(f"索引: 不可用（{e}）")

    # ------------------------------------------------------------------
    # 配置窗口：模型路径选择 / 主模型模式切换 / 主·辅助模型加载·卸载
    # ------------------------------------------------------------------
    def _pick_model_path(self, edit: "QLineEdit",
                         combo: "QComboBox" = None) -> None:
        """按「模型类型/实现」下拉选择本地模型：GGUF/ONNX 选权重文件，其余选目录。

        旧实现只弹目录选择框——GGUF/ONNX 后端的权重是**单文件**，用户根本选不到
        文件，只能手工输入路径（还踩过 ``~`` 不展开、无效路径报错不可读的坑）。
        这里按下拉文本分流（``gguf``/``onnx`` 子串匹配，覆盖主/辅模型、OCR、
        Embedding、Reranker 五处）；GGUF 也接受目录形式（目录内有 .gguf 时加载
        层按字典序取第一个），需要时手工输入即可。
        """
        text = (combo.currentText() if combo is not None else "").strip().lower()
        if "gguf" in text:
            path, _ = QFileDialog.getOpenFileName(
                self, "选择 GGUF 权重文件", edit.text() or "models",
                "GGUF 权重 (*.gguf);;所有文件 (*)")
        elif "onnx" in text:
            path, _ = QFileDialog.getOpenFileName(
                self, "选择 ONNX 权重文件", edit.text() or "models",
                "ONNX 权重 (*.onnx);;所有文件 (*)")
        else:
            path = QFileDialog.getExistingDirectory(
                self, "选择本地模型目录", edit.text() or "models")
        if path:
            edit.setText(path)

    def _pick_dir_path(self, edit: "QLineEdit") -> None:
        """与 _pick_model_path 互补：选目录（tokenizer 等路径）。"""
        path = QFileDialog.getExistingDirectory(
            self, "选择目录", edit.text() or "models")
        if path:
            edit.setText(path)

    def _sync_second_path(self, second_w, combo, label, mmproj_edit, mmproj_pick,
                          tokenizer_edit, tokenizer_pick) -> None:
        """按模型类型下拉显隐第二路径（gguf→mmproj / onnx→tokenizer）。

        仅当类型含 'gguf'/'onnx' 时显示对应一组；其余（mlx / mlx-vlm 等）整体隐藏。
        """
        t = combo.currentText().strip().lower()
        is_gguf = "gguf" in t
        is_onnx = "onnx" in t
        label.setText("mmproj 路径" if is_gguf else "tokenizer 路径")
        label.setVisible(is_gguf or is_onnx)
        mmproj_edit.setVisible(is_gguf); mmproj_pick.setVisible(is_gguf)
        tokenizer_edit.setVisible(is_onnx); tokenizer_pick.setVisible(is_onnx)
        second_w.setVisible(is_gguf or is_onnx)

    def _on_main_mode_changed(self, text: str) -> None:
        """主模型在「本地模式」与「OpenAI兼容接口」间切换：显示对应行与动作按钮。"""
        local = (text == "本地模式")
        self.main_local_row1_w.setVisible(local)
        self.load_main_btn.setVisible(local)
        self.unload_main_btn.setVisible(local)
        self.main_openai_row1_w.setVisible(not local)
        self.connect_btn.setVisible(not local)
        # 第二路径（gguf→mmproj / onnx→tokenizer）仅本地模式可见，且按类型显隐。
        if local:
            self._sync_second_path(
                self.main_second_w, self.main_type_combo, self.main_second_label,
                self.main_mmproj_edit, self.main_mmproj_pick,
                self.main_tokenizer_edit, self.main_tokenizer_pick)
        else:
            self.main_second_w.setVisible(False)

    def _mark_model_loaded(self, key: str) -> None:
        btn = self.load_main_btn if key == "main" else self.load_aux_btn
        btn.setText("重新加载")
        btn.setStyleSheet(_MODEL_READY_STYLE)

    def _mark_model_unloaded(self, key: str) -> None:
        btn = self.load_main_btn if key == "main" else self.load_aux_btn
        btn.setText("加载模型")
        btn.setStyleSheet(_MODEL_IDLE_STYLE)

    def _on_model_loaded(self, key: str, success: bool) -> None:
        """后台**权重加载**完成（跨线程信号入队到主线程）后更新按钮态。

        注意：这里只表示权重已加载，**绝不能**写「主模型已就绪，可对话」——
        空闲期预热（MLX 图编译 / GGUF 系统提示预填）此时才刚要开始。最终态
        由 AgentWorker.run() 的 warmup_done 信号统一给出，避免两个时机互相
        覆盖、也避免用户据此在预热完成前发消息。
        """
        self._trace_ui("stage", stage="model_load", key=str(key),
                       success=bool(success))
        if success:
            self._mark_model_loaded(key)
            if key != "main":
                # 主模型仍在预热时，不要让辅助模型的加载完成覆盖预热进度。
                if not self._warming:
                    self.status_label.setText("辅助模型已就绪")
            elif self._warming:
                # model_loaded 与 warmup_done 分别来自预加载线程 / worker 线程，
                # 都是跨线程 queued 信号，到达顺序不保证。若预热已完成（_warming
                # 已被复位），就不要用中间文案覆盖最终的「已就绪，可对话」。
                self.status_label.setText("主模型权重已加载，正在预热…（请稍候）")
                self.progress.setRange(0, 0)
        else:
            self._mark_model_unloaded(key)
            if key == "main":
                # 加载失败也要解锁，否则发送按钮永久禁用。
                self._set_warming(False)
                self.status_label.setText("主模型加载失败，请重新加载")
        # 模型就绪后拉起此前排队的定时 agent 任务（启动期触发的任务）。
        if success and key == "main":
            self._drain_pending_scheduled()

    def _on_warmup_status(self, msg: str) -> None:
        """预热/加载阶段的状态提示（warmup_status / bridge.status 信号，跨线程安全入队）。

        模型加载完成后会在后台跑两次预热：aux 预热（触发 MLX 首次推理编译）与
        系统提示 KV 预填（预填数千 token 上下文）。这段时间把提示投到状态栏，
        并让进度条进入不确定态，用户能明确看到「在预热」而不是以为卡死。
        """
        self.status_label.setText(msg)
        # 含「请稍候」= 进行中 → 进度条不确定态；否则（完成/失败）复位。
        if "请稍候" in msg:
            self.progress.setRange(0, 0)
        else:
            self.progress.setRange(0, 1)
            self.progress.setValue(0)

    def _set_warming(self, warming: bool) -> None:
        """统一维护「预热中，禁止发送」状态（只由 UI 线程调用）。"""
        self._warming = bool(warming)
        # _busy 期间 _set_controls_busy 已经禁用发送，此处不要误开。
        self.send_btn.setEnabled(not self._busy and not self._warming)

    def _on_warmup_done(self, worker=None) -> None:
        """主模型预热收口：解锁发送并显示最终「可对话」。

        worker.run() 用 try/finally emit，成功/失败/跳过预热/队列非空都会走到，
        因此这里不需要区分结果，也不会把 UI 永久锁死。
        ``worker`` 为发出者；None = 无 worker 可预热时的强制解锁。只接受当前
        worker，避免预热期间重建 agent 后旧 worker 的迟到信号提前解锁。
        """
        if worker is not None and worker is not self._worker:
            logger.info("忽略已被替换的旧 worker 的预热收尾信号")
            self._trace_ui("warmup_done", accepted=False, stale=True)
            self._trace_ui("stage", stage="warmup", accepted=False, stale=True)
            return
        self._trace_ui("stage", stage="warmup", accepted=True,
                       worker=id(worker) if worker is not None else 0)
        self._trace_ui("warmup_done", accepted=True,
                       worker=id(worker) if worker is not None else 0)
        self._set_warming(False)
        # 预热完成 → 拉起启动期触发、排队中的 agent 定时任务。
        self._drain_pending_scheduled()
        # 若用户已在对话中（例如重新加载模型时旧 worker 的收尾信号延迟到达），
        # 不要用「可对话」覆盖运行状态文案。
        if not self._busy:
            self.status_label.setText("主模型已就绪，可对话")
            self.progress.setRange(0, 1)
            self.progress.setValue(0)

    def _start_worker(self) -> bool:
        """启动常驻 worker 线程（空闲期预填系统提示 KV，首句直接命中缓存）。

        必须在模型已加载、agent 就绪后调用。旧实现在用户首次点发送时才创建
        worker，导致 preload_kv() 作为首句处理的一部分执行、首句仍需全量预填充。
        改为加载完成后立即启动，预填发生在用户打字前的空闲期——worker 线程与真实
        生成同线程，缓存不被线程隔离丢弃。重复调用幂等（已在跑则跳过）。

        返回是否新启动了线程：调用方据此判断有没有 worker 来 emit warmup_done，
        没有就必须自行解锁，避免「预热中」把发送按钮永久禁用。
        """
        if self._worker is not None and self._worker.isRunning():
            return False
        if self._agent is None:
            return False
        self._worker = AgentWorker(self._agent, self._callbacks)
        self._worker.start()
        return True

    def _preload_client(self, client, label: str, key: str) -> None:
        """后台预加载本地模型权重（LocalLLMClient._ensure_model），不阻塞 UI。

        加载完成/失败都通过 model_loaded 信号（跨线程入队）回到主线程更新
        按钮态：成功→绿色「重新加载」，失败→恢复「加载模型」。
        """
        ensure = getattr(client, "_ensure_model", None)
        if ensure is None:
            return
        # 旧实现 daemon 线程不跟踪：连续点「加载模型」会同时起 N 个加载线程
        # 抢 GPU 内存，各自独立 _ensure_model → 同一进程里 MLX/Llama 加载
        # N 次，内存翻倍。同 key 的前一个没结束就不再起新的；线程引用归
        # _preload_threads 持有，closeEvent 时 join 一遍避免 daemon 在退出
        # 时被强杀、丢落盘写入。
        prev = self._preload_threads.get(key)
        if prev is not None and prev.is_alive():
            logger.info("%s 预加载已在进行，跳过本次", label)
            return

        if key == "main":
            # 从「开始加载」到「预热完成」全程禁止发送，状态栏如实显示进度。
            # 必须在起线程前置位：结束信号可能比下面的文案更早到达。
            self._set_warming(True)
            self.status_label.setText("主模型加载中…（请稍候）")
            self.progress.setRange(0, 0)

        def _run():
            t0 = time.monotonic()
            self._trace_ui("model_load_start", label=label, key=key)
            try:
                ensure()
                if getattr(self, "_closing", False):
                    return  # 窗口已关：不新建 worker，也不向已销毁 Bridge 发信号
                self._trace_ui("model_load_end", label=label, key=key, ok=True,
                               wall_s=round(time.monotonic() - t0, 3))
                logger.info("%s 权重已预加载", label)
                # 先置绿：权重加载成功即可标记模型可用，但**不代表可对话**——
                # 最终态由 worker 的 warmup_done 给出。
                self.model_loaded.emit(key, True)
                # 主模型加载完成后**立即**启动常驻 worker：run() 内会先跑
                # warm_up、再 preload_kv，都在 worker 线程内完成、与真实生成
                # 同线程。预热结束由 run() 的 try/finally 统一 emit warmup_done。
                # 绝不在本（预加载）线程里跑 warm_up——否则会和 worker 内的
                # 预填/编译并发抢同一份权重（MLX 前向非线程安全）。
                if key == "main":
                    started = self._start_worker() if not self._busy else False
                    if not started:
                        # 没有 worker 来 emit warmup_done（正在对话中 / agent
                        # 尚未就绪 / 已在运行的旧 worker）→ 必须自行解锁，
                        # 否则发送按钮会永久禁用。传 None 表示强制解锁。
                        self._bridge.warmup_done.emit(None)
            except Exception as e:  # 预加载失败不影响主流程，首次用时再报错
                if getattr(self, "_closing", False):
                    return
                self._trace_ui("model_load_end", label=label, key=key, ok=False,
                               wall_s=round(time.monotonic() - t0, 3),
                               error=f"{type(e).__name__}: {e}")
                logger.warning("%s 预加载失败: %s", label, e)
                self.model_loaded.emit(key, False)

        t = threading.Thread(target=_run, daemon=True, name=f"preload-{label}")
        self._preload_threads[key] = t
        t.start()

    def _auto_load_startup(self) -> None:
        """应用启动后主动预加载模型（后台线程，不阻塞 UI）。

        · 主模型：仅本地模式（``llm_provider == "local"``）下自动加载——API 模式
          无本地权重可加载，跳过（按钮保持未加载态，由网络调用兜底）。
        · 辅助模型：恒为本地模型（无 OpenAI 模式）。**默认不启用**——仅在
          「启用」勾选框勾选（``aux_llm_enabled``）时启动即加载，用于事实
          抽取 / RAG 归纳等子任务，避免首次用到才冷启动；未勾选绝不加载。
        """
        if getattr(self, "_busy", False):
            return
        started = False
        if getattr(self.config, "llm_provider", "local") == "local":
            main = getattr(self, "_llm", None)
            if main is not None and getattr(main, "_ensure_model", None) is not None:
                self._preload_client(main, "主模型", "main")
                started = True
        # 辅助模型自动加载必须以「启用」勾选为前提——用户未启用时启动绝不
        # 偷偷把权重拉进内存。优先读勾选框当前状态（可能已改未应用）。
        chk = getattr(self, "aux_enabled_check", None)
        aux_enabled = bool(chk.isChecked()) if chk is not None else bool(
            getattr(self.config, "aux_llm_enabled", False))
        if aux_enabled:
            aux = getattr(self, "_aux_llm", None)
            if aux is not None and getattr(aux, "_ensure_model", None) is not None:
                self._preload_client(aux, "辅助模型", "aux")
                started = True
        if started and not self._warming:
            # _preload_client 已给出更精确的「主模型加载中…（请稍候）」，
            # 别用笼统文案覆盖掉预热进度。
            self.status_label.setText("正在后台加载模型…")

    def _on_load_main_model(self) -> None:
        if self._busy:
            QMessageBox.warning(
                self, "正在运行", "Agent 正在运行，请先「终止对话」再加载模型。")
            return
        if self._warming:
            # 预热期间 worker 线程正在 warm_up/preload_kv 使用同一份权重；
            # 此处 rebuild + preload 会与它并发抢 GPU（MLX/llama.cpp 前向
            # 非线程安全，可能段错误）。预热有时限（GGUF ~8s / MLX ~40s），
            # 等待即可；warmup_done 会自动解锁。
            QMessageBox.warning(
                self, "正在预热",
                "主模型正在预热（首次推理 / 系统提示预填），请稍候再操作。")
            return
        # 先收集控件再保存：旧实现先 save 再 rebuild（rebuild 内部才 gather），
        # 新填的路径/后端只进了内存、没写进 config.json——重启应用后丢失，
        # 且磁盘上存的是旧值，与内存不一致。
        self._gather_config_from_widgets()
        if not self._save_config_or_warn():
            return
        # 仅重载主模型：保留已加载的辅助模型（不销毁权重、不动其按钮态）。
        # 若要同时换辅助模型路径，点「重新加载辅助模型」或「应用配置」。
        self._rebuild_agent(rebuild_aux=False)
        self._preload_client(getattr(self, "_llm", None), "主模型", "main")
        # 文案由 _preload_client / warmup_done 统一给出，此处不再覆盖。

    def _on_unload_main_model(self) -> None:
        if self._busy:
            QMessageBox.warning(
                self, "正在运行", "Agent 正在运行，请先「终止对话」再卸载模型。")
            return
        if self._warming:
            # 高危：worker 线程此刻正在预热中使用这份模型；UI 线程在此
            # close() 释放权重与前向并发，MLX/llama.cpp 都可能直接崩进程。
            # 旧 worker 未被停掉，迟到的 warmup_done 还会把已卸载状态误报成
            # 「已就绪，可对话」。等预热完成（自动解锁）后再卸载。
            QMessageBox.warning(
                self, "正在预热",
                "主模型正在预热，请等状态栏显示「已就绪」后再卸载。")
            return
        old = getattr(self, "_llm", None)
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
        # 必须收尾 agent：旧实现只把 self._agent 置 None，旧 agent 持有的
        # MCP 子进程 / httpx / 本地模型句柄 / ONNX session / LanceDB 连接
        # 全部泄漏，且常驻 worker 仍引用它、下次还会把消息打进已 close 的
        # agent（各种「AttributeError on closed client」）。
        old_agent = getattr(self, "_agent", None)
        if old_agent is not None:
            try:
                old_agent.close()
            except Exception:
                pass
            try:
                old_agent.tools.shutdown()
            except Exception:
                pass
        self._llm = None
        self._agent = None
        self._update_context_usage()
        self._mark_model_unloaded("main")
        # 卸载后不再等任何 warmup_done，避免残留的预热态把发送锁死。
        self._set_warming(False)
        self.status_label.setText("主模型已卸载，请选择新模型并加载")

    def _on_load_aux_model(self) -> None:
        if self._busy:
            QMessageBox.warning(
                self, "正在运行", "Agent 正在运行，请先「终止对话」再加载模型。")
            return
        if self._warming:
            # 同 _on_load_main_model：预热期 rebuild/preload 会与 worker 的
            # 预热并发抢同一份主模型权重。
            QMessageBox.warning(
                self, "正在预热",
                "主模型正在预热，请稍候再加载辅助模型。")
            return
        # 先收集控件再保存（与 _on_load_main_model 同款修正：旧实现 save 在
        # gather 之前，新填的辅助模型路径不落盘，重启即丢）。
        self._gather_config_from_widgets()
        if not self._save_config_or_warn():
            return
        old = getattr(self, "_aux_llm", None)
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
            self._aux_llm = None
        try:
            from ..local.factory import build_aux_llm_client
            aux = build_aux_llm_client(self.config)
        except Exception as e:
            self._on_error(f"无法加载辅助模型: {e}")
            return
        self._aux_llm = aux
        if self._agent is not None:
            self._agent.aux_llm = aux
            # 主模型复用刚加载的辅助模型当投机解码草稿（不另起权重）。
            if self._llm is not None:
                self._llm.set_draft_source(aux)
        self._preload_client(aux, "辅助模型", "aux")
        # 辅助模型加载不能覆盖主模型的预热进度文案。
        if not self._warming:
            self.status_label.setText("辅助模型加载中…")

    def _on_unload_aux_model(self) -> None:
        if self._busy:
            QMessageBox.warning(
                self, "正在运行", "Agent 正在运行，请先「终止对话」再卸载模型。")
            return
        old = getattr(self, "_aux_llm", None)
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
        self._aux_llm = None
        if self._agent is not None:
            self._agent.aux_llm = None
            # 辅助模型卸载 → 主模型关闭投机解码（退化为普通生成）。
            if self._llm is not None:
                self._llm.set_draft_source(None)
        self._mark_model_unloaded("aux")
        self.status_label.setText("辅助模型已卸载")

    def _build_chat_panel(self) -> QWidget:
        """左栏：对话区（占满）→ token 速度 → 发送框 + 发送按钮（贴底）。

        思考过程已移到右栏（见 ``_build_side_panel``），日志移入独立日志窗口，
        左栏因此整块都给对话区；token 速度/总量居中放在发送框上方。
        """
        left = QWidget()
        llay = QVBoxLayout(left)
        llay.setContentsMargins(0, 0, 0, 0)
        llay.setSpacing(4)

        # 对话控制按钮（原配置区里的两个对话动作，随对话栏走）
        self.restore_btn = QPushButton("恢复会话")
        self.restore_btn.setToolTip("从最近一次成功回合的快照恢复计划/工作记忆/最近原文")
        self.restore_btn.clicked.connect(self._on_restore_session)
        self.clear_btn = QPushButton("清空对话")
        self.stop_btn = QPushButton("终止对话")
        self.stop_btn.setEnabled(False)
        # 配置 / 日志入口并入本行右侧（不再单独占一条顶部工具条）
        self.config_btn = QPushButton("⚙ 配置")
        self.config_btn.setFixedWidth(96)
        self.config_btn.setStyleSheet("font-weight:600;")
        self.config_btn.setToolTip(
            "打开配置窗口：Base URL / API Key / 模型 / 采样参数 / 工作目录 / 源知识库"
        )
        self.log_btn = QPushButton("日志")
        self.log_btn.setFixedWidth(96)
        self.log_btn.setStyleSheet("font-weight:600;")
        self.log_btn.setToolTip("打开日志窗口：运行日志 / RAG 同步 / 工具调用记录")
        self.trace_btn = QPushButton("Trace")
        self.trace_btn.setFixedWidth(70)
        self.trace_btn.setToolTip("查看结构化 trace（运行/工具/harness 采纳/阶段指标）")
        self.trace_btn.clicked.connect(self._show_trace)

        # 知识同步快捷按钮：不必进设置窗口即可直接同步（与设置区「同步知识」同流程）。
        self.kb_sync_btn = QPushButton("知识同步")
        self.kb_sync_btn.setFixedWidth(96)
        self.kb_sync_btn.setStyleSheet("font-weight:600;")
        self.kb_sync_btn.setToolTip(
            "一键同步所有知识库（无需打开设置窗口）：\n"
            "左键：增量同步所有启用的知识分区（只处理新增/修改的文件）\n"
            "右键：强制全量重新处理（所有分区）\n"
            "分区行内的「同步」按钮则只同步该分区。"
        )
        self.kb_sync_btn.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)
        self._kb_force_sync_action = self.kb_sync_btn.addAction("强制全量重新处理")
        self._kb_force_sync_action.triggered.connect(
            lambda: self._on_sync_knowledge(force=True))

        # chat header with controls
        chat_header = QHBoxLayout()
        chat_header.setSpacing(8)
        chat_header.addWidget(QLabel("对话"))
        chat_header.addStretch(1)
        chat_header.addWidget(self.restore_btn)
        chat_header.addWidget(self.clear_btn)
        chat_header.addWidget(self.stop_btn)
        chat_header.addSpacing(12)
        chat_header.addWidget(self.config_btn)
        chat_header.addWidget(self.kb_sync_btn)
        chat_header.addWidget(self.log_btn)
        chat_header.addWidget(self.trace_btn)
        llay.addLayout(chat_header)

        # chat view —— 思考/日志移走后，左栏整块都是对话区
        self.chat_view = _ChatView()
        self.chat_view.setReadOnly(True)
        # 检索即展示：点气泡链接 → 打开切片阅读器（QTextEdit 无 anchorClicked）
        self.chat_view.chunk_clicked.connect(self._on_chunk_clicked)
        # 限制对话区保留的段落数。长会话（多轮工具调用 + 大段输出）会让
        # QTextDocument 无限增长，最终吃光内存并让滚动/重排越来越卡。
        self.chat_view.document().setMaximumBlockCount(5000)
        self.chat_view.document().setDefaultStyleSheet(
            ".u{color:#2563eb}.a{color:#059669}.t{color:#7c3aed}.sys{color:#9ca3af}"
            ".chips{color:#6b7280;font-size:9pt}"
            ".chip{color:#2563eb}"
        )
        llay.addWidget(self.chat_view, 1)

        # token 速度 / 总量：居中放在发送框与发送按钮上方
        stats_row = QHBoxLayout()
        stats_row.setSpacing(8)
        stats_row.addStretch(1)
        self.speed_label = QLabel("0.0 tok/s")
        self.speed_label.setStyleSheet("color:#6b7280;")
        self.token_label = QLabel("总计 0 tokens")
        self.token_label.setStyleSheet("color:#6b7280;")
        # 当前上下文预算使用率（system + 历史 + 工具 + 本轮 prompt）。
        self.context_label = QLabel("上下文 --")
        self.context_label.setStyleSheet("color:#6b7280;")
        self.context_label.setToolTip(
            "当前会话上下文预算使用率：已使用 token / 上下文预算总量。")
        stats_row.addWidget(self.speed_label)
        stats_row.addWidget(QLabel("|"))
        stats_row.addWidget(self.token_label)
        stats_row.addWidget(QLabel("|"))
        stats_row.addWidget(self.context_label)
        stats_row.addStretch(1)
        llay.addLayout(stats_row)

        # send（贴在最底部）
        send_row = QHBoxLayout()
        self.send_editor = SendEditor()
        self.send_editor.setFixedHeight(64)
        self.send_editor.setPlaceholderText("输入消息…  (Enter 发送 / Shift+Enter 换行)")
        send_row.addWidget(self.send_editor)
        send_col = QVBoxLayout()
        self.send_btn = QPushButton("发送")
        self.send_btn.setFixedHeight(64)
        self.send_btn.setStyleSheet("font-weight:600;")
        send_col.addWidget(self.send_btn)
        send_row.addLayout(send_col)
        llay.addLayout(send_row)

        return left

    def _build_side_panel(self) -> QWidget:
        """右栏：执行计划（上）+ 思考过程（下）—— 日志已移入独立日志窗口。"""
        vsplit = QSplitter(Qt.Orientation.Vertical)
        vsplit.addWidget(self._build_plan_panel())
        vsplit.addWidget(self._build_thinking_panel())
        vsplit.setStretchFactor(0, 2)
        vsplit.setStretchFactor(1, 3)
        vsplit.setSizes([240, 460])
        return vsplit

    def _build_thinking_panel(self) -> QWidget:
        """思考过程（原左栏中部，随日志移走后调到右栏原日志的位置）。"""
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        header = QHBoxLayout()
        header.addWidget(QLabel("思考过程"))
        lay.addLayout(header)
        self.think_view = QPlainTextEdit()
        self.think_view.setReadOnly(True)
        font = QFont("Menlo")
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.think_view.setFont(font)
        # 防止单次超长流式推理导致内存无限增长（每轮运行前会 clear()）。
        self.think_view.setMaximumBlockCount(10000)
        lay.addWidget(self.think_view)
        return box

    def _build_plan_panel(self) -> QWidget:
        """执行计划：任务目标 + 步骤清单 + 每项完成情况，正在进行的步骤高亮。"""
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        plan_header = QHBoxLayout()
        plan_header.setSpacing(8)
        plan_header.addWidget(QLabel("执行计划"))
        # 进度摘要：`2/5 步完成 · 进行中：部署`
        self.plan_progress_label = QLabel("")
        self.plan_progress_label.setStyleSheet("color:#6b7280;")
        plan_header.addWidget(self.plan_progress_label)
        plan_header.addStretch(1)
        self.plan_toggle_btn = QPushButton("收起")
        self.plan_toggle_btn.setFixedWidth(60)
        self.plan_toggle_btn.setCheckable(True)
        plan_header.addWidget(self.plan_toggle_btn)
        lay.addLayout(plan_header)

        self.plan_view = QTextEdit()
        self.plan_view.setReadOnly(True)
        plan_font = QFont("Menlo")
        plan_font.setStyleHint(QFont.StyleHint.Monospace)
        self.plan_view.setFont(plan_font)
        # 与 QPlainTextEdit 时代一致的上限：QTextDocument 同样支持。
        self.plan_view.document().setMaximumBlockCount(300)
        self.plan_view.setPlaceholderText(
            "（尚无计划 — Agent 开始任务前会先规划）\n"
            "计划制定后，这里会列出每一步及其完成情况，并标记当前正在执行的步骤。"
        )
        lay.addWidget(self.plan_view)
        return box

    def _build_log_panel(self) -> QWidget:
        right = QWidget()
        rlay = QVBoxLayout(right)
        rlay.setContentsMargins(0, 0, 0, 0)
        rlay.setSpacing(4)
        log_header = QHBoxLayout()
        log_header.addWidget(QLabel("日志"))
        self.log_clear_btn = QPushButton("清空")
        self.log_clear_btn.setFixedWidth(60)
        log_header.addStretch(1)
        log_header.addWidget(self.log_clear_btn)
        rlay.addLayout(log_header)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        font = QFont("Menlo")
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.log_view.setFont(font)
        self.log_view.setMaximumBlockCount(5000)  # 限制日志行数，防止内存无限增长
        rlay.addWidget(self.log_view, 1)
        return right

    # ------------------------------------------------------------------
    # wiring
    # ------------------------------------------------------------------
    def _wire_signals(self) -> None:
        self.config_btn.clicked.connect(self._on_open_config)
        self.log_btn.clicked.connect(self._on_open_log)
        self.fetch_btn.clicked.connect(self._on_fetch_models)
        self.connect_btn.clicked.connect(self._on_apply_config)
        self.workspace_btn.clicked.connect(self._on_pick_workspace)
        self.knowledge_base_btn.clicked.connect(self._on_pick_knowledge_base)
        self.sync_knowledge_btn.clicked.connect(self._on_sync_knowledge)
        self.kb_sync_btn.clicked.connect(self._on_sync_knowledge)
        self.clear_btn.clicked.connect(self._on_clear_chat)
        self.log_clear_btn.clicked.connect(self.log_view.clear)
        self.send_btn.clicked.connect(self._on_send)
        self.send_editor.send_requested.connect(self._on_send)
        self.stop_btn.clicked.connect(self._on_stop)

        self._connect_bridge()

    def _connect_bridge(self) -> None:
        """(重)连接 bridge → 主窗口的全部信号。

        `_force_stop_agent` 强杀前会 `bridge.disconnect()` 全断（防止 terminate
        瞬间的 emit 打进正在销毁的对象）；旧实现断开后**没有任何重连路径**——
        `_wire_signals` 只在 __init__ 跑一次，`_on_send` 换新 worker 也不重连，
        结果强杀一次后新 worker 的 content/finished/error 全部收不到，UI 永久
        无响应。本方法与 `disconnect_bridge()` 必须配对调用：先断后连，不重复。
        """
        b = self._bridge
        # 清单必须与 disconnect_bridge 的断开清单一一对应（含 status /
        # warmup_done / final_answer——它们最初散落在 __init__ 里单独连接，
        # 漏一项就是「强杀后该通道永久失联」）。
        b.status.connect(self._on_warmup_status)
        b.warmup_done.connect(self._on_warmup_done)
        b.final_answer.connect(self._on_final_answer)
        b.content.connect(self._on_content)
        b.reasoning.connect(self._on_reasoning)
        b.tool_start.connect(self._on_tool_start)
        b.tool_end.connect(self._on_tool_end)
        b.log.connect(self._on_log)
        b.usage.connect(self._on_usage)
        b.speed.connect(self._on_speed)
        b.skill.connect(self._on_skill_suggested)
        b.plan.connect(self._on_plan_updated)
        b.finished.connect(self._on_finished)
        b.error.connect(self._on_error)
        b.confirm_request.connect(self._on_confirm_request)
        b.ask_request.connect(self._on_ask_request)

    # ------------------------------------------------------------------
    # config <-> widgets
    # ------------------------------------------------------------------
    def _on_rsi_improve(self) -> None:
        """显式触发一轮 RSI；后台执行，按钮在收尾信号中解锁。"""
        agent = getattr(self, "_agent", None)
        if agent is None:
            QMessageBox.information(self, "RSI", "Agent 尚未初始化。")
            return
        worker = getattr(self, "_rsi_worker", None)
        if worker is not None and worker.isRunning():
            QMessageBox.information(self, "RSI", "已有一轮改进正在运行。")
            return
        task = str(getattr(self, "_last_user_text", "") or "").strip()
        if not task:
            QMessageBox.information(self, "RSI", "还没有可优化的当前任务，请先发送一条任务。")
            return
        self.rsi_improve_btn.setEnabled(False)
        self.status_label.setText("RSI 改进中…（请稍候）")
        worker = RsiImproveWorker(agent, task)
        worker.rsi_done.connect(self._on_rsi_improve_done)
        self._rsi_worker = worker
        worker.start()

    def _on_rsi_improve_done(self, msg: str) -> None:
        self.rsi_improve_btn.setEnabled(True)
        self.status_label.setText("RSI 改进完成")
        self._append_log(f"[rsi] {msg}")
        QMessageBox.information(self, "RSI 改进", msg)

    def _show_harness_history(self) -> None:
        """后台读取 harness 历史；读取完成后再询问是否回滚。"""
        agent = getattr(self, "_agent", None)
        if agent is None:
            QMessageBox.information(self, "harness 变更历史", "Agent 尚未初始化。")
            return
        self.harness_hist_btn.setEnabled(False)
        self.status_label.setText("读取 harness 历史…")
        worker = HarnessHistoryWorker(agent)
        worker.history_done.connect(self._on_harness_history)
        worker.history_failed.connect(self._on_harness_history_failed)
        self._harness_history_worker = worker
        worker.start()

    def _on_harness_history_failed(self, msg: str) -> None:
        self.harness_hist_btn.setEnabled(True)
        QMessageBox.warning(self, "harness 变更历史", f"读取失败: {msg}")

    def _on_harness_history(self, items: list) -> None:
        self.harness_hist_btn.setEnabled(True)
        if not items:
            QMessageBox.information(
                self, "harness 变更历史",
                "暂无变更记录。RSI 采纳后这里会显示每次改动与备份。")
            return
        lines = []
        for i, item in enumerate(items, 1):
            ref = str(item.get("ref", ""))
            if item.get("kind") == "git":
                ref = ref[:12]
            lines.append(f"{i}. [{item.get('date', '')}] {ref}\n"
                         f"   {item.get('message', '')}")
        detail = "\n".join(lines)
        try:
            agent = getattr(self, "_agent", None)
            diff = (agent.harness_diff(str(items[0].get("ref", "")))
                    if agent is not None else "")
            if diff.strip():
                detail += "\n\n最近一次变更 diff（前 1200 字）：\n" + diff[:1200]
        except Exception:
            pass
        answer = QMessageBox.question(
            self, "harness 变更历史",
            f"最近 {len(items)} 次变更：\n\n{detail}\n\n"
            "是否回滚到上一个版本？（仅影响 harness/ 目录）",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        agent = getattr(self, "_agent", None)
        if agent is None:
            return
        self.harness_hist_btn.setEnabled(False)
        self.status_label.setText("回滚 harness…")
        worker = HarnessRollbackWorker(agent, "")
        worker.rollback_done.connect(self._on_harness_rollback_done)
        self._harness_rollback_worker = worker
        worker.start()

    def _on_harness_rollback_done(self, msg: str) -> None:
        self.harness_hist_btn.setEnabled(True)
        self.status_label.setText("harness 已回滚")
        self._append_log(f"[rsi] {msg}")
        QMessageBox.information(self, "harness 回滚", msg)

    def _apply_config_to_widgets(self) -> None:
        self.base_url_edit.setText(self.config.base_url)
        self.api_key_edit.setText(self.config.api_key)
        if self.config.model:
            self.model_combo.setEditText(self.config.model)
        self.temp_edit.setText(str(self.config.temperature))
        self.max_tokens_edit.setText(str(self.config.max_tokens))
        self.top_p_edit.setText(str(self.config.top_p))
        self.min_p_edit.setText(str(self.config.min_p))
        self.top_k_edit.setText(str(self.config.top_k))
        self.repeat_penalty_edit.setText(str(self.config.repetition_penalty))
        self.thinking_check.setChecked(bool(getattr(self.config, "local_llm_enable_thinking", True)))
        self.kv_reuse_check.setChecked(bool(getattr(self.config, "local_llm_kv_reuse", True)))
        self.kv_quant_check.setChecked(bool(getattr(self.config, "local_llm_kv_quantize", True)))
        self.flash_attn_check.setChecked(bool(getattr(self.config, "local_llm_flash_attn", True)))
        self.workspace_edit.setText(self.config.workspace)
        self.knowledge_base_edit.setText(self.config.knowledge_base)
        self._apply_partitions()
        # 主模型模式（本地 / OpenAI 兼容接口）+ 本地类型与路径
        self.main_mode_combo.setCurrentText(
            "本地模式" if self.config.llm_provider == "local" else "OpenAI兼容接口")
        self.main_type_combo.setCurrentText(
            _BACKEND_TO_LLM_TYPE.get(self.config.local_llm_backend, "MLX-LM"))
        self.local_llm_model_edit.setText(self.config.local_llm_model)
        self.main_mmproj_edit.setText(
            getattr(self.config, "local_llm_mmproj_path", ""))
        self.main_tokenizer_edit.setText(
            getattr(self.config, "local_llm_tokenizer_path", ""))
        # 辅助模型（本地专用）
        self.aux_enabled_check.setChecked(bool(getattr(self.config, "aux_llm_enabled", False)))
        self.aux_type_combo.setCurrentText(
            _BACKEND_TO_LLM_TYPE.get(self.config.aux_local_llm_backend, "MLX-LM"))
        self.aux_local_llm_model_edit.setText(self.config.aux_local_llm_model)
        self.aux_mmproj_edit.setText(
            getattr(self.config, "aux_local_llm_mmproj_path", ""))
        self.aux_tokenizer_edit.setText(
            getattr(self.config, "aux_local_llm_tokenizer_path", ""))
        self._sync_second_path(
            self.aux_second_w, self.aux_type_combo, self.aux_second_label,
            self.aux_mmproj_edit, self.aux_mmproj_pick,
            self.aux_tokenizer_edit, self.aux_tokenizer_pick)
        self.aux_temp_edit.setText(str(self.config.aux_temperature))
        self.aux_max_tokens_edit.setText(str(self.config.aux_max_tokens))
        self.aux_top_p_edit.setText(str(self.config.aux_top_p))
        self.aux_min_p_edit.setText(str(self.config.aux_min_p))
        self.aux_top_k_edit.setText(str(self.config.aux_top_k))
        self.aux_repeat_penalty_edit.setText(str(self.config.aux_repetition_penalty))
        # 兜底与 AgentConfig 字段默认值一致：辅助模型默认关闭思考模式。
        self.aux_thinking_check.setChecked(bool(getattr(self.config, "aux_local_llm_enable_thinking", False)))
        self.aux_kv_reuse_check.setChecked(bool(getattr(self.config, "aux_local_llm_kv_reuse", False)))
        self.aux_kv_quant_check.setChecked(bool(getattr(self.config, "aux_local_llm_kv_quantize", True)))
        self.aux_flash_attn_check.setChecked(
            bool(getattr(self.config, "aux_local_llm_flash_attn", True)))
        # Embedding / Reranker：实现下拉 + 模型名 + 本地路径
        self.embedding_impl_combo.setCurrentText(_provider_backend_to_impl(
            self.config.embedding_provider, self.config.local_embedding_backend))
        self.embedding_model_name_edit.setText(self.config.rag_embedding_model)
        self.embedding_path_edit.setText(self.config.local_embedding_model)
        # PDF 解析引擎（docling | marker | ovis）：内部值 → 显示标签。
        self.pdf_engine_combo.setCurrentText(
            _PDF_VALUE_TO_DISPLAY.get(
                getattr(self.config, "rag_pdf_engine", "docling"), "docling"))
        # 并发实例（rag_docling_pool_size，docling 转换器池）：夹在 1-6（下拉框只有这六项）。
        _dl_pool = int(getattr(self.config, "rag_docling_pool_size", 1) or 1)
        self.parse_concurrency_combo.setCurrentText(str(min(max(_dl_pool, 1), 6)))
        # OCR并发（rag_ocr_pool_size，RapidOCR 引擎池）：同样夹在 1-6。
        _ocr_pool = int(getattr(self.config, "rag_ocr_pool_size", 1) or 1)
        self.ocr_concurrency_combo.setCurrentText(str(min(max(_ocr_pool, 1), 6)))
        # Apple Vision 识别级别（精确 / 快速）
        self.ocr_vision_combo.setCurrentText(
            _OCR_VISION_VALUE_TO_DISPLAY.get(
                getattr(self.config, "rag_ocr_vision_level", "accurate"),
                _OCR_VISION_VALUE_TO_DISPLAY["accurate"]))
        # OCR 模型（OvisOCR2，#133）：仅类型 + 路径；模型名用 config 默认值
        self.ocr_impl_combo.setCurrentText(
            getattr(self.config, "rag_ocr_engine", "mlx-vlm") or "mlx-vlm")
        self.ocr_path_edit.setText(
            getattr(self.config, "rag_ocr_model_path", ""))
        self.ocr_mmproj_edit.setText(
            getattr(self.config, "rag_ocr_mmproj_path", ""))
        self.ocr_tokenizer_edit.setText(
            getattr(self.config, "rag_ocr_tokenizer_path", ""))
        self._sync_second_path(
            self.ocr_second_w, self.ocr_impl_combo, self.ocr_second_label,
            self.ocr_mmproj_edit, self.ocr_mmproj_pick,
            self.ocr_tokenizer_edit, self.ocr_tokenizer_pick)
        self.reranker_impl_combo.setCurrentText(_provider_backend_to_impl(
            self.config.reranker_provider, self.config.local_reranker_backend))
        self.reranker_model_name_edit.setText(self.config.rag_rerank_model)
        self.reranker_path_edit.setText(self.config.local_reranker_model)
        # TopN：reranker 之后保留的结果条数（rag_search_top_k）。
        self.reranker_topn_edit.setText(str(getattr(self.config, "rag_search_top_k", 5)))
        # 切片参数：语义切片开关 / 大小 / 重叠（token）。重叠以显式 token 为准
        # （关闭百分比驱动），使「重叠」输入直接生效，并随切片大小一起同步到所有
        # 分片环节。
        self.semantic_chunk_chk.setChecked(
            bool(getattr(self.config, "rag_chunk_semantic", True)))
        self.chunk_size_edit.setText(str(getattr(self.config, "rag_chunk_size", 800)))
        self.chunk_overlap_edit.setText(str(getattr(self.config, "rag_chunk_overlap", 50)))
        self.matryoshka_chk.setChecked(
            bool(getattr(self.config, "rag_matryoshka_enabled", True)))
        self.bin_prefilter_chk.setChecked(
            bool(getattr(self.config, "rag_binary_prefilter_enabled", False)))
        _bin_top = str(int(getattr(
            self.config, "rag_binary_prefilter_top", 200) or 200))
        self.bin_prefilter_top_combo.setCurrentText(
            _bin_top if _bin_top in ("100", "200", "500") else "200")
        # RAG 检索模式（三选一）+ 决策判定模式参数
        self.rag_mode_combo.setCurrentText(_RAG_MODE_VALUE_TO_DISPLAY.get(
            str(getattr(self.config, "rag_mode", "vector") or "vector"),
            "向量检索模式"))
        # 多库联合检索判定模式开关（两模式组镜像同步）
        _mdm = bool(getattr(self.config, "rag_multi_decision_mode", False))
        self.multi_decision_chk_vec.setChecked(_mdm)
        self.multi_decision_chk_fast.setChecked(_mdm)
        self.decision_backend_combo.setCurrentText(
            _DECISION_BACKEND_TO_DISPLAY.get(
                str(getattr(self.config, "rag_decision_model_backend",
                            "mlx-vlm") or "mlx-vlm"), "MLX-VLM"))
        self.decision_path_edit.setText(
            str(getattr(self.config, "rag_decision_model_path", "") or ""))
        _dcoarse = str(int(getattr(self.config, "rag_decision_coarse_k", 50) or 50))
        self.decision_coarse_combo.setCurrentText(
            _dcoarse if _dcoarse in ("20", "50", "100") else "50")
        self.decision_core_chk.setChecked(bool(getattr(
            self.config, "rag_decision_use_core_sentences", True)))
        _dcore = str(int(getattr(self.config, "rag_decision_core_top", 3) or 3))
        self.decision_core_top_combo.setCurrentText(
            _dcore if _dcore in ("3", "5") else "3")
        _dtopn = str(int(getattr(self.config, "rag_decision_top_n", 5) or 5))
        self.decision_topn_combo.setCurrentText(
            _dtopn if _dtopn in ("3", "5", "10") else "5")
        self.memory_system_chk.setChecked(
            bool(getattr(self.config, "memory_system_enabled", False)))
        self.rsi_enable_chk.setChecked(
            str(getattr(self.config, "rsi_mode", "off") or "off").strip().lower()
            != "off")
        self.rsi_k_spin.setValue(max(1, min(3,
            int(getattr(self.config, "rsi_k", 1) or 1))))
        self._sync_rag_mode_controls()
        # 检索阅读模式（ColBERT）：是否启用由检索模式决定，无独立开关。
        self.reading_quant_combo.setCurrentText(
            "2bit" if int(getattr(self.config, "rag_reading_quant_bits", 4)) == 2
            else "4bit")
        _coarse = str(int(getattr(self.config, "rag_reading_coarse_k", 50)))
        self.reading_coarse_combo.setCurrentText(
            _coarse if _coarse in ("10", "20", "50", "100") else "50")
        _topn = str(int(getattr(self.config, "rag_reading_top_n", 3)))
        self.reading_topn_combo.setCurrentText(
            _topn if _topn in ("1", "3", "5") else "3")
        self.reading_ann_chk.setChecked(
            bool(getattr(self.config, "rag_reading_use_ann", False)))
        self.reading_model_edit.setText(
            str(getattr(self.config, "rag_reading_model_dir", "") or ""))
        self.reading_chunk_max_edit.setText(
            str(getattr(self.config, "rag_reading_chunk_max", 8000)))
        self.reading_chunk_min_edit.setText(
            str(getattr(self.config, "rag_reading_chunk_min", 7500)))
        self.reading_threshold_edit.setText(
            str(getattr(self.config, "rag_reading_semantic_threshold", 0.55)))
        self.reading_min_score_edit.setText(
            str(getattr(self.config, "rag_reading_min_score", 0.61)))
        self._sync_reading_mode_controls(
            self._current_rag_mode() == "fast")
        # RAG 检索策略（知识图谱，spec 第八步）：策略名 → 下拉索引。
        _kg_fwd = {"naive": 0, "local": 1, "global": 2, "hybrid": 3, "mix": 4}
        self.kg_strategy_combo.setCurrentIndex(
            _kg_fwd.get(str(getattr(self.config, "rag_kg_strategy", "naive")), 0))
        # 三元组抽取方案（llm_raw/llm_pydantic/gliner）：内部值 → 下拉索引。
        _kg_ext_fwd = {k: i for i, k in enumerate(_KG_EXTRACTOR_DISPLAY)}
        self.kg_extractor_combo.setCurrentIndex(
            _kg_ext_fwd.get(str(getattr(self.config, "rag_kg_extractor", "llm_raw")), 0))
        # 单片抽取上限（rag_kg_max_*）
        self.kg_max_entities_edit.setText(
            str(getattr(self.config, "rag_kg_max_entities", 20)))
        self.kg_max_relations_edit.setText(
            str(getattr(self.config, "rag_kg_max_relations", 50)))
        self.kg_max_desc_edit.setText(
            str(getattr(self.config, "rag_kg_max_description_chars", 100)))
        self.kg_glean_chk.setChecked(
            bool(getattr(self.config, "rag_kg_glean_enabled", True)))
        self._refresh_kg_status()
        _dims_load = str(getattr(self.config, "rag_embedding_dims", 256))
        if _dims_load not in ("128", "256", "512"):
            _dims_load = "256"
        self.embedding_dims_combo.setCurrentText(_dims_load)
        # Embedding / Reranker 的「模型名 ↔ 本地路径」显隐：fastembed 显示模型名、
        # 隐藏路径；本地实现反之。按当前下拉值一次性同步初始可见性。
        self._sync_impl_fields(self.embedding_impl_combo,
                               self.embedding_model_name_edit,
                               self.embedding_path_edit)
        self._sync_impl_fields(self.reranker_impl_combo,
                               self.reranker_model_name_edit,
                               self.reranker_path_edit)
        # 同步主模型模式切换的可见性
        self._on_main_mode_changed(self.main_mode_combo.currentText())
        # RAG MCP 服务控件同步（范围 / 端口 / 状态）
        self.rag_mcp_scope_combo.setCurrentText(
            "局域网可用" if getattr(self.config, "rag_mcp_scope", "localhost") == "lan"
            else "仅限本机")
        self.rag_mcp_port_edit.setText(str(getattr(self.config, "rag_mcp_port", 8080)))
        self._refresh_rag_mcp_status()
        self._refresh_reading_index_status()

    # ------------------------------------------------------------------
    # 多知识分区行（工作目录配置区）
    # ------------------------------------------------------------------

    def _make_partition_row(
        self,
        name: str = "",
        path: str = "",
        enabled: bool = True,
        default: bool = False,
    ) -> Dict[str, Any]:
        """构建一行分区配置控件：
        [启用][设为默认][知识库名][源目录][…][应用][同步][停止][去重]。
        每个新增知识库都是完整的一行（含全部操作按钮），停止/去重对接本行
        对应的分区处理。"""
        row_w = QWidget()
        r = QHBoxLayout(row_w)
        r.setContentsMargins(0, 0, 0, 0)
        r.setSpacing(6)
        enabled_chk = QCheckBox()
        enabled_chk.setChecked(bool(enabled))
        enabled_chk.setToolTip("启用该知识分区参与检索与同步")
        default_btn = QPushButton("设为默认")
        default_btn.setCheckable(True)
        default_btn.setChecked(bool(default))
        default_btn.setToolTip(
            "设为默认使用的知识库：单库检索（未启用其它分区或路由未命中时）\n"
            "使用的分区；分区列表至少保留一个启用分区作为默认。")
        name_edit = QLineEdit(name)
        name_edit.setPlaceholderText("知识库名（领域，如：法律）")
        name_edit.setFixedWidth(110)
        path_edit = QLineEdit(path)
        path_edit.setPlaceholderText("（可选）源知识库目录")
        browse_btn = QPushButton("…")
        browse_btn.setFixedWidth(28)
        sync_btn = QPushButton("同步")
        sync_btn.setFixedWidth(52)
        sync_btn.setToolTip("仅同步本分区（解析→切片→入库→向量回填）")
        apply_btn = QPushButton("应用")
        apply_btn.setFixedWidth(48)
        apply_btn.setToolTip("保存当前所有配置（含本分区行）并重建 Agent")
        stop_btn = QPushButton("停止")
        stop_btn.setFixedWidth(48)
        stop_btn.setToolTip("停止当前正在进行的知识同步任务")
        stop_btn.setEnabled(False)
        dedup_btn = QPushButton("去重")
        dedup_btn.setFixedWidth(48)
        dedup_btn.setToolTip("仅对本知识分区的向量库做去重（清理重复向量）")
        del_btn = QPushButton("删除")
        del_btn.setFixedWidth(48)
        del_btn.setEnabled(not bool(default))
        del_btn.setToolTip(
            "删除该知识库：移除本行配置并删除其数据目录\n"
            "（向量库、清单、simhash 指纹、Markdown 缓存等），源目录不受影响。\n"
            "默认知识库不可删除：先把「设为默认」给其它分区后再删除。")
        r.addWidget(QLabel("启用"))
        r.addWidget(enabled_chk)
        r.addWidget(default_btn)
        r.addWidget(QLabel("源知识库"))
        r.addWidget(name_edit)
        r.addWidget(path_edit, 1)
        r.addWidget(browse_btn)
        r.addWidget(apply_btn)   # 「应用」置于「同步」前
        r.addWidget(sync_btn)
        r.addWidget(stop_btn)
        r.addWidget(dedup_btn)
        r.addWidget(del_btn)
        row = {
            "widget": row_w, "enabled_chk": enabled_chk,
            "default_btn": default_btn, "name_edit": name_edit,
            "path_edit": path_edit, "browse_btn": browse_btn,
            "sync_btn": sync_btn, "apply_btn": apply_btn,
            "stop_btn": stop_btn, "dedup_btn": dedup_btn,
            "del_btn": del_btn,
        }
        # 动态行的信号就地连接（静态行的连接集中在 _wire_signals）
        browse_btn.clicked.connect(lambda: self._on_pick_partition_path(row))
        sync_btn.clicked.connect(lambda: self._on_sync_partition(row))
        apply_btn.clicked.connect(self._on_apply_config)
        stop_btn.clicked.connect(self._on_stop_sync)
        dedup_btn.clicked.connect(lambda: self._on_dedup_partition(row))
        del_btn.clicked.connect(lambda: self._on_delete_partition(row))
        enabled_chk.toggled.connect(lambda _on: self._enforce_partition_constraints(row))
        default_btn.toggled.connect(lambda _on: self._enforce_partition_constraints(row))
        # 默认分区不可删除：默认标记移动时同步切换「删除」按钮可用性
        default_btn.toggled.connect(lambda on: del_btn.setEnabled(not on))
        self._partitions_lay.addWidget(row_w)
        self._partition_rows.append(row)
        return row

    def _enforce_partition_constraints(
        self, changed: Dict[str, Any]) -> None:
        """分区行约束：有且仅一个默认；默认必须启用。"""
        rows = self._partition_rows
        if not any(r["default_btn"].isChecked() for r in rows
                   if r["enabled_chk"].isChecked()):
            # 没有任何「启用中的默认」→ 把第一个启用的行设为默认
            first_enabled = next(
                (r for r in rows if r["enabled_chk"].isChecked()), None)
            if first_enabled is not None:
                first_enabled["default_btn"].setChecked(True)
        if changed["default_btn"].isChecked():
            if not changed["enabled_chk"].isChecked():
                changed["enabled_chk"].setChecked(True)  # 默认必须启用
            for r in rows:
                if r is not changed:
                    if r["default_btn"].isChecked():
                        r["default_btn"].blockSignals(True)
                        r["default_btn"].setChecked(False)
                        r["default_btn"].blockSignals(False)
        if changed["enabled_chk"].isChecked() is False \
                and changed["default_btn"].isChecked():
            # 取消默认行的启用 → 把默认让给下一个启用行
            changed["default_btn"].blockSignals(True)
            changed["default_btn"].setChecked(False)
            changed["default_btn"].blockSignals(False)
            first_enabled = next(
                (r for r in rows if r["enabled_chk"].isChecked()
                 and r is not changed), None)
            if first_enabled is not None:
                first_enabled["default_btn"].setChecked(True)
        # 默认分区不可删除：统一同步各行「删除」按钮可用性（默认标记的
        # blockSignals 摘除路径不触发 toggled 信号，这里兜底刷新）
        for r in rows:
            r["del_btn"].setEnabled(not r["default_btn"].isChecked())

    def _on_add_partition_row(self) -> None:
        """复制最后一行配置块生成新行（名称留空待用户修改）。"""
        last = self._partition_rows[-1] if self._partition_rows else None
        if last is not None:
            self._make_partition_row(
                name="",
                path=last["path_edit"].text().strip(),
                enabled=True,
                default=False)
        else:
            self._make_partition_row()
        self._enforce_partition_constraints(self._partition_rows[-1])
        # 新增行后立即落盘：旧实现只改 UI 不写 config.rag_partitions，
        # 用户加完行直接关闭/重启时新行丢失。名称保持留空（用户可见待填），
        # _gather_partitions 会对「有路径无名称」的行自动用目录名兜底持久化。
        self._gather_partitions()
        if not self._save_config_or_warn():
            return

    def _on_pick_partition_path(self, row: Dict[str, Any]) -> None:
        d = QFileDialog.getExistingDirectory(
            self, "选择知识分区源目录",
            row["path_edit"].text().strip() or self.workspace_edit.text().strip())
        if d:
            row["path_edit"].setText(d)
            # 名称留空时以目录名作为默认领域名
            if not row["name_edit"].text().strip():
                row["name_edit"].setText(os.path.basename(d) or "")

    def _on_delete_partition(self, row: Dict[str, Any]) -> None:
        """行内删除按钮：删除该知识库的行配置及其数据文件。

        - **默认知识库不可删除**（按钮禁用 + 本方法约束兜底）；
        - 命名分区：删除 workspace/rag/partitions/<slug>/（引擎 slug 口径）；
        - 删到最后一行时按 knowledge_base 重建单行，配置立即落盘。
        """
        name = row["name_edit"].text().strip()
        path = row["path_edit"].text().strip()
        is_default = row["default_btn"].isChecked()
        if is_default:
            # 默认知识库不可删除（按钮已禁用，此处为约束兜底）
            QMessageBox.information(
                self, "无法删除",
                "默认知识库不允许删除。\n请先把「设为默认」给其它知识分区，"
                "再删除该分区。")
            return
        label = name or os.path.basename(path) or "(未命名)"
        scope = ("默认知识库（仅清理自身数据，其它分区存储保留）"
                 if is_default else "该分区的全部数据目录")
        ret = QMessageBox.question(
            self, "删除知识库",
            f"确定删除知识库「{label}」？\n\n"
            f"将删除{scope}：向量库、清单、simhash 指纹、Markdown 缓存等。\n"
            "源目录中的文件不受影响。此操作不可撤销。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if ret != QMessageBox.StandardButton.Yes:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            ok, msg = RAGEngine.delete_partition_data(
                self.config.workspace, name, is_default,
                wiki_root=str(getattr(self.config, "rag_wiki_dir", "") or ""))
        except Exception as e:
            ok, msg = False, f"{type(e).__name__}: {e}"
        finally:
            QApplication.restoreOverrideCursor()
        if not ok:
            QMessageBox.warning(self, "删除知识库失败", msg)
            self._append_log(f"⚠ 知识库「{label}」数据删除失败：{msg}")
            return
        self._append_log(f"🗑 知识库「{label}」已删除：{msg}")
        # 移除行 UI
        self._partitions_lay.removeWidget(row["widget"])
        row["widget"].setParent(None)
        row["widget"].deleteLater()
        self._partition_rows.remove(row)
        if not self._partition_rows:
            # 删到最后一行 → 按 knowledge_base 重建单行（与 _apply_partitions
            # 的老用户兜底一致），保证分区列表永不为空。
            kb_default = str(getattr(self.config, "knowledge_base", "") or "")
            self._make_partition_row(
                name="默认知识库", path=kb_default,
                enabled=bool(kb_default), default=True)
        # 默认约束重排（删掉默认行时让给第一个启用行）+ 配置立即落盘
        first = self._partition_rows[0]
        self._enforce_partition_constraints(first)
        self._gather_partitions()
        if not self._save_config_or_warn():
            return
        self._apply_partitions()  # 用落盘后的归一配置重建行区（默认标记归位）
        self._append_log("✅ 分区配置已更新并保存")

    def _on_sync_partition(self, row: Dict[str, Any]) -> None:
        """行内同步按钮：仅同步该分区（走 SyncKnowledgeWorker，带分区参数）。"""
        name = row["name_edit"].text().strip()
        path = row["path_edit"].text().strip()
        if not path:
            self._append_log("⚠ 请先填写该知识分区的源目录")
            return
        if not os.path.isdir(path):
            self._append_log(f"⚠ 源目录不存在：{path}")
            return
        # 行内同步前先落盘分区配置：新增/改名后立即同步也不会在重启后丢失
        self._gather_partitions()
        if not self._save_config_or_warn():
            return
        self._on_sync_knowledge(force=False, partition=name or None,
                                partition_path=path)

    def _apply_partitions(self) -> None:
        """配置 → 分区行（清空重建）。"""
        for row in self._partition_rows:
            row["widget"].setParent(None)
        self._partition_rows.clear()
        # 分区行与「添加新知识库」按钮在同一垂直容器：先拆出按钮再放回，
        # 保证按钮始终在行区末尾。
        # 行构建可能早于 knowledge_base 默认值落位（ensure_workspace 在
        # _gather_config_from_widgets 里才跑）：这里先确保默认 kb 存在，
        # 否则首行会出现「默认但未启用且路径为空」的不一致状态。
        kb_default = str(getattr(self.config, "knowledge_base", "") or "")
        if not kb_default:
            try:
                self.config.ensure_workspace()
                kb_default = os.path.join(self.config.workspace, "knowledge_base")
                self.config.knowledge_base = kb_default
                self.knowledge_base_edit.setText(kb_default)
            except Exception:
                kb_default = ""
        parts = self.config.get_partitions() if hasattr(self.config, "get_partitions") else []
        for p in parts:
            self._make_partition_row(
                name=str(p.get("name") or ""),
                path=str(p.get("path") or ""),
                enabled=bool(p.get("enabled", True)),
                default=bool(p.get("default", False)))
        if not parts:
            # 无分区配置（老用户）→ 单行 = 旧 knowledge_base
            self._make_partition_row(
                name="默认知识库",
                path=kb_default,
                enabled=bool(kb_default),
                default=True)
        # 行尾追加「添加新知识库」按钮（每次重建移动一次）
        self._partitions_lay.addWidget(self.add_partition_btn)

    def _gather_partitions(self) -> str:
        """分区行 → config.rag_partitions JSON + 同步 knowledge_base 镜像。"""
        import json as _json
        parts = []
        for row in self._partition_rows:
            name = row["name_edit"].text().strip()
            path = row["path_edit"].text().strip()
            if not name and not path:
                continue  # 空行跳过
            if not name:
                name = os.path.basename(path) or "未命名知识库"
            parts.append({
                "name": name,
                "path": path,
                "enabled": bool(row["enabled_chk"].isChecked()),
                "default": bool(row["default_btn"].isChecked()),
            })
        self.config.rag_partitions = _json.dumps(parts, ensure_ascii=False)
        # 归一（默认分区唯一、名字去重）后把默认分区路径回写镜像，
        # 供既有 7 处 knowledge_base_edit 读取点使用。
        self.config._normalize_partitions()
        parts = self.config.get_partitions()
        for p in parts:
            if p.get("default") and p.get("enabled"):
                self.config.knowledge_base = str(p.get("path") or "")
                self.knowledge_base_edit.setText(self.config.knowledge_base)
                break
        return self.config.rag_partitions

    def _sync_impl_fields(self, combo, name_edit, path_edit) -> None:
        """按实现下拉显隐「模型名 / 本地路径」：fastembed 显示模型名、隐藏路径；
        本地实现（mlx/onnx/gguf）显示路径、隐藏模型名。

        本地模式下「模型名」用不到又允许编辑，曾经让用户把 reranker 名拼错成
        -mx-fp8 导致加载失败；隐藏它从根上消除这类手填错误（见技能检索排查）。
        """
        is_fastembed = (combo.currentText().strip().lower() == "fastembed")
        name_edit.setVisible(is_fastembed)
        path_edit.setVisible(not is_fastembed)

    def _gather_config_from_widgets(self) -> None:
        """收集为**新配置快照**：运行中的 Agent/后台任务继续持有旧对象。

        旧实现逐字段改写 ``self.config``，正在执行的回合、RSI 后台会话、
        摘要调度器持有的都是同一对象，会在一次工具调用前后看到半更新配置。
        """
        previous = self.config
        self._config_before_gather = previous
        self.config = copy.copy(previous)
        try:
            self._gather_config_from_widgets_impl()
        except Exception:
            self.config = previous
            self._config_before_gather = None
            raise
        # 多数调用点紧跟 _save_config_or_warn()（同步消费该快照）；少数
        # 只收集不保存的路径不能把旧快照留到下一次保存，否则会回滚到过期值。
        QTimer.singleShot(0, self._clear_config_before_gather)

    def _clear_config_before_gather(self) -> None:
        self._config_before_gather = None

    def _gather_config_from_widgets_impl(self) -> None:
        # 分区行最先收集：会回写 knowledge_base 镜像（= 默认分区源目录），
        # 后续所有 knowledge_base_edit 读取点拿到的是最新分区状态。
        self._gather_partitions()
        self.config.base_url = self.base_url_edit.text().strip()
        self.config.api_key = self.api_key_edit.text().strip()
        self.config.model = self.model_combo.currentText().strip()
        # 非法数值不能静默回退默认：旧实现 try/except 后直接覆盖，用户输入
        # 任何垃圾（如全角数字、粘贴带了单位 "1.0s"）都会被悄悄换成默认值，
        # 用户以为自己的设置已生效。回退时把对应输入框复位为实际生效值并在
        # 状态栏点名，让回退可见。
        invalid: list = []

        def _num(widget, attr: str, default: float, cast, label: str) -> None:
            raw = widget.text().strip()
            try:
                value = cast(raw) if raw else default
            except ValueError:
                value = default
                widget.setText(str(default))
                invalid.append(f"{label}={raw!r}")
            setattr(self.config, attr, value)

        _num(self.temp_edit, "temperature", 0.7, float, "温度")
        _num(self.max_tokens_edit, "max_tokens", 32768, int, "最大Token")
        # 钳制：负值在下游有破坏性（temperature 为负被多数 API 拒绝）。钳到合法
        # 下限并记录到 invalid 列表（与非法值回退共用状态栏提示）。
        # （request_timeout 不再暴露为 UI 项，保留默认 120s，故此项无钳制。）
        if self.config.temperature < 0:
            self.config.temperature = 0.0
            self.temp_edit.setText("0.0")
            invalid.append("温度<0 → 0")
        # Keep max_context_tokens in sync with max_tokens: the shrink threshold
        # should track the model's actual context window. If the user has
        # explicitly set a different max_context_tokens via config.json, only
        # override when it was smaller than the new max_tokens (i.e. the old
        # 4096 budget that's now too small).
        if self.config.max_context_tokens < self.config.max_tokens:
            self.config.max_context_tokens = self.config.max_tokens
        _num(self.top_p_edit, "top_p", 0.95, float, "top_p")
        _num(self.min_p_edit, "min_p", 0.05, float, "min_p")
        _num(self.top_k_edit, "top_k", 20, int, "top_k")
        _num(self.repeat_penalty_edit, "repetition_penalty", 1.0, float, "重复惩罚")
        self.config.local_llm_enable_thinking = self.thinking_check.isChecked()
        self.config.local_llm_kv_reuse = self.kv_reuse_check.isChecked()
        self.config.local_llm_kv_quantize = self.kv_quant_check.isChecked()
        self.config.local_llm_flash_attn = self.flash_attn_check.isChecked()
        # 辅助模型参数（本地专用）
        _num(self.aux_temp_edit, "aux_temperature", 0.7, float, "辅助温度")
        _num(self.aux_max_tokens_edit, "aux_max_tokens", 32768, int, "辅助最大Token")
        _num(self.aux_top_p_edit, "aux_top_p", 0.95, float, "辅助top_p")
        _num(self.aux_min_p_edit, "aux_min_p", 0.05, float, "辅助min_p")
        _num(self.aux_top_k_edit, "aux_top_k", 20, int, "辅助top_k")
        _num(self.aux_repeat_penalty_edit, "aux_repetition_penalty", 1.0, float, "辅助重复惩罚")
        self.config.aux_local_llm_enable_thinking = self.aux_thinking_check.isChecked()
        self.config.aux_local_llm_kv_reuse = self.aux_kv_reuse_check.isChecked()
        self.config.aux_local_llm_kv_quantize = self.aux_kv_quant_check.isChecked()
        self.config.aux_local_llm_flash_attn = self.aux_flash_attn_check.isChecked()
        if invalid:
            # 状态栏提示一次；不打断流程（回退值是安全的默认）。
            self.status_label.setText(
                f"⚠ 非法配置已回退默认值：{'、'.join(invalid)}（输入框已复位）"
            )
            self._append_log(f"[cfg] invalid values fell back to defaults: {'; '.join(invalid)}")
        ws = self.workspace_edit.text().strip()
        if ws:
            self.config.workspace = ws
        self.config.ensure_workspace()
        kb = self.knowledge_base_edit.text().strip()
        if not kb:
            # Default to <workspace>/knowledge_base so RAG tools work out of
            # the box even when the user hasn't explicitly set a path.
            kb = os.path.join(self.config.workspace, "knowledge_base")
        self.config.knowledge_base = kb
        # 主模型模式（本地 / OpenAI 兼容接口）+ 本地类型与路径
        self.config.llm_provider = (
            "local" if self.main_mode_combo.currentText() == "本地模式" else "api")
        self.config.local_llm_backend = _LLM_TYPE_TO_BACKEND.get(
            self.main_type_combo.currentText(), "mlx")
        self.config.local_llm_model = self.local_llm_model_edit.text().strip()
        self.config.local_llm_mmproj_path = self.main_mmproj_edit.text().strip()
        self.config.local_llm_tokenizer_path = self.main_tokenizer_edit.text().strip()
        # 辅助模型（本地专用）
        self.config.aux_llm_enabled = self.aux_enabled_check.isChecked()
        self.config.aux_llm_provider = "local"
        self.config.aux_local_llm_backend = _LLM_TYPE_TO_BACKEND.get(
            self.aux_type_combo.currentText(), "mlx")
        self.config.aux_local_llm_model = self.aux_local_llm_model_edit.text().strip()
        self.config.aux_local_llm_mmproj_path = self.aux_mmproj_edit.text().strip()
        self.config.aux_local_llm_tokenizer_path = self.aux_tokenizer_edit.text().strip()
        # Embedding / Reranker：实现下拉 → (provider, backend)；模型名与本地路径分别落位
        emb_impl = self.embedding_impl_combo.currentText().strip()
        self.config.embedding_provider, self.config.local_embedding_backend = \
            _impl_to_provider_backend(emb_impl)
        # 仅 fastembed 模式写模型名（网络模型 id）；本地模式由「路径」决定模型，
        # 隐藏的模型名字段不参与落位，避免旧值覆盖配置（见 _sync_impl_fields）。
        if emb_impl == "fastembed":
            name = self.embedding_model_name_edit.text().strip()
            if name:
                self.config.rag_embedding_model = name
        self.config.local_embedding_model = self.embedding_path_edit.text().strip()
        rk_impl = self.reranker_impl_combo.currentText().strip()
        self.config.reranker_provider, self.config.local_reranker_backend = \
            _impl_to_provider_backend(rk_impl)
        if rk_impl == "fastembed":
            rname = self.reranker_model_name_edit.text().strip()
            if rname:
                self.config.rag_rerank_model = rname
        self.config.local_reranker_model = self.reranker_path_edit.text().strip()
        # TopN：reranker 之后保留的结果条数（rag_search_top_k）。先走统一数值校验
        # （非法值回退 5 并在状态栏提示），再夹紧到 1~10，与 rag_search 检索时的
        # clamp 上限一致，避免用户误填后检索被静默截断到 10。
        _num(self.reranker_topn_edit, "rag_search_top_k", 5, int, "TopN")
        self.config.rag_search_top_k = max(1, min(int(self.config.rag_search_top_k), 10))
        # 切片参数：语义切片开关 / 大小 / 重叠（单位 token）。重叠以显式 token 为
        # 准（关闭百分比驱动），使「重叠」输入直接生效，并随切片大小同步到所有
        # 文本分片环节（递归 / 语义 / 混合分片 + _clamp_chunk_budget 预算收口），
        # 避免脱节。取消「语义切片」时，chunk_documents 直接走确定性递归分片，
        # 不加载任何嵌入模型。
        self.config.rag_chunk_semantic = self.semantic_chunk_chk.isChecked()
        _num(self.chunk_size_edit, "rag_chunk_size", 800, int, "切片大小")
        _num(self.chunk_overlap_edit, "rag_chunk_overlap", 50, int, "重叠")
        self.config.rag_matryoshka_enabled = self.matryoshka_chk.isChecked()
        self.config.rag_binary_prefilter_enabled = self.bin_prefilter_chk.isChecked()
        try:
            _bin_top_save = int(self.bin_prefilter_top_combo.currentText())
        except (TypeError, ValueError):
            _bin_top_save = 200
        self.config.rag_binary_prefilter_top = (
            _bin_top_save if _bin_top_save in (100, 200, 500) else 200)
        # RAG 检索模式（三选一）+ 决策判定模式参数：显示标签 → 内部值，
        # 数值项夹紧到下拉允许的选项（与 config._migrate 归一一致）。
        self.config.rag_mode = _RAG_MODE_DISPLAY_TO_VALUE.get(
            self.rag_mode_combo.currentText().strip(), "vector")
        # 多库联合检索判定模式（两模式组开关镜像同一配置项，任读其一）
        self.config.rag_multi_decision_mode = (
            self.multi_decision_chk_vec.isChecked())
        self.config.rag_decision_model_backend = (
            _DECISION_BACKEND_DISPLAY_TO_VALUE.get(
                self.decision_backend_combo.currentText().strip(), "mlx-vlm"))
        self.config.rag_decision_model_path = self.decision_path_edit.text().strip()
        try:
            _dcoarse_save = int(self.decision_coarse_combo.currentText())
        except (TypeError, ValueError):
            _dcoarse_save = 50
        self.config.rag_decision_coarse_k = (
            _dcoarse_save if _dcoarse_save in (20, 50, 100) else 50)
        self.config.rag_decision_use_core_sentences = \
            self.decision_core_chk.isChecked()
        try:
            _dcore_save = int(self.decision_core_top_combo.currentText())
        except (TypeError, ValueError):
            _dcore_save = 3
        self.config.rag_decision_core_top = (
            _dcore_save if _dcore_save in (3, 5) else 3)
        try:
            _dtopn_save = int(self.decision_topn_combo.currentText())
        except (TypeError, ValueError):
            _dtopn_save = 5
        self.config.rag_decision_top_n = (
            _dtopn_save if _dtopn_save in (3, 5, 10) else 5)
        # 检索阅读模式（ColBERT）：不再有独立开关，严格跟随检索模式——
        # 极速检索模式 = 阅读模式开启；向量/决策模式 = 关闭。
        self.config.rag_reading_mode_enabled = (
            self.config.rag_mode == "fast")
        self.config.memory_system_enabled = self.memory_system_chk.isChecked()
        # RSI 总开关：勾选=启用（config.json 手调的 auto/on 原样保留，此前为
        # off 则补 auto=失败信号触发 + 显式指令）；取消=off（零开销）。
        _rsi_prev = str(
            getattr(self.config, "rsi_mode", "off") or "off").strip().lower()
        if self.rsi_enable_chk.isChecked():
            self.config.rsi_mode = (
                _rsi_prev if _rsi_prev in ("auto", "on") else "auto")
        else:
            self.config.rsi_mode = "off"
        self.config.rsi_k = int(self.rsi_k_spin.value())
        self.config.rag_embed_background = self.embed_bg_chk.isChecked()
        self.config.rag_reading_quant_bits = (
            2 if "2" in self.reading_quant_combo.currentText() else 4)
        try:
            coarse = int(self.reading_coarse_combo.currentText())
        except (TypeError, ValueError):
            coarse = 50
        self.config.rag_reading_coarse_k = (
            coarse if coarse in (10, 20, 50, 100) else 50)
        try:
            topn = int(self.reading_topn_combo.currentText())
        except (TypeError, ValueError):
            topn = 3
        self.config.rag_reading_top_n = topn if topn in (1, 3, 5) else 3
        self.config.rag_reading_use_ann = self.reading_ann_chk.isChecked()
        self.config.rag_reading_model_dir = self.reading_model_edit.text().strip()
        _num(self.reading_chunk_max_edit, "rag_reading_chunk_max", 3000,
             int, "阅读模式切片长度")
        _num(self.reading_chunk_min_edit, "rag_reading_chunk_min", 2500,
             int, "阅读模式最小切片")
        if self.config.rag_reading_chunk_max < 500:
            self.config.rag_reading_chunk_max = 3000
            self.reading_chunk_max_edit.setText("3000")
            invalid.append("阅读模式切片长度<500 → 3000")
        self.config.rag_reading_chunk_min = min(
            max(100, int(self.config.rag_reading_chunk_min)),
            int(self.config.rag_reading_chunk_max))
        _num(self.reading_threshold_edit, "rag_reading_semantic_threshold",
             0.55, float, "阅读模式语义阈值")
        self.config.rag_reading_semantic_threshold = min(
            0.55, max(0.15, float(self.config.rag_reading_semantic_threshold)))
        _num(self.reading_min_score_edit, "rag_reading_min_score",
             0.61, float, "阅读模式相关度门限")
        self.config.rag_reading_min_score = min(
            0.95, max(0.0, float(self.config.rag_reading_min_score)))
        # RAG 检索策略（知识图谱，spec 第八步）：下拉索引 → 策略名。
        _kg_map_rev = {0: "naive", 1: "local", 2: "global", 3: "hybrid", 4: "mix"}
        self.config.rag_kg_strategy = _kg_map_rev.get(
            self.kg_strategy_combo.currentIndex(), "naive")
        # 三元组抽取方案：下拉索引 → 内部值。
        _kg_ext_rev = {i: k for i, k in enumerate(_KG_EXTRACTOR_DISPLAY)}
        self.config.rag_kg_extractor = _kg_ext_rev.get(
            self.kg_extractor_combo.currentIndex(), "llm_raw")
        _dims_save = self.embedding_dims_combo.currentText().strip()
        self.config.rag_embedding_dims = (
            int(_dims_save) if _dims_save in ("128", "256", "512") else 256)
        self.config.rag_chunk_overlap_percent = 0.0
        # 知识图谱单片抽取上限：夹紧到安全区间（实体 1-200、关系 0-500、描述 10-2000）。
        _num(self.kg_max_entities_edit, "rag_kg_max_entities", 20, int, "单片实体上限")
        self.config.rag_kg_max_entities = min(max(self.config.rag_kg_max_entities, 1), 200)
        _num(self.kg_max_relations_edit, "rag_kg_max_relations", 50, int, "单片关系上限")
        self.config.rag_kg_max_relations = min(max(self.config.rag_kg_max_relations, 0), 500)
        _num(self.kg_max_desc_edit, "rag_kg_max_description_chars", 100, int,
             "描述字数上限")
        self.config.rag_kg_max_description_chars = min(
            max(self.config.rag_kg_max_description_chars, 10), 2000)
        self.config.rag_kg_glean_enabled = bool(self.kg_glean_chk.isChecked())
        # PDF 解析引擎（docling | marker | ovis）：显示标签 → 内部值。
        self.config.rag_pdf_engine = _PDF_DISPLAY_TO_VALUE.get(
            self.pdf_engine_combo.currentText().strip(), "docling")
        # 并发实例（rag_docling_pool_size，docling 转换器池）：下拉只有 1-6，仍夹紧兜底。
        try:
            _dl_pool = int(self.parse_concurrency_combo.currentText())
        except (TypeError, ValueError):
            _dl_pool = 1
        self.config.rag_docling_pool_size = min(max(_dl_pool, 1), 6)
        # OCR并发（rag_ocr_pool_size，RapidOCR 引擎池）：同样夹紧 1-6。
        try:
            _ocr_pool = int(self.ocr_concurrency_combo.currentText())
        except (TypeError, ValueError):
            _ocr_pool = 1
        self.config.rag_ocr_pool_size = min(max(_ocr_pool, 1), 6)
        # Apple Vision 识别级别：显示标签 → 内部值；非法值兜底 accurate。
        self.config.rag_ocr_vision_level = _OCR_VISION_DISPLAY_TO_VALUE.get(
            self.ocr_vision_combo.currentText().strip(), "accurate")
        # OCR 模型（OvisOCR2，#133）：实现/模型名/本地路径
        self.config.rag_ocr_engine = self.ocr_impl_combo.currentText().strip() or "mlx-vlm"
        # 模型名不暴露给 UI：保持 config 默认值（OvisOCR2-0.8B-MLX-4bit），
        # 避免用户手填拼错导致 OCR 模型加载失败。
        self.config.rag_ocr_model_path = self.ocr_path_edit.text().strip()
        self.config.rag_ocr_mmproj_path = self.ocr_mmproj_edit.text().strip()
        self.config.rag_ocr_tokenizer_path = self.ocr_tokenizer_edit.text().strip()

    def _rebuild_agent(self, rebuild_aux: bool = True) -> None:
        # 常驻 worker 持有旧 agent 引用：先让它退出循环，否则重建后用户再发
        # 消息会打进已 close 的旧 agent（MCP/httpx 已关）。应用配置只在空闲时
        # 可点（_set_controls_busy），所以线程此刻必然阻塞在 queue.get，
        # shutdown 的哨兵会让它立刻退出。
        old_worker = getattr(self, "_worker", None)
        if old_worker is not None:
            try:
                old_worker.shutdown()
            except Exception:
                pass
            if self._is_worker_running(old_worker):
                old_worker.wait(2000)
                # wait 返回 False 表示 2s 内未结束（agent 正卡在一个长工具
                # 调用里）。旧实现直接置 None：QThread 对象的 Python 引用消失，
                # 但底层线程仍在跑，下次「应用配置」又 spawn 一个——积累成
                # 孤儿线程列表，每个都持旧 agent 句柄。收进 _orphan_workers，
                # closeEvent 时再统一 wait（见 __init__ 注释）。
                if old_worker.isRunning():
                    self._orphan_workers.append(old_worker)
            self._worker = None
        self._gather_config_from_widgets()
        # 工作区可能已切换：定时任务文件跟着 workspace 走（路径未变则 no-op）。
        if getattr(self, "_scheduler", None) is not None:
            try:
                self._scheduler.reconfigure(self.config.workspace)
            except Exception as e:
                self._append_log(f"[scheduler] ⚠ 切换工作区失败: {e}")
        # 配置可能改了 PDF 引擎 / OvisOCR2 模型——重新注入 RAG 层（与 __init__
        # 的同款调用保持一致，否则改设置要重启应用才生效）。
        try:
            from agent.rag import engine as _rag_engine_mod
            _rag_engine_mod.set_pdf_engine(
                getattr(self.config, "rag_pdf_engine", "docling"))
            _rag_engine_mod.set_ovis_model_config(
                getattr(self.config, "rag_ocr_engine", "mlx-vlm"),
                getattr(self.config, "rag_ocr_model_name", "OvisOCR2-0.8B-MLX-4bit"),
                getattr(self.config, "rag_ocr_model_path", ""),
                getattr(self.config, "rag_ocr_mmproj_path", ""),
                getattr(self.config, "rag_ocr_tokenizer_path", ""),
            )
            from agent.rag.docling_parser import set_ocr_scale_config
            set_ocr_scale_config(
                base=getattr(self.config, "rag_ocr_scale_base", 2.0),
                dynamic=getattr(self.config, "rag_ocr_scale_dynamic", False),
                table=getattr(self.config, "rag_ocr_scale_table", 2.5),
                vision_level=getattr(self.config, "rag_ocr_vision_level", "accurate"),
            )
            # OCR 引擎池 + docling 转换器池（UI「OCR并发」/「并发实例」）：此前主应用
            # 路径漏了 set_ocr_config，导致改 OCR 并发数只能靠重启生效；这里补齐，
            # 与 __init__ / 转换工具前置注入保持一致。
            from agent.rag import parsers as _rag_parsers
            _rag_parsers.set_ocr_config(self.config)
            from agent.rag.docling_parser import set_docling_pool_size
            set_docling_pool_size(getattr(self.config, "rag_docling_pool_size", 1))
        except Exception:
            pass
        # 重建会换掉主模型，先把主按钮复位为「加载模型」未就绪态，待后台预加载
        # 成功后再置绿（仅当按钮已创建时操作）。仅重载主模型时（rebuild_aux=False
        # ）保留辅助模型：aux client 与已加载权重都不动，按钮态也保持不变。
        if getattr(self, "load_main_btn", None) is not None:
            self._mark_model_unloaded("main")
            if rebuild_aux:
                self._mark_model_unloaded("aux")
        # Shut down the old agent's resources (MCP subprocesses, httpx client)
        # before replacing it — otherwise each "应用配置" click leaks a set of
        # MCP server subprocesses and an open httpx connection.
        old_agent = getattr(self, "_agent", None)
        if old_agent is not None:
            try:
                old_agent.close()
            except Exception:
                pass
            try:
                old_agent.tools.shutdown()
            except Exception:
                pass
        old_llm = getattr(self, "_llm", None)
        if old_llm is not None:
            try:
                old_llm.close()
            except Exception:
                pass
        # 辅助模型同样需要在重建前关闭，否则每次「加载/应用」都泄漏一份权重。
        # 仅重载主模型时（rebuild_aux=False）保留 aux——不关权重、不置空引用。
        old_aux = getattr(self, "_aux_llm", None)
        if old_aux is not None and rebuild_aux:
            try:
                old_aux.close()
            except Exception:
                pass
        # 构造失败时必须把两个引用都清空：旧的 agent 已经被 tools.shutdown()
        # （MCP 子进程已杀、RAG 引擎已关），旧的 llm 也 close() 了。若把引用
        # 留着，用户照常点「发送」会得到一个半死的 agent —— MCP 工具全部
        # Unknown tool、RAG 工具静默消失、LLM 调用抛
        # "Cannot send a request, as the client has been closed."。
        self._agent = None
        self._llm = None
        if rebuild_aux:
            self._aux_llm = None
        try:
            # 主 LLM：按 config.llm_provider 选择网络 API 或本地加载（工厂路由）。
            from ..local.factory import (
                build_llm_client, build_aux_llm_client, configure_local_models,
            )
            configure_local_models(self.config)  # 同步 embedding/reranker provider
            new_llm = build_llm_client(self.config)
            new_agent = Agent(llm=new_llm, config=self.config, callbacks=self._callbacks)
            new_agent.max_iterations = self.config.max_iterations
            # 辅助模型（本地）：用于事实抽取等轻量子任务。加载失败不影响主流程。
            # 未勾选「启用」时完全不构建——启动/应用配置/发送触发重建都不误启动
            # （client 本身惰性加载权重，但草稿解码接线也会一并跳过）。
            if rebuild_aux:
                chk = getattr(self, "aux_enabled_check", None)
                aux_enabled = bool(chk.isChecked()) if chk is not None else bool(
                    getattr(self.config, "aux_llm_enabled", False))
                if not aux_enabled:
                    logger.info("辅助模型未启用（启用勾选框未勾选），跳过构建")
                    new_aux = None
                else:
                    try:
                        new_aux = build_aux_llm_client(self.config)
                    except Exception as aux_err:
                        logger.warning("辅助模型加载失败（不影响主流程）: %s", aux_err)
                        new_aux = None
                new_agent.aux_llm = new_aux
                self._aux_llm = new_aux
                # 主模型复用已加载的辅助模型当投机解码草稿（不另起权重）。
                if new_aux is not None:
                    new_llm.set_draft_source(new_aux)
            else:
                # 仅重载主模型：复用已加载的辅助模型 client（含权重）与按钮态，
                # 不销毁、不重置；新主 client 指向同一个 aux，草稿解码继续可用。
                new_agent.aux_llm = self._aux_llm
                if self._aux_llm is not None:
                    new_llm.set_draft_source(self._aux_llm)
        except Exception as e:
            self._on_error(f"无法创建 agent: {e}")
            # 保持 None：_on_send 会给出明确提示，而不是用一个坏掉的 agent。
            return
        self._llm = new_llm
        self._agent = new_agent
        self._update_context_usage()
        # 重建成功 → 强杀标志复位：旧实现一次强杀后该标志恒为 True，之后
        # 每次退出都跳过 tools.shutdown()/agent.close()，泄漏 MCP 子进程与
        # httpx 连接池（关闭路径被永久短路）。新 agent 是全新实例，锁无残留。
        self._worker_terminated = False

    # ------------------------------------------------------------------
    # config actions
    # ------------------------------------------------------------------
    def _save_config_or_warn(self) -> bool:
        """配置落盘失败必须可见，并回滚内存快照，避免“显示成功但未保存”。"""
        snapshot = getattr(self, "_config_before_gather", None)
        if snapshot is None:
            snapshot = copy.deepcopy(self.config)
        try:
            self.config.save(CONFIG_PATH)
            self._config_before_gather = None
            return True
        except Exception as e:
            self.config = snapshot
            self._config_before_gather = None
            logger.warning("保存配置失败: %s", e)
            QMessageBox.warning(self, "保存失败", f"{type(e).__name__}: {e}")
            return False

    def _show_trace(self) -> None:
        """只读查看当天 trace 尾部（审计入口，不修改任何内容）。"""
        from datetime import datetime
        from pathlib import Path

        path = Path(self.config.workspace) / "logs" / (
            f"trace-{datetime.now().strftime('%Y-%m-%d')}.jsonl")
        dlg = QDialog(self)
        dlg.setWindowTitle("结构化 Trace")
        dlg.resize(900, 600)
        layout = QVBoxLayout(dlg)
        view = QPlainTextEdit(dlg)
        view.setReadOnly(True)
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[-500:]
            view.setPlainText("\n".join(lines) or "(今日暂无 trace 事件)")
        except OSError:
            view.setPlainText("(今日暂无 trace 文件)")
        layout.addWidget(view)
        dlg.exec()

    def _trace_ui(self, event: str, **fields) -> None:
        """UI 生命周期事件进同一条 trace 流（旁路，绝不影响 UI）。"""
        try:
            from ..trace import get_tracer
            get_tracer(
                self.config.workspace,
                bool(getattr(self.config, "trace_enabled", True)),
            ).emit(event, **fields)
        except Exception:
            pass

    def _on_restore_config(self) -> None:
        """从最近一次配置备份恢复磁盘文件并重载 UI。"""
        from agent.config import AgentConfig

        backups = AgentConfig.list_config_backups(self.CONFIG_PATH)
        if not backups:
            QMessageBox.information(self, "恢复配置", "没有可用的配置备份。")
            return
        answer = QMessageBox.question(
            self, "恢复配置",
            f"恢复最近一次配置备份？\n{backups[-1]}\n\n当前磁盘配置会被覆盖。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        if not AgentConfig.restore_config_backup(self.CONFIG_PATH, backups[-1]):
            QMessageBox.warning(self, "恢复配置", "恢复失败，原文件未改动。")
            return
        restored = AgentConfig.load(self.CONFIG_PATH)
        self.config = restored
        self._apply_config_to_widgets()
        QMessageBox.information(self, "恢复配置", "配置备份已恢复并重载到界面。")

    def _on_apply_config(self) -> None:
        # Guard: if the agent is currently running, rebuilding would shut down
        # the old agent's tools/MCP/httpx mid-execution, causing the running
        # AgentWorker to crash when its next tool call hits destroyed tools.
        # The user must wait for the current turn to finish (or stop it first).
        if self._busy:
            QMessageBox.warning(
                self, "正在运行",
                "Agent 正在运行，请先点击「终止对话」停止当前任务，再应用配置。",
            )
            return
        if self._warming:
            # 旧实现此处只查 _busy：预热期应用配置 → _rebuild_agent 替换
            # agent/worker 却不复位 _warming，发送按钮永久禁用（只能重载
            # 模型解套）。与加载/卸载同款拒绝，等 warmup_done 自动解锁。
            QMessageBox.warning(
                self, "正在预热",
                "主模型正在预热，请稍候再应用配置。")
            return
        # 先收集控件再保存：旧实现先 save 再 rebuild（rebuild 内部才 gather），
        # 新填的配置不写盘，重启后回旧值。
        self._gather_config_from_widgets()
        if not self._save_config_or_warn():
            return
        self._trace_ui("config_apply", model=self.config.model,
                       base_url=self.config.base_url,
                       rag_mode=self.config.rag_mode)
        self._rebuild_agent()
        self._append_log(f"[cfg] applied: {self.config.base_url} model={self.config.model}")
        self.status_label.setText("配置已应用")

    def _on_pick_workspace(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择工作目录", self.config.workspace)
        if d:
            self.workspace_edit.setText(d)

    def _on_pick_knowledge_base(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择知识库目录", self.config.knowledge_base or self.config.workspace)
        if d:
            self.knowledge_base_edit.setText(d)

    @staticmethod
    def _is_worker_running(worker) -> bool:
        """``worker.isRunning()`` that tolerates an already-deleted QThread.

        Workers are cleaned up with ``deleteLater``, so a stale reference can
        point at a QThread whose C++ object is gone — calling ``isRunning()``
        on it raises ``RuntimeError: wrapped C/C++ object has been deleted``
        and would take down the click handler.
        """
        if worker is None:
            return False
        try:
            return bool(worker.isRunning())
        except RuntimeError:
            return False

    # ------------------------------------------------------------------
    # 向量去重（清理内容完全相同的重复向量，保留每组最早入库的一份）
    # ------------------------------------------------------------------
    def _on_dedup_vectors(self) -> None:
        """全局向量去重（所有启用分区）。"""
        self._dedup_vectors_impl(partition="")

    def _on_dedup_partition(self, row: Dict[str, Any]) -> None:
        """分区行向量去重：先落盘分区配置，再仅对该分区去重。"""
        name = (row.get("name_edit").text().strip()
                if row.get("name_edit") is not None else "")
        self._gather_partitions()
        if not self._save_config_or_warn():
            return
        self._dedup_vectors_impl(partition=name or None)

    def _dedup_vectors_impl(self, partition: Optional[str] = None) -> None:
        if self._current_rag_mode() == "fast":
            QMessageBox.information(
                self, "检索阅读模式",
                "检索阅读模式使用独立的 ColBERT 三表索引，重复文件已在同步"
                "阶段按内容去重；「向量去重」按钮只处理普通向量库，当前无需执行。")
            return
        if self._is_worker_running(self._dedup_worker):
            logger.warning("向量去重正在进行，忽略重复请求")
            return
        if self._is_worker_running(self._sync_worker):
            QMessageBox.information(self, "提示", "知识同步正在进行，请先完成或停止同步再执行向量去重。")
            return
        scope = partition or "所有启用分区"
        ret = QMessageBox.question(
            self, "向量去重",
            f"将扫描【{scope}】向量库中内容完全相同的向量，每组只保留最早入库的一份，"
            "其余删除。\n\n用于清理不同目录下同一本书等原因造成的重复向量，"
            "降低检索噪声。\n\n此操作不可撤销，确定继续？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ret != QMessageBox.StandardButton.Yes:
            return
        self._dedup_worker = VectorDedupWorker(self.config, partition=partition or "")
        self._dedup_worker.dedup_log.connect(self._on_dedup_log)
        self._dedup_worker.dedup_progress.connect(self._on_dedup_progress)
        self._dedup_worker.dedup_finished.connect(self._on_dedup_finished)
        self._dedup_worker.dedup_failed.connect(self._on_dedup_failed)
        # deleteLater 必须挂 QThread 内建 finished（run() 返回后触发），
        # 挂在自定义信号上会在 run() 执行途中销毁线程对象。
        self._dedup_worker.finished.connect(self._dedup_worker.deleteLater)
        self.dedup_vectors_btn.setEnabled(False)
        self._set_kb_sync_state(enabled=False)
        self.progress.setRange(0, 0)      # busy 态（总数未知）
        self.progress.setFormat("向量去重扫描中…")
        self._dedup_worker.start()
        logger.info("向量去重已启动: kb=%s partition=%s",
                    self.config.knowledge_base, scope)

    def _on_dedup_log(self, line: str) -> None:
        self._append_log(line)

    def _on_dedup_progress(self, cur: int, total: int, msg: str) -> None:
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(cur)
        self.status_label.setText(msg)

    def _on_dedup_finished(self, stats: dict) -> None:
        self.dedup_vectors_btn.setEnabled(True)
        self._set_kb_sync_state(enabled=True)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setFormat("%p%")
        # 清引用：worker 已挂 deleteLater，C++ 对象随后被销毁，继续持有
        # 会让 closeEvent 里的 isRunning() 抛 RuntimeError。
        self._dedup_worker = None
        scanned = int(stats.get("scanned", 0))
        groups = int(stats.get("groups", 0))
        removed = int(stats.get("removed", 0))
        self.status_label.setText("向量去重完成")
        logger.info("向量去重完成: 扫描 %d 条, %d 组重复, 删除 %d 条",
                    scanned, groups, removed)
        if removed:
            QMessageBox.information(
                self, "向量去重完成",
                f"扫描 {scanned} 条向量，发现 {groups} 组内容完全相同的重复，\n"
                f"已删除 {removed} 条（每组保留最早入库的一份）。")
        else:
            QMessageBox.information(
                self, "向量去重完成",
                f"扫描 {scanned} 条向量，未发现内容完全相同的重复。")

    def _on_dedup_failed(self, error: str) -> None:
        self.dedup_vectors_btn.setEnabled(True)
        self._set_kb_sync_state(enabled=True)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setFormat("%p%")
        self._dedup_worker = None
        self.status_label.setText("向量去重失败")
        logger.warning("向量去重失败: %s", error[:300])
        QMessageBox.critical(self, "向量去重失败", error[:500])

    def _set_kb_sync_state(self, text=None, enabled=None) -> None:
        """刷新「同步所有」按钮状态：顶栏快捷按钮 + 设置区按钮两处保持一致。

        两处默认文案不同（顶栏「知识同步」/ 设置区「同步所有」），故恢复时
        各自回到自己的默认标签；进行中的临时文案（检查依赖…/同步中…）一致。
        同时联动各分区行的「同步 / 停止 / 去重」按钮。按钮尚未创建时安全跳过。
        """
        for btn, default in ((getattr(self, "sync_knowledge_btn", None), "同步所有"),
                             (getattr(self, "kb_sync_btn", None), "知识同步")):
            if btn is None:
                continue
            if enabled is not None:
                btn.setEnabled(enabled)
            btn.setText(default if text is None else text)
        # 分区行内的「同步 / 停止同步 / 向量去重」随全局同步状态联动：
        # 同步进行中 → 行内同步/去重禁用、停止同步启用；结束后反之。
        for row in getattr(self, "_partition_rows", []):
            sb = row.get("sync_btn")
            if sb is not None:
                sb.setEnabled(bool(enabled) if enabled is not None else True)
            db = row.get("dedup_btn")
            if db is not None:
                db.setEnabled(bool(enabled) if enabled is not None else True)
            xb = row.get("stop_btn")
            if xb is not None:
                xb.setEnabled(not bool(enabled) if enabled is not None else False)

    def _on_sync_knowledge(self, force: bool = False,
                           partition: Optional[str] = None,
                           partition_path: Optional[str] = None) -> None:
        """同步知识：主按钮 = 全部启用分区；分区行「同步」= 仅该分区。"""
        if self._is_worker_running(self._sync_worker):
            logger.warning("Sync already running, ignoring duplicate request")
            return
        if self._is_worker_running(self._deps_worker):
            logger.warning("Deps check already running, ignoring duplicate request")
            return
        # 与 agent 运行互斥：ingest 与 agent 的 rag_search 共享同一 LanceDB
        # 向量表，并发时一边写一边读会撞上「table modified during query」
        # 的 RuntimeError；engine 的 _ingest_lock 只串行化 ingest 之间，挡
        # 不住 agent 的检索。agent 繁忙时直接拒绝并提示先终止对话。
        if self._busy:
            QMessageBox.warning(
                self, "Agent 运行中",
                "Agent 正在执行（可能正在检索知识库）。请先「终止对话」后再"
                "同步，避免 ingest 与检索同时操作向量表。")
            return
        # 分区行同步：分区名/源目录以行内值为准（config 可能尚未保存）
        if partition is not None:
            self._gather_partitions()
            kb = partition_path or partition
        else:
            # 主界面「知识同步」= 一键同步**所有**启用知识库：先收集分区行
            # 当前配置（新增/改名/启用状态即时生效，无需先点「应用配置」），
            # 再交由 SyncKnowledgeWorker 调 engine.ingest()（partition=""）
            # 循环同步全部启用分区。
            self._gather_partitions()
            kb = self.knowledge_base_edit.text().strip()
            if not kb:
                QMessageBox.warning(self, "缺少知识库", "请先选择知识库目录")
                return
        ws = self.workspace_edit.text().strip() or os.path.expanduser("~/.base-agent/workspace")
        # 让知识同步区的 Embedding / Reranker 选择即时生效：把当前下拉与路径
        # 收敛进 config 并同步到 vector_store 的 provider 开关（否则需先点
        # 「应用配置/加载模型」才能让新建向量库用上所选实现）。
        try:
            self._gather_config_from_widgets()
            from ..local.factory import configure_local_models
            configure_local_models(self.config)
        except Exception as e:
            logger.warning("同步前应用 Embedding/Reranker 设置失败: %s", e)
        logger.info("Knowledge sync triggered: kb=%s workspace=%s force=%s "
                    "partition=%s", kb, ws, force, partition)
        self._sync_active = True
        # Step 1: check dependencies before starting sync
        self._set_kb_sync_state("检查依赖…", False)
        # Enable stop-sync during the deps-check phase too so the user can
        # abort the whole pipeline before sync even starts.
        self.stop_sync_btn.setEnabled(True)
        self.status_label.setText("正在检查依赖…")
        self.progress.setRange(0, 0)
        self._pending_sync_ws = ws
        self._pending_sync_kb = kb
        self._pending_sync_force = force
        self._pending_sync_partition = partition
        logger.info("UI: starting sync — kb=%s force=%s partition=%s",
                    kb, force, partition)
        label = f"[{partition}] " if partition else ""
        self._append_log(f"[rag] ────────── 开始知识库同步{label}──────────")
        self._deps_worker = InstallDepsWorker(kb)
        self._deps_worker.progress.connect(self._on_deps_progress)
        self._deps_worker.deps_finished.connect(self._on_deps_finished)
        # deleteLater 必须挂到 QThread 内建的 finished（run() 返回后触发），
        # 挂在自定义信号上会在 run() 执行途中销毁线程对象。
        self._deps_worker.finished.connect(self._deps_worker.deleteLater)
        # worker 引用也只在 built-in finished（run() 已返回）时清理。
        # deps_finished 是 run() 内部 emit 的自定义信号，槽里把
        # self._deps_worker 置 None 会让最后的 Python 引用归零 → sip 立刻
        # 析构**仍在运行**的 C++ QThread → qFatal → SIGABRT（2026-10-26
        # 崩溃报告实证：PyObject_SetAttr → subtype_dealloc → QThread::~QThread）。
        self._deps_worker.finished.connect(self._on_deps_thread_finished)
        self._deps_worker.start()

    # ------------------------------------------------------------------
    # 知识图谱构建（spec 第九步）
    # ------------------------------------------------------------------

    def _on_build_kg(self) -> None:
        """「构建知识图谱」按钮：后台 KGBuilder（辅助模型抽取实体/关系）。"""
        if self._current_rag_mode() == "fast":
            QMessageBox.information(
                self._front_dialog(), "检索阅读模式",
                "检索阅读模式使用独立的 ColBERT 三表索引，目前未适配知识图谱"
                "构建。\n请切换到向量检索 / 决策判定模式并同步后再构建知识图谱。")
            return
        if getattr(self, "_kg_worker", None) is not None and self._kg_worker.isRunning():
            QMessageBox.information(self._front_dialog(), "构建中", "知识图谱正在构建中，请等待完成或取消。")
            return
        if getattr(self, "_sync_active", False):
            QMessageBox.warning(self._front_dialog(), "同步进行中", "知识库同步进行中，请等同步完成后再构建知识图谱。")
            return
        if getattr(self, "_busy", False):
            QMessageBox.warning(
                self._front_dialog(),
                "Agent 运行中",
                "Agent 正在执行（可能正在检索知识库）。请先「终止对话」后再构建。")
            return
        kb = self.knowledge_base_edit.text().strip()
        ws = self.workspace_edit.text().strip() or os.path.expanduser("~/.base-agent/workspace")
        if not kb:
            QMessageBox.warning(self._front_dialog(), "缺少知识库", "请先选择知识库目录")
            return
        # LLM 两种抽取方案：优先辅助模型；不可用时回退主模型（isolated KV），
        # 并弹框提醒用户响应会变慢。GLiNER 方案不依赖 LLM，跳过该判断。
        _kg_ext_rev = {i: k for i, k in enumerate(_KG_EXTRACTOR_DISPLAY)}
        _kg_scheme = _kg_ext_rev.get(self.kg_extractor_combo.currentIndex(), "llm_raw")
        fallback_client = None
        if _kg_scheme != "gliner" and not bool(
                getattr(self.config, "aux_llm_enabled", False)):
            fallback_client = getattr(self, "_llm", None)
            if fallback_client is None:
                QMessageBox.warning(
                    self._front_dialog(),
                    "需要辅助模型",
                    "知识图谱抽取需要辅助模型，且当前主模型也不可用。\n"
                    "请在「辅助模型（本地专用）」区域启用并加载（建议 ≥4B），\n"
                    "或确保主模型已连接，或切换为 GLiNER 方案。")
                return
            QMessageBox.information(
                self._front_dialog(),
                "辅助模型不可用",
                "因辅助模型不可用，将使用主模型进行知识图谱抽取，"
                "抽取期间系统响应会变慢，敬请谅解。\n\n"
                "（抽取使用隔离 KV，不污染当前对话；如需更快，可在\n"
                "「辅助模型」区域启用并加载后再构建，或切换 GLiNER 方案。）")
        try:
            self._gather_config_from_widgets()
            from ..local.factory import configure_local_models
            configure_local_models(self.config)
        except Exception as e:
            logger.warning("构建前应用配置失败: %s", e)
        self._append_log("[kg] ────────── 开始构建知识图谱 ──────────")
        self.kg_build_btn.setEnabled(False)
        self.kg_status_label.setText("状态: 构建中…")
        self._kg_worker = BuildKGWorker(
            ws, kb, config=self.config, fallback_main_client=fallback_client,
            notice_shown=fallback_client is not None)   # 主线程已弹过则不重复
        self._kg_worker.kg_progress.connect(self._on_kg_progress)
        self._kg_worker.kg_finished.connect(self._on_kg_finished)
        self._kg_worker.kg_failed.connect(self._on_kg_failed)
        self._kg_worker.kg_fallback_notice.connect(self._on_kg_fallback_notice)
        # deleteLater / 引用清理挂 built-in finished（run() 返回后触发）。
        self._kg_worker.finished.connect(self._kg_worker.deleteLater)
        self._kg_worker.finished.connect(self._on_kg_thread_finished)
        self._log_poll_timer.start()
        self._kg_worker.start()

    def _on_consolidate_kg(self) -> None:
        """「实体消歧」按钮：对库内现有实体做语义向量消歧（无需辅助模型）。"""
        if self._current_rag_mode() == "fast":
            QMessageBox.information(
                self._front_dialog(), "检索阅读模式",
                "检索阅读模式未适配知识图谱，实体消歧暂不可用。")
            return
        if getattr(self, "_kg_worker", None) is not None and self._kg_worker.isRunning():
            QMessageBox.information(self._front_dialog(), "操作进行中", "知识图谱操作正在进行中，请等待完成或取消。")
            return
        if getattr(self, "_sync_active", False):
            QMessageBox.warning(self._front_dialog(), "同步进行中", "知识库同步进行中，请等同步完成后再执行实体消歧。")
            return
        if getattr(self, "_busy", False):
            QMessageBox.warning(
                self._front_dialog(),
                "Agent 运行中",
                "Agent 正在执行（可能正在检索知识库）。请先「终止对话」后再消歧。")
            return
        kb = self.knowledge_base_edit.text().strip()
        ws = self.workspace_edit.text().strip() or os.path.expanduser("~/.base-agent/workspace")
        if not kb:
            QMessageBox.warning(self._front_dialog(), "缺少知识库", "请先选择知识库目录")
            return
        try:
            self._gather_config_from_widgets()
            from ..local.factory import configure_local_models
            configure_local_models(self.config)
        except Exception as e:
            logger.warning("消歧前应用配置失败: %s", e)
        self._append_log("[kg] ────────── 开始实体语义消歧 ──────────")
        self.kg_build_btn.setEnabled(False)
        self.kg_dedup_btn.setEnabled(False)
        self.kg_status_label.setText("状态: 消歧中…")
        # 与构建共用 _kg_worker 槽位 + 同一组信号槽（_poll_sync_logs 也读它）。
        self._kg_worker = ConsolidateKGWorker(ws, kb, config=self.config)
        self._kg_worker.kg_progress.connect(self._on_kg_progress)
        self._kg_worker.kg_finished.connect(self._on_kg_finished)
        self._kg_worker.kg_failed.connect(self._on_kg_failed)
        self._kg_worker.finished.connect(self._kg_worker.deleteLater)
        self._kg_worker.finished.connect(self._on_kg_thread_finished)
        self._log_poll_timer.start()
        self._kg_worker.start()

    def _on_kg_thread_finished(self) -> None:
        self._kg_worker = None

    def _on_kg_progress(self, done: int, total: int, msg: str) -> None:
        if done == 0 or done >= total:
            self._append_log(f"[kg] {msg}")
        kind = getattr(self._kg_worker, "kind", "build") if self._kg_worker else "build"
        verb = "消歧中" if kind == "consolidate" else "构建中"
        if total > 0 and done > 0:
            pct = done * 100 // total
            self.kg_status_label.setText(f"状态: {verb} {done}/{total} ({pct}%)")
        else:
            self.kg_status_label.setText(f"状态: {msg}")

    def _on_kg_finished(self, stats: dict) -> None:
        self.kg_build_btn.setEnabled(True)
        self.kg_dedup_btn.setEnabled(True)
        if "graph" not in stats and "scanned" in stats:
            # 语义消歧（ConsolidateKGWorker）结果：无 graph/chunks 键。
            self.kg_status_label.setText(
                f"状态: 消歧完成（扫描 {stats.get('scanned', 0)} / "
                f"合并 {stats.get('merged', 0)}）")
            self._append_log(
                f"[kg] ✅ 消歧完成：扫描 {stats.get('scanned', 0)} 个实体，"
                f"合并 {stats.get('merged', 0)} 次"
                f"（相似度阈值 {stats.get('threshold', 0)}），图快照已重建")
        else:
            g = stats.get("graph") or {}
            self.kg_status_label.setText(
                f"状态: 已构建（实体 {g.get('nodes', 0)} / 关系 {g.get('edges', 0)}）")
            merged = stats.get("merged_entities", 0)
            self._append_log(
                f"[kg] ✅ 完成：切片 {stats.get('chunks', 0)}，实体 {g.get('nodes', 0)}，"
                f"关系 {g.get('edges', 0)}，向量 {stats.get('vectors', 0)}，"
                f"消歧合并 {merged} 次，耗时 {stats.get('elapsed', 0)}s")
        self._refresh_kg_status()

    def _front_dialog(self) -> QWidget:
        """KG 弹窗的父级：优先挂到当前可见的配置/日志窗口。

        「构建知识图谱」「实体消歧」按钮都在配置面板（ConfigDialog）里，
        若弹窗父级是主窗口而配置窗口又开着，macOS 上弹窗会被压在配置窗口
        后面——用户视角就是「点了没反应」。挂到最前面的窗口保证可见。
        """
        for w in (getattr(self, "_config_dialog", None),
                  getattr(self, "_log_window", None)):
            if w is not None and w.isVisible():
                return w
        return self

    def _on_kg_fallback_notice(self) -> None:
        """worker 线程发现辅助模型构建失败、改走主模型时提醒用户（主线程弹框）。"""
        QMessageBox.information(
            self._front_dialog(),
            "辅助模型不可用",
            "因辅助模型不可用，将使用主模型进行知识图谱抽取，"
            "抽取期间系统响应会变慢，敬请谅解。\n\n"
            "（抽取使用隔离 KV，不污染当前对话。）")

    def _on_kg_failed(self, error: str) -> None:
        self.kg_build_btn.setEnabled(True)
        self.kg_dedup_btn.setEnabled(True)
        kind = getattr(self._kg_worker, "kind", "build") if self._kg_worker else "build"
        self.kg_status_label.setText("状态: 消歧失败" if kind == "consolidate" else "状态: 构建失败")
        self._append_log(f"[kg] ❌ {error}")
        # 失败原因不能只写日志窗口（可能没打开）：弹窗明示，避免「没反应」的观感。
        QMessageBox.critical(
            self._front_dialog(),
            "实体消歧失败" if kind == "consolidate" else "知识图谱构建失败",
            error)
        self._refresh_kg_status()

    def _refresh_kg_status(self) -> None:
        """打开面板/构建结束时刷新 KG 状态标签（无引擎实例，轻量查 SQLite）。"""
        try:
            from ..rag.kg.builder import kg_dir_for, snapshot_path_for
            from ..rag.kg.storage import KGStore
            kb = self.knowledge_base_edit.text().strip()
            ws = self.workspace_edit.text().strip() or os.path.expanduser("~/.base-agent/workspace")
            # 与 RAGEngine.__init__ 一致：rag_dir = <workspace>/rag。
            rag_dir = os.path.join(ws, "rag")
            if not os.path.isdir(kg_dir_for(rag_dir)):
                self.kg_status_label.setText("状态: 未构建")
                return
            kg = KGStore(kg_dir_for(rag_dir))
            try:
                counts = kg.counts()
            finally:
                kg.close()
            snap = snapshot_path_for(rag_dir)
            built = os.path.isfile(snap)
            if counts["entities"]:
                self.kg_status_label.setText(
                    f"状态: {'已构建' if built else '未完成'}"
                    f"（实体 {counts['entities']} / 关系 {counts['relationships']}）")
            else:
                self.kg_status_label.setText("状态: 未构建")
        except Exception as e:
            logger.debug("KG 状态刷新失败: %s", e)
            self.kg_status_label.setText("状态: 未知")

    def _on_deps_thread_finished(self) -> None:
        """QThread 内建 finished（run() 已返回）——此刻清 worker 引用才安全。"""
        self._deps_worker = None

    def _on_deps_progress(self, msg: str) -> None:
        self.status_label.setText(msg)
        self._append_log(f"[deps] {msg}")

    def _on_deps_finished(self, report) -> None:
        # 注意：这里**不能**置 self._deps_worker = None——deps_finished 是
        # run() 内部 emit 的，此刻 C++ 线程多半还活着；引用由
        # _on_deps_thread_finished（built-in finished）统一清理。
        # 检查用户是否在依赖检查期间点击了停止同步
        if self._deps_cancelled:
            self._deps_cancelled = False
            logger.info("Deps check finished but user cancelled — aborting sync")
            # 必须复位：_sync_active 是 _set_controls_busy 的开关，漏复位会让
            # 同步按钮从此永久脱离 busy 管理（不随 agent 忙闲翻转）。下面两个
            # 提前 return 是同一条路径，一并处理。
            self._sync_active = False
            self._set_kb_sync_state(enabled=True)
            self.stop_sync_btn.setEnabled(False)
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.status_label.setText("已取消同步")
            self._append_log("[rag] 已取消同步")
            return
        if report is not None and report.has_blocking:
            # Required deps still missing after auto-install attempt
            logger.warning("Deps check: blocking dependencies missing, aborting sync")
            self._sync_active = False
            self._set_kb_sync_state(enabled=True)
            self.stop_sync_btn.setEnabled(False)
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.status_label.setText("依赖缺失，无法同步")
            QMessageBox.critical(
                self, "依赖缺失",
                f"以下必要依赖未能自动安装，请手动安装后重试：\n\n{report.summary()}"
            )
            return
        if report is None:
            # worker 的 None 只有「用户取消」一种正常语义（上面已处理）；
            # ensure_dependencies 抛异常时也 emit None。依赖状态未知/缺失时
            # 绝不能照常启动 RAG 同步——那会在缺 lancedb/fastembed 的环境里
            # 跑引擎，产生难懂的二次异常并吞掉真正的失败原因。
            logger.error("Deps check failed with an exception — aborting sync")
            self._sync_active = False
            self._set_kb_sync_state(enabled=True)
            self.stop_sync_btn.setEnabled(False)
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.status_label.setText("依赖检查失败")
            QMessageBox.critical(
                self, "依赖检查失败",
                "依赖检查过程中出现异常，无法确认解析依赖是否可用。\n"
                "请查看日志面板中的错误信息，修复后重试。"
            )
            return

        # Step 2: start sync
        # pending 快照一次性消费：本方法只会由 deps worker（_on_sync_knowledge
        # 启动）触发，但残留的旧值若不被清掉，后续路径读到的是过期意图。
        ws = getattr(self, "_pending_sync_ws", "")
        kb = getattr(self, "_pending_sync_kb", "")
        force = getattr(self, "_pending_sync_force", False)
        partition = getattr(self, "_pending_sync_partition", "") or ""
        self._pending_sync_ws = ""
        self._pending_sync_kb = ""
        self._pending_sync_force = False
        self._pending_sync_partition = ""
        if not ws or not kb:
            self._set_kb_sync_state(enabled=True)
            self.stop_sync_btn.setEnabled(False)
            # 防御分支同样要复位不确定态进度条——_on_sync_knowledge 已把它设
            # 为 setRange(0,0)，不恢复的话进度条会永久转圈。
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.status_label.setText("未选择知识库目录")
            return
        self._set_kb_sync_state("同步中…")
        self.status_label.setText("正在同步知识库…")
        self.progress.setRange(0, 0)
        # stop_sync_btn stays enabled (it was enabled in _on_sync_knowledge)
        # so the user can cancel mid-sync.
        self._append_log("[rag] 依赖检查完成，启动同步引擎...")
        # 同步期间临时禁用 QSignalLogHandler 的 RAG 日志过滤，
        # 避免 QSignalLogHandler 和 _poll_sync_logs 同时操作 log_view
        # 导致的并发崩溃。RAG 日志在同步期间完全由 _log_buffer + QTimer 处理。
        if hasattr(self, '_log_handler') and self._log_handler is not None:
            self._log_handler._sync_active = True
        # 同步开始前临时卸载「同步前已加载」的本地主/辅模型，释放显存给 RAG 入库
        # （解析/清洗/切片/向量化是大内存操作，且只用到 embedding/reranker，不依赖
        # 对话 LLM）。记住卸载状态，待同步结束后原样重载（含主模型预热）。
        # API 模式主模型无本地权重，不处理。
        _local_mode = getattr(self.config, "llm_provider", "local") == "local"
        self._sync_unloaded_main = bool(_local_mode and getattr(self, "_llm", None) is not None)
        # 辅助模型：只要已加载就照常临时卸载（同步要吃内存）；但「同步结束后
        # 自动重载」的标记只在「启用」勾选时置位——用户未启用/已取消勾选时，
        # 同步一结束就把辅助模型悄悄拉回来属于误启动。
        chk = getattr(self, "aux_enabled_check", None)
        _aux_enabled = bool(chk.isChecked()) if chk is not None else bool(
            getattr(self.config, "aux_llm_enabled", False))
        _aux_was_loaded = getattr(self, "_aux_llm", None) is not None
        self._sync_unloaded_aux = bool(_aux_enabled and _aux_was_loaded)
        if self._sync_unloaded_main:
            self._on_unload_main_model()
        if _aux_was_loaded:
            self._on_unload_aux_model()
        self._append_log("[rag] 已临时卸载对话模型以释放资源，同步结束后将自动重载")
        self._sync_worker = SyncKnowledgeWorker(
            ws, kb,
            embedding_model=self.config.rag_embedding_model,
            force=force,
            config=self.config,
            partition=partition,
        )
        self._sync_worker.sync_finished.connect(self._on_sync_finished)
        self._sync_worker.sync_failed.connect(self._on_sync_failed)
        self._sync_worker.sync_progress.connect(self._on_sync_progress)
        self._sync_worker.finished.connect(self._on_sync_thread_finished)
        self._sync_worker.finished.connect(self._sync_worker.deleteLater)
        self._sync_worker.start()
        # 启动日志轮询定时器：每 100ms 消费 _log_buffer，实时显示同步日志
        self._log_poll_timer.start()

    def _on_sync_finished(self, stats: dict) -> None:
        logger.info("UI: _on_sync_finished called")
        self._sync_active = False
        self._log_poll_timer.stop()
        # 恢复 QSignalLogHandler 的 RAG 日志过滤
        if hasattr(self, '_log_handler') and self._log_handler is not None:
            self._log_handler._sync_active = False
        # 最后消费一次 _log_buffer，确保残余日志被显示
        self._poll_sync_logs()
        try:
            self._set_kb_sync_state(enabled=True)
            self.stop_sync_btn.setEnabled(False)
            # Fully reset the progress bar: both range AND value. Without
            # setValue(0), a stale value from the last _on_sync_progress
            # call can persist (clamped to the new max), making the bar
            # look "stuck" at 100%.
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            # 输出诊断信息：确认信号已正确接收
            if hasattr(self, '_log_handler') and self._log_handler is not None:
                logger.info("UI: sync_finished received, emit_count=%d emit_errors=%d",
                            self._log_handler._emit_count, self._log_handler._emit_errors)
            # 这里**不能**置 self._sync_worker = None：sync_finished 是 run()
            # 内部 emit 的自定义信号，此刻 C++ 线程还在收尾（释放 docling
            # converter 等），清掉最后的 Python 引用会立即 sip 析构运行中的
            # QThread → qFatal → SIGABRT（2026-10-26 崩溃报告实证）。引用由
            # _on_sync_thread_finished（built-in finished，run() 已返回）清理。
            # 刷新 agent 的 RAG 引擎表句柄，让下一次搜索看到新写入的数据。
            # LanceDB 表对象在打开时获取版本快照，同步后不重新打开会看到旧数据。
            if self._agent is not None:
                try:
                    # Agent.reload_rag 除了刷新引擎句柄，还会失效系统提示里的
                    # 知识库状态缓存，否则同步后注入的仍是旧 chunks 数。
                    self._agent.reload_rag()
                except Exception as e:
                    logger.warning("UI: reload_rag after sync: %s", e)
            # 防御：stats 可能不是 dict（极端情况下为 None）
            if not isinstance(stats, dict):
                stats = {}
            if stats.get("cancelled"):
                self.status_label.setText("同步已取消")
                self._append_log("[rag] 同步已用户取消")
                self._refresh_reading_index_status()
                return
            self.status_label.setText("知识库同步完成")
            files = stats.get("files_found", 0)
            extracted = stats.get("files_extracted", 0)
            skipped = stats.get("files_skipped", 0)
            deleted = stats.get("files_deleted", 0)
            chunks = stats.get("chunks", 0)
            errors = stats.get("errors", [])
            # Show incremental stats so the user sees what was actually processed.
            if extracted == 0 and skipped > 0:
                summary = f"知识库已是最新（跳过 {skipped} 个未修改文件）\n\n"
            else:
                summary = (
                    f"知识库同步完成！\n\n"
                    f"扫描文件：{files} 个\n"
                    f"新增/更新：{extracted} 个   跳过：{skipped} 个\n"
                )
                if deleted > 0:
                    summary += f"已清理删除文件：{deleted} 个\n"
                _reading = (
                    str(getattr(self.config, "rag_mode", "vector")
                        or "vector").strip().lower() == "fast")
                summary += (
                    f"检索阅读切片：{chunks} 个（所有切片核心句注入上下文，"
                    "完整原文气泡展示）\n"
                    if _reading else f"向量切片：{chunks} 个\n")
            msg = summary
            if errors:
                msg += f"\n⚠ {len(errors)} 个文件提取失败：\n"
                for e in errors[:5]:
                    msg += f"  - {e}\n"
                if len(errors) > 5:
                    msg += f"  …（还有 {len(errors) - 5} 个）\n"
            if (str(getattr(self.config, "rag_mode", "vector")
                    or "vector").strip().lower() == "fast"):
                msg += ("\n后续对话将在检索阅读模式下把所有切片的核心观点句注入"
                        "上下文供综合总结，完整原文以气泡展示。")
            else:
                msg += "\n后续对话将自动参考知识库内容进行回答。"
            self._refresh_reading_index_status()
            QMessageBox.information(self, "同步完成", msg)
        except Exception as e:
            logger.error("UI: _on_sync_finished error: %s", e, exc_info=True)
            # 确保按钮状态恢复，即使弹窗失败
            try:
                self._set_kb_sync_state(enabled=True)
                self.stop_sync_btn.setEnabled(False)
                self.progress.setRange(0, 1)
                self.progress.setValue(0)
                self.status_label.setText("同步完成（显示结果时出错）")
                # 引用清理不在异常路径做（同上），由 _on_sync_thread_finished 收尾。
            except Exception:
                pass

    def _on_sync_thread_finished(self) -> None:
        """兜底检查：QThread.finished 信号在 run() 返回后自动发射。

        如果 sync_finished / sync_failed 信号已正常处理，此时按钮应该已经
        恢复为"同步知识"状态。如果按钮仍处于同步相关状态，说明同步结束信号
        未被正确处理，需要强制恢复 UI 状态以避免用户界面永久卡住。

        注意：不检查 self._sync_worker is not None，因为 _on_sync_finished
        可能在异常路径中已将其设为 None，但按钮状态未恢复。
        """
        self._log_poll_timer.stop()
        if hasattr(self, '_log_handler') and self._log_handler is not None:
            self._log_handler._sync_active = False
        self._poll_sync_logs()
        btn_text = self.sync_knowledge_btn.text()
        if btn_text in ("同步中…", "检查依赖…", "正在同步知识库…"):
            logger.warning(
                "UI: sync thread finished but button still in '%s' state. "
                "sync_finished/sync_failed signal may have been lost. "
                "Forcing UI reset.",
                btn_text,
            )
            try:
                self._set_kb_sync_state(enabled=True)
                self.stop_sync_btn.setEnabled(False)
                self.progress.setRange(0, 1)
                self.progress.setValue(0)
                self.status_label.setText("知识库同步完成（状态已自动恢复）")
            except Exception:
                pass
        # 同步结束后，把「同步前已加载」的本地主/辅模型原样重载（释放的显存回收），
        # 主模型重载后会自动预热（预填系统提示 KV + warm_up 编译）。仅当该模型仍
        # 处于未加载态时才重载——若用户在同步期间手动重载过，则不重复操作。
        _reload_main = getattr(self, "_sync_unloaded_main", False) and getattr(self, "_llm", None) is None
        # 重载辅助模型前再查一次「启用」勾选的当前状态：用户可能在同步期间
        # （或停止同步前）把勾选取消——以勾选框为准，未启用绝不自动拉起。
        chk = getattr(self, "aux_enabled_check", None)
        _aux_enabled_now = bool(chk.isChecked()) if chk is not None else bool(
            getattr(self.config, "aux_llm_enabled", False))
        _reload_aux = (_aux_enabled_now
                       and getattr(self, "_sync_unloaded_aux", False)
                       and getattr(self, "_aux_llm", None) is None)
        if _reload_aux or _reload_main:
            self.status_label.setText("同步完成，正在重新加载对话模型…")
            self._append_log("[rag] 同步结束，开始重新加载对话模型（含主模型预热）")
        if _reload_aux:
            try:
                self._on_load_aux_model()
            except Exception as _e:
                logger.warning("同步后重载辅助模型失败: %s", _e)
        if _reload_main:
            try:
                self._on_load_main_model()
            except Exception as _e:
                logger.warning("同步后重载主模型失败: %s", _e)
        self._sync_unloaded_main = False
        self._sync_unloaded_aux = False
        # 清理 worker 引用，防止后续误判
        if self._sync_worker is not None:
            self._sync_worker = None

    def _on_sync_failed(self, error: str) -> None:
        logger.info("UI: _on_sync_failed called: %s", error[:200])
        self._sync_active = False
        self._log_poll_timer.stop()
        if hasattr(self, '_log_handler') and self._log_handler is not None:
            self._log_handler._sync_active = False
        self._poll_sync_logs()
        if hasattr(self, '_log_handler') and self._log_handler is not None:
            logger.info("UI: sync_failed received, emit_count=%d emit_errors=%d",
                        self._log_handler._emit_count, self._log_handler._emit_errors)
        try:
            self._set_kb_sync_state(enabled=True)
            self.stop_sync_btn.setEnabled(False)
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.status_label.setText("知识库同步失败")
            # 不在此处清引用（sync_failed 是 run() 内部 emit 的自定义信号），
            # 由 _on_sync_thread_finished（built-in finished）统一清理。
            QMessageBox.critical(self, "同步失败", f"知识库同步失败：\n{error}")
        except Exception as e:
            logger.error("UI: _on_sync_failed error: %s", e, exc_info=True)
            try:
                self._set_kb_sync_state(enabled=True)
                self.stop_sync_btn.setEnabled(False)
                self.progress.setRange(0, 1)
                self.progress.setValue(0)
            except Exception:
                pass

    def _on_fetch_models(self) -> None:
        base_url = self.base_url_edit.text().strip()
        api_key = self.api_key_edit.text().strip()
        if not base_url:
            QMessageBox.warning(self, "缺少配置", "请先填写 Base URL")
            return
        # 并发守卫：self._fetch_worker 是旧 QThread 唯一的 Python 强引用。
        # 直接覆盖会让引用计数归零 → sip 立刻析构**仍在运行**的 C++ QThread，
        # Qt6 下是 qFatal 级 abort（线程还阻塞在 30s 超时的 list_models 里）。
        # 触发路径：点「获取模型」→ 发一条消息 → 该轮结束把 fetch_btn 重新
        # enable → 再点一次。（sync/deps 都有 _is_worker_running 守卫。）
        if self._is_worker_running(self._fetch_worker):
            logger.warning("Fetch models already running, ignoring duplicate request")
            return
        self.fetch_btn.setEnabled(False)
        self.status_label.setText("正在获取模型列表…")
        self.progress.setRange(0, 0)
        self._fetch_worker = FetchModelsWorker(base_url, api_key)
        self._fetch_worker.fetched.connect(self._on_models_fetched)
        self._fetch_worker.failed.connect(self._on_fetch_failed)
        self._fetch_worker.finished.connect(self._fetch_worker.deleteLater)
        self._fetch_worker.start()

    def _on_models_fetched(self, models: list) -> None:
        # 必须清空引用：worker 已挂 deleteLater，C++ 对象随后被销毁，继续持有
        # 会让 closeEvent 里的 isRunning() 抛 RuntimeError（PyQt 默认 qFatal
        # → 进程 abort）。典型触发：获取模型成功后关闭窗口。
        self._fetch_worker = None
        self.fetch_btn.setEnabled(True)
        self.progress.setRange(0, 1)
        current = self.model_combo.currentText().strip()
        self.model_combo.clear()
        self.model_combo.addItems(models)
        if current in models:
            self.model_combo.setCurrentText(current)
        elif models:
            self.model_combo.setCurrentIndex(0)
        self.status_label.setText(f"获取到 {len(models)} 个模型")

    def _on_fetch_failed(self, msg: str) -> None:
        self._fetch_worker = None
        self.fetch_btn.setEnabled(True)
        self.progress.setRange(0, 1)
        self.status_label.setText("获取模型失败")
        QMessageBox.warning(self, "获取模型失败", msg)

    # ------------------------------------------------------------------
    # chat send / stop
    # ------------------------------------------------------------------
    def _on_send(self) -> None:
        if getattr(self, "_warming", False):
            # 输入框可继续编辑（用户能提前打字），但回车/发送按钮都不入队：
            # 预热期间排队只会让消息干等图编译 + 预填充，且状态栏「已就绪」尚未
            # 出现，用户会误判为卡死。等 warmup_done 解锁后发送，首句只需几十
            # token 的增量预填充（实测 ~1.3s）。
            self.status_label.setText("主模型仍在预热…（请稍候）")
            return
        if self._busy:
            # 旧实现静默丢弃：用户按了 Enter 却毫无反应，像「输入框坏了」。
            # Agent 运行中不能发新消息（输入框可编辑但回车无效），但「终止对话」
            # 按钮此刻是启用的——卡住/跑太久时直接点它即可，不必干等。
            self.status_label.setText("正在运行中…（如需中断请点「终止对话」）")
            return
        if getattr(self, "_sync_active", False) or self._is_worker_running(
                self._sync_worker):
            # 知识同步进行中：此时主/辅模型已被卸载（self._agent 被置 None），
            # 往下走会在**主线程**里重建 Agent（加载模型 + 拉 MCP 子进程 +
            # 新建第二个 RAGEngine），既卡死 UI 又让 agent 侧引擎与 sync
            # worker 并发读写同一张 LanceDB 表（"table modified during
            # query"）。明确拒绝并说明原因。
            self.status_label.setText("知识同步进行中，暂不可发送消息")
            return
        text = self.send_editor.toPlainText().strip()
        if not text:
            return
        if self._start_turn(text):
            self.send_editor.clear()

    def _start_turn(self, text: str, display_html: Optional[str] = None) -> bool:
        """启动一个对话回合（用户输入与定时任务 agent 任务共用）。

        ``display_html`` 非空时用它代替「你: …」气泡（定时任务头部），否则按
        普通用户消息呈现。返回 False 表示未启动（Agent 未就绪）。
        """
        if self._agent is None:
            self._rebuild_agent()
        if self._agent is None:
            if display_html is None:
                QMessageBox.warning(self, "未就绪", "Agent 未初始化，请先应用配置。")
            else:
                self._append_chat('<p class="sys">⏰ 定时任务跳过：Agent 未就绪</p>')
            return False

        if display_html:
            self._append_chat(display_html)
        else:
            self._append_user(text)
        self._busy = True
        # 流式状态必须在每回合开始时统一复位：上一次「强制终止」可能发生在
        # <summary> 已开未闭的时刻（_streaming_assistant/stripper 残留），
        # 不复位的话下一回合的整条回复会被吞进 stripper 缓冲区——用户看到
        # 空回复。比只在 _force_stop_agent 里复位更稳（它是兜底而非唯一入口）。
        self._streaming_assistant = False
        self._turn_has_visible = False
        self._pending_final_answer = ""
        self._turn_attachments = []
        self._summary_stripper = _SummaryStripper()
        self._blank_shrinker = _BlankShrinker()
        self._set_controls_busy(True)
        self.think_view.clear()
        # 上一回合（尤其被强杀的）可能残留未落盘的缓冲
        self._pending_content.clear()
        self._pending_reasoning.clear()
        self.speed_label.setText("0.0 tok/s")
        self._callbacks.reset()
        worker = self._worker
        if worker is None or not worker.set_input(text):
            # 首次发送，或常驻线程已被强杀 → （重）建一条。**不要**每回合新建：
            # MLX KV 缓存按创建线程隔离，换线程 = 每回合全量预填充（约 6.5s 的
            # 差距）。先入队再 start，线程一跑起来就有任务可取。
            worker = AgentWorker(self._agent, self._callbacks)
            self._worker = worker
            worker.set_input(text)
            worker.start()
        return True

    def _on_stop(self) -> None:
        # 终止当前 agent 对话（不再处理同步取消，同步取消由 _on_stop_sync 负责）
        self._callbacks.cancel()
        self.status_label.setText("已请求终止对话（将在当前工具完成后生效）")
        # 兜底：协作式取消只在工具边界生效，遇到不检查取消标志的阻塞点
        # （MCP tools/call 的 300s 等待、长 shell 子进程）就永远不返回。
        # 旧实现里 _busy 只在 _on_finished 复位 → 发送/清空/应用配置/同步
        # 全部被禁用，只能杀进程。这里挂一个看门狗强制收尾。
        if getattr(self, "_stop_watchdog", None) is None:
            self._stop_watchdog = QTimer(self)
            self._stop_watchdog.setSingleShot(True)
            self._stop_watchdog.timeout.connect(self._force_stop_agent)
        # 只在未激活时启动：QTimer.start() 会重置倒计时，连点「终止」可以把
        # 30s 强杀无限推迟。
        if not self._stop_watchdog.isActive():
            self._stop_watchdog.start(_STOP_FORCE_AFTER_MS)

    def _force_stop_agent(self) -> None:
        """看门狗：协作式取消超时后强制结束工作线程并复位 UI。"""
        if not self._busy:
            return
        worker = self._worker
        disconnected = False
        if worker is not None and self._is_worker_running(worker):
            logger.warning("UI: 终止请求超时，强制结束 agent 工作线程")
            self._append_log("[ui] 终止请求超时，强制结束工作线程")
            # 先置位再断开：disconnect 的任何失败（PyQt6 下已无连接可断时
            # `disconnect()` 也会抛 TypeError）都不能阻止随后的重连——否则
            # 「断了一半 + 不重连」比不断更糟。逐信号版断开是尽力而为的。
            disconnected = True
            try:
                # 断的是 bridge（worker 自身没有信号，disconnect() 是 no-op）
                worker.disconnect_bridge()
            except (TypeError, RuntimeError):
                pass
            try:
                worker.terminate()
                if worker.wait(1000):
                    self._worker = None          # 确认已结束才放手引用
                else:
                    # wait 超时：线程仍在跑。丢掉最后一个 Python 引用会让
                    # sip 析构 QThread → qFatal "Destroyed while thread is
                    # still running"（MCP tools/call 300s 阻塞完全可能命中）。
                    # 挂到孤儿列表保留引用，进程退出时再统一 wait。
                    self._orphan_workers.append(worker)
                    self._worker = None
                    self._worker_terminated = True
            except Exception as e:
                logger.warning("UI: force stop error: %s", e)
                self._orphan_workers.append(worker)
                self._worker = None
                self._worker_terminated = True
        # 流式状态复位 + 缓冲落盘：强杀可能发生在 <summary> 已开未闭的时刻，
        # 不复位的话下一回合整条回复会被吞进 stripper 缓冲区（空回复 bug）；
        # 缓冲区里最后 ≤40ms 的文本不落盘会静默丢失。
        self._flush_stream(final=True)
        self._streaming_assistant = False
        self._summary_stripper = _SummaryStripper()
        self._blank_shrinker = _BlankShrinker()
        # 本轮只生成了一半：缓存末尾对应「被截断的输出」，历史里却是已落盘的
        # 部分文本——两者不再是前缀关系，必须丢弃缓存，否则下一轮会错位续算。
        try:
            if self._agent is not None:
                self._agent.invalidate_kv_cache()
        except Exception as e:
            logger.debug("UI: invalidate_kv_cache on force stop failed: %s", e)
        self._busy = False
        # 强杀会 disconnect_bridge()，任何在途的 warmup_done 都收不到了；
        # 这里兜底复位，绝不让发送按钮停在禁用态。
        self._set_warming(False)
        # 断开的 bridge 必须重连：否则下一次发送换的新 worker 信号全部落空
        # （content/finished/error 都收不到，UI 永久无响应）。配对调用。
        if disconnected:
            try:
                self._connect_bridge()
            except (TypeError, RuntimeError) as e:
                logger.warning("UI: reconnect bridge after force stop failed: %s", e)
        self._set_controls_busy(False)
        self.status_label.setText("已强制终止（工具进程可能仍在后台运行）")

    def _on_stop_sync(self) -> None:
        """停止知识库同步：在当前文件处理完成后协作式取消。

        sync_worker.cancel() 设置 RAGEngine 内部的取消标志，
        ingest 循环在处理完当前文件后检查该标志并退出。
        """
        # 用 _is_worker_running() 而非直接 isRunning()：worker 挂了
        # deleteLater，C++ 对象可能已销毁，直接调用会抛 RuntimeError。
        if self._is_worker_running(self._sync_worker):
            logger.info("User requested sync cancellation")
            self._sync_worker.cancel()
            self.stop_sync_btn.setEnabled(False)  # 防止重复点击
            self.status_label.setText("已请求停止同步（将在当前文件完成后生效）")
            self._append_log("[rag] 用户请求停止同步")
            return
        # deps 检查阶段：记录取消意图，deps 完成后不启动同步。
        if self._is_worker_running(self._deps_worker):
            logger.info("User requested stop during deps check — will abort after deps")
            self._deps_worker.cancel()
            self._deps_cancelled = True
            self.stop_sync_btn.setEnabled(False)
            self.status_label.setText("正在取消…")
            self._append_log("[rag] 用户请求停止同步（依赖检查完成后取消）")
            return

    def _on_sync_progress(self, done: int, total: int, current: str) -> None:
        """同步进度反馈。日志刷新由 _poll_sync_logs 定时器独立处理。"""
        try:
            if done < 0:
                return
            if total > 0:
                self.progress.setRange(0, total)
                self.progress.setValue(done)
                pct = done * 100 // total
                self.status_label.setText(f"同步中 {done}/{total} ({pct}%) — {current}")
            else:
                self.progress.setRange(0, 0)
                self.status_label.setText(f"同步中 — {current}")
        except Exception as e:
            logger.debug("UI: _on_sync_progress error: %s", e)

    def _poll_sync_logs(self) -> None:
        """定时轮询 sync/kg worker 的 _log_buffer，把新日志追加到 log_view。

        绕过 Qt queued signal 机制——ONNX Runtime 在 embedding 期间持有
        GIL，sync_progress 信号虽然是 queued 但主线程可能无法及时处理。
        用 QTimer 直接在主线程事件循环中轮询 buffer，只要 GIL 短暂释放
        （_embed_chunks 中的 sleep(0.01)），定时器回调就能执行。

        注意：本方法只负责日志区域的输出，不更新底部状态栏。
        状态栏由 _on_sync_progress 根据进度回调单独更新，避免重复。
        """
        try:
            worker = self._sync_worker
            if worker is None:
                worker = self._kg_worker
            if worker is None:
                return
            with worker._log_buffer_lock:
                if not worker._log_buffer:
                    return
                buf = worker._log_buffer
                worker._log_buffer = []
            # 批量插入：用 QTextCursor 一次性插入所有行，比逐行
            # appendPlainText 快得多（后者每次触发一次重绘）。
            cursor = self.log_view.textCursor()
            cursor.movePosition(QTextCursor.MoveOperation.End)
            cursor.insertText("\n" + "\n".join(buf))
            self._scroll_to_bottom(self.log_view)
        except Exception as e:
            logger.debug("UI: _poll_sync_logs error: %s", e)

    def _set_controls_busy(self, busy: bool) -> None:
        # 预热期间即使回合结束也不能开放发送（否则用户抢跑 → 跳过预热 → 首句
        # 承担全部冷启动）。统一由 _warming / _busy 两个标志决定。
        self.send_btn.setEnabled(not busy and not getattr(self, "_warming", False))
        self.stop_btn.setEnabled(busy)
        self.connect_btn.setEnabled(not busy)
        self.fetch_btn.setEnabled(not busy)
        self.clear_btn.setEnabled(not busy)
        self.workspace_btn.setEnabled(not busy)
        self.knowledge_base_btn.setEnabled(not busy)
        # 知识库同步控件**不能**随 agent 忙闲翻转：sync_knowledge_btn 的使能
        # 由 _on_sync_knowledge / _on_sync_finished / deps 流程独立管理（运行
        # 中禁用、结束才恢复）。旧实现这里一律置 enabled=not busy，agent 一
        # 跑就把同步按钮变回可点，用户点了之后与 agent 检索抢同一向量表。
        # 进度条也不归这里管（同步用 0..N 范围，agent 用不定范围 busy 态）。
        if not getattr(self, "_sync_active", False):
            self._set_kb_sync_state(enabled=not busy)
            self.progress.setRange(0, 0 if busy else 1)

    # ------------------------------------------------------------------
    # streaming slots
    # ------------------------------------------------------------------
    def _append_user(self, text: str) -> None:
        self._append_chat(f'<p><b class="u">你</b>: {self._escape(text)}</p>')

    def _on_content(self, text: str) -> None:
        text = _sanitize_stream_text(text)
        if not text:
            return
        # 协议标签 <summary>…</summary> 是给内核的机器标记，不显示给用户
        text = self._summary_stripper.feed(text)
        # 大片空白收缩（模型连吐换行 / 思考段裁剪残留）
        text = self._blank_shrinker.feed(text)
        if not text:
            return
        if not self._streaming_assistant:
            self._append_chat('<p><b class="a">助手</b>: </p>')
            self._streaming_assistant = True
            # 不在这里重置 _summary_stripper：每回合的重置已经在 _on_send 做过了。
            # 旧实现多此一举，而且时机更晚——首块以 "<summ" 结尾时，这里会把
            # feed() 刚建立的跨 chunk carry 状态整个丢掉，下一个 chunk 的 "ary>"
            # 就会被当正文显示出来（用户看到乱入的 ary>）。
        # 合并 chunk 再写入：100 tok/s 时逐块 insertText 会让 QTextDocument
        # 每秒做数百次「取光标 → 移到末尾 → 插入 → 写回光标 → 滚到底」，
        # 每次都触发一次全视口重绘。这里按 ~25fps 缓冲刷新。
        self._pending_content.append(text)
        if self._stream_timer is None:
            self._stream_timer = QTimer(self)
            self._stream_timer.setInterval(_STREAM_FLUSH_MS)
            self._stream_timer.timeout.connect(self._flush_stream)
        # 只在未运行时启动：QTimer.start() 会重置倒计时，若每个 chunk 都调
        # 一次，chunk 间隔 < 40ms 时定时器永远不会到期 —— 表现为「流式输出
        # 完全不渲染，最后一次性全部出现」。
        if not self._stream_timer.isActive():
            self._stream_timer.start()

    def _flush_stream(self, final: bool = False) -> None:
        """把缓冲的流式文本一次性写入 chat_view。

        ``final=True`` 表示回合结束：此时才把标签剥离器的残留吐出来
        （模型漏写 ``</summary>`` 时那些字符已不可能是完整标签，应当显示）。
        中途不能 flush —— 标签常跨多个 chunk 到达，提前吐会把 ``<summ``
        这样的前缀当正文输出。
        """
        if final:
            residue = self._summary_stripper.flush()
            if residue:
                self._pending_content.append(residue)
            blank = self._blank_shrinker.flush()
            if blank:
                self._pending_content.append(blank)
        timer = getattr(self, "_stream_timer", None)
        if timer is not None:
            timer.stop()
        # 推理流缓冲一并落盘（与正文同一个定时器节奏）
        self._flush_reasoning()
        buf = getattr(self, "_pending_content", None)
        if not buf:
            return
        text = "".join(buf)
        buf.clear()
        # 真正写进气泡的非空白正文（含 final 时 stripper 归还的残留）才算可见。
        # 只认 strip() 非空，避免「助手:」后面一片空白仍被判成有答复。
        if text.strip():
            self._turn_has_visible = True
        # 先记录「用户是否在底部」：插入内容本身会把 value < maximum，事后
        # 判断会把每个在底部的用户都误判成「已上翻」。
        sb = self.chat_view.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 2
        cursor = self.chat_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        # 用 insertText 而非 insertHtml：HTML 的空白折叠规则会丢掉 chunk 之间的
        # 前导/后随空格（"Hello" + " World" 会被渲染成 "HelloWorld"）。
        # 临时光标插入，不 setTextCursor：后者会覆盖用户的光标与选区。
        cursor.insertText(text)
        self._scroll_to_bottom(self.chat_view, force=at_bottom)

    def _on_reasoning(self, text: str) -> None:
        text = _sanitize_stream_text(text)
        if not text:
            return
        # 与正文同节奏合并刷新：推理模型每秒可达数百个 chunk，逐块
        # 「取光标 → 移末尾 → insert → 写回 → 滚动」会让 think_view 每秒
        # 做数百次全视口重绘。复用 _stream_timer，与 content 一起 flush。
        self._pending_reasoning.append(text)
        if self._stream_timer is None:
            self._stream_timer = QTimer(self)
            self._stream_timer.setInterval(_STREAM_FLUSH_MS)
            self._stream_timer.timeout.connect(self._flush_stream)
        if not self._stream_timer.isActive():
            self._stream_timer.start()

    def _flush_reasoning(self) -> None:
        buf = getattr(self, "_pending_reasoning", None)
        if not buf:
            return
        text = "".join(buf)
        buf.clear()
        # 先记录「用户是否在底部」（插入会改变 maximum，事后判断失真）。
        sb = self.think_view.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 2
        # Move the widget cursor to the end before inserting. Without this,
        # insertPlainText writes at whatever position the cursor happens to be
        # (e.g. after the user clicked the view to read earlier output), which
        # interleaves new text with existing lines -> overlap.
        # 用**临时**光标插入：setTextCursor 会覆盖用户的光标与选区。
        cursor = self.think_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(text)
        self._scroll_to_bottom(self.think_view, force=at_bottom)

    def _on_tool_start(self, name: str, args: Any) -> None:
        import json as _json
        # 工具行必须排在流式正文之后 —— 落盘缓冲，避免交错的换行顺序。
        # 注意**非** final：标签剥离器的状态跨工具边界保留（<summary> 偶发
        # 跨 chunk 到达时，final flush 会把 `<summ`/`ary>` 字面碎片当正文
        # 吐进聊天区；回合开始/结束才复位 stripper，见 _on_send/_on_finished）。
        self._flush_stream()
        self._streaming_assistant = False  # close any streaming assistant block
        try:
            pretty = _json.dumps(args, ensure_ascii=False)
        except Exception:
            pretty = str(args)
        # 截断入参：file_write / 大 grep 一次能把 MB 级 JSON 永久写进
        # QTextDocument（无上限），聊天区和日志区一起膨胀。
        shown = pretty if len(pretty) < 400 else pretty[:400] + " …"
        self._append_chat(f'<p class="t">🔧 <b>{self._escape(name)}</b>({self._escape(shown)})…</p>')
        self._append_log(f"[tool-start] {name} {shown}")

    def _on_tool_end(self, name: str, result: Any) -> None:
        out = result.to_message() if hasattr(result, "to_message") else str(result)
        snippet = out if len(out) < 400 else out[:400] + " …"
        cls = "t" if getattr(result, "success", True) else "sys"
        self._append_chat(f'<p class="{cls}">↳ <b>{self._escape(name)}</b> → {self._escape(snippet)}</p>')
        self._append_log(f"[tool-end] {name} success={getattr(result,'success',True)} :: {snippet}")
        # 检索即展示：切片附件只在 UI 侧暂存，回合结束后统一渲染成气泡。
        atts = getattr(result, "attachments", None)
        if atts:
            self._turn_attachments.extend(
                a for a in atts if isinstance(a, dict))

    # ------------------------------------------------------------------
    # 检索即展示：参考切片气泡
    # ------------------------------------------------------------------

    def _render_chunk_bubbles(self) -> None:
        """把本轮检索命中的切片渲染成可点击气泡（附在回复末尾）。"""
        atts, self._turn_attachments = self._turn_attachments, []
        if not atts:
            return
        # 同一片可能被多轮检索命中：按 (kind, source, chunk_index) 聚合。
        # kind 必须参与 key —— wiki 双轨检索里同一原切片既可能是「原文切片」
        # 也可能是「来源切片」，用户要求三类气泡都可点开查看。
        merged: Dict[tuple, Dict[str, Any]] = {}
        for att in atts:
            key = (att.get("kind") or "chunk", att.get("source") or "",
                   att.get("chunk_index"))
            cur = merged.get(key)
            if cur is None:
                merged[key] = dict(att)
            elif att.get("used"):
                cur["used"] = True
        links = []
        for att in merged.values():
            self._chunk_ref_seq += 1
            token = f"c{self._chunk_ref_seq}"
            self._chunk_refs[token] = att
            try:
                idx_s = str(int(att.get("chunk_index")) + 1)
            except (TypeError, ValueError):
                idx_s = "?"
            doc = os.path.basename(att.get("source") or "") or "文档"
            prefix = str(att.get("label") or "参考切片")
            if att.get("kind") == "wiki":
                label = f"📖 {prefix} · {doc}"
            else:
                label = f"📄 {prefix} · {doc} · 第 {idx_s} 片"
            if att.get("used"):
                label += " · 已参考"
            links.append(
                '<span style="background-color:#eef2ff;">&nbsp;'
                f'<a href="chunk://{token}" class="chip">{self._escape(label)}</a>'
                "&nbsp;</span>")
        # 引用表只保留最近 500 条，避免长会话无限增长（旧气泡失效可接受）。
        while len(self._chunk_refs) > 500:
            self._chunk_refs.pop(next(iter(self._chunk_refs)), None)
        self._append_chat(
            '<p class="chips">📎 参考切片（点击查看原文）：<br/>'
            + "&nbsp;&nbsp;".join(links) + "</p>")
        self._scroll_to_bottom(self.chat_view)

    def _on_chunk_clicked(self, href: str) -> None:
        if not href.startswith("chunk://"):
            return
        att = self._chunk_refs.get(href[len("chunk://"):])
        if att is None:
            return
        try:
            ChunkViewerDialog(self, att, fetch=self._fetch_chunk_window).exec()
        except Exception as e:
            self._append_log(f"[ui] 打开切片阅读器失败: {e}")

    def _fetch_chunk_window(self, source: str, index: int) -> Dict[str, Any]:
        """切片阅读器翻页取数（UI 线程只读调用；异常/引擎不可用返回 {}）。"""
        engine = None
        try:
            if self._agent is not None:
                engine = self._agent.tools.get_rag_engine()
        except Exception:
            engine = None
        if engine is None:
            return {}
        try:
            return engine.get_chunk_window(source, index)
        except Exception as e:
            self._append_log(f"[ui] 读取相邻切片失败: {e}")
            return {}

    # ------------------------------------------------------------------
    # 定时任务（APScheduler）
    # ------------------------------------------------------------------

    def _init_scheduler(self) -> None:
        """创建并启动定时任务服务（任务定义在 workspace/.agent 下持久化）。"""
        from ..scheduler import SchedulerService, set_scheduler

        try:
            self._scheduler = SchedulerService(
                self.config.workspace,
                tool_executor=self._exec_scheduled_tool,
                agent_submitter=lambda name, prompt: self.sched_agent.emit(name, prompt),
                notify=lambda name, text: self.sched_result.emit(name, text),
                log=lambda line: self.sched_log.emit(line),
            )
            set_scheduler(self._scheduler)
        except Exception as e:
            self._scheduler = None
            self._append_log(f"[scheduler] ❌ 启动失败: {e}")

    def _exec_scheduled_tool(self, name: str, args: Dict[str, Any]):
        """scheduler 线程调用：直接执行注册表中的工具（不经确认门控）。"""
        from ..tools import ToolResult

        agent = self._agent
        if agent is None:
            return ToolResult(False, error="Agent 未就绪（应用启动/重建中），本次任务跳过")
        if getattr(self, "_sync_active", False):
            return ToolResult(False, error="知识同步进行中（主/辅模型已卸载），本次任务跳过")
        if getattr(self, "_busy", False) or getattr(self, "_warming", False):
            return ToolResult(False, error="主对话/模型加载进行中，工具任务本次跳过（避免并发写同一资源）")
        return agent.tools.execute(name, args)

    def _on_scheduled_result(self, name: str, text: str) -> None:
        """tool 类型任务结果 → 对话气泡（UI 线程）。"""
        stamp = time.strftime("%H:%M:%S")
        body = self._escape(text or "").replace("\n", "<br/>")
        self._append_chat(
            f'<p class="sys">⏰ 定时任务「{self._escape(name)}」 {stamp}</p>'
            f"<p>{body}</p>")
        self._append_log(f"[scheduler] {name} -> {(text or '')[:200]}")
        self._scroll_to_bottom(self.chat_view, force=True)

    def _on_scheduled_agent(self, name: str, prompt: str) -> None:
        """agent 类型任务 → 复用常驻对话线程执行（MLX KV 缓存不跨线程）。"""
        if (getattr(self, "_sync_active", False)
                or self._is_worker_running(self._sync_worker)):
            self._append_chat(
                f'<p class="sys">⏰ 定时任务「{self._escape(name)}」跳过：知识同步进行中</p>')
            return
        text = (f"【定时任务】{prompt}\n\n"
                "（这是定时任务自动触发，请直接执行并给出结果，不要反问用户。）")
        header = f'<p class="sys">⏰ 定时任务「{self._escape(name)}」</p>'
        if self._busy:
            self._pending_scheduled.append((name, text, header))
            self._append_chat(
                f'<p class="sys">⏰ 定时任务「{self._escape(name)}」已排队，'
                "本轮对话结束后自动执行</p>")
            return
        if self._agent is None or getattr(self, "_warming", False):
            self._pending_scheduled.append((name, text, header))
            self._append_log(f"[scheduler] agent 任务「{name}」排队等待模型就绪")
            return
        self._start_turn(text, display_html=header)

    def _drain_pending_scheduled(self) -> None:
        """对话空闲后拉起排队的 agent 定时任务（一次一个）。"""
        if (self._busy or self._warming or not self._pending_scheduled
                or self._agent is None):
            return
        name, text, header = self._pending_scheduled.pop(0)
        self._append_log(f"[scheduler] 开始执行排队的 agent 任务「{name}」")
        self._start_turn(text, display_html=header)

    def _on_log(self, line: str) -> None:
        self._append_log(line)

    def _on_usage(self, usage: dict) -> None:
        # Don't overwrite _total_tokens here — agent.run() already maintains
        # a running total that includes estimated reasoning tokens when the API
        # underreports. _on_speed (called immediately after) carries the
        # authoritative total. Overwriting here would cause the displayed total
        # to jump between API total (no estimate) and agent total (with estimate).
        pass

    def _update_context_usage(self) -> None:
        """刷新「上下文 XX%」：读取 Agent 当前会话的 token 预算使用率。"""
        label = getattr(self, "context_label", None)
        if label is None:
            return
        session = getattr(getattr(self, "_agent", None), "session", None)
        budget = getattr(session, "budget", None)
        if budget is None:
            label.setText("上下文 --")
            label.setStyleSheet("color:#6b7280;")
            label.setToolTip("当前没有活动会话或上下文预算不可用。")
            return
        try:
            used = max(0, int(budget.used()))
            total = max(0, int(getattr(budget, "total", 0) or 0))
        except Exception:
            label.setText("上下文 --")
            label.setStyleSheet("color:#6b7280;")
            return
        if total <= 0:
            label.setText("上下文 --")
            label.setStyleSheet("color:#6b7280;")
            return
        pct = min(100.0, used * 100.0 / total)
        label.setText(f"上下文 {pct:.0f}%")
        label.setToolTip(
            f"上下文预算：{used} / {total} tokens"
            "（含系统提示、历史、工具定义与当前 prompt）")
        if pct >= 85.0:
            color = "#dc2626"      # 接近预算上限
        elif pct >= 65.0:
            color = "#d97706"      # 需要留意
        else:
            color = "#6b7280"
        label.setStyleSheet(f"color:{color};")

    def _on_speed(self, total_tokens: int, speed: float) -> None:
        self._total_tokens = total_tokens
        self.token_label.setText(f"总计 {total_tokens} tokens")
        self.speed_label.setText(f"{speed:.1f} tok/s")
        # token 速度回调每 ~0.3s 一次，正好用作上下文占用率的刷新点。
        self._update_context_usage()

    def _on_skill_suggested(self, skill) -> None:
        """Cache the skill suggestion for showing AFTER the run finishes.

        Showing a modal dialog here would block the UI event loop during
        streaming, preventing content/reasoning chunks from rendering.
        """
        if not isinstance(skill, Skill):
            return
        if skill.name == "_suggested":
            self._pending_skill = skill

    def _on_plan_updated(self, plan) -> None:
        """把计划快照渲染到右栏「执行计划」面板。

        只做纯文本渲染，不弹窗、不打断流式输出 —— 计划的价值在于「随时可
        见」，而不是在每个步骤变更时抢用户的注意力。

        必须用**信号携带的** plan 快照渲染（``_plan_html`` 纯函数）：旧实现
        转手读 ``self._agent.session.render_plan()`` —— 工作线程的
        update_plan 工具会原地改 step dict，跨线程读共享可变状态可能渲染出
        半新半旧的中间态；且 agent 为 None 时会把面板错误清空。
        """
        try:
            html = _plan_html(plan if isinstance(plan, dict) else None)
        except Exception:
            html = ""
        if not html:
            self.plan_view.clear()
            self.plan_progress_label.setText("")
            return
        self.plan_view.setHtml(html)
        self.plan_progress_label.setText(_plan_progress_text(plan))
        self._scroll_to_bottom(self.plan_view)

    def _on_plan_toggle(self, checked: bool) -> None:
        """收起/展开计划面板（默认展开）。"""
        self.plan_view.setVisible(not checked)
        self.plan_toggle_btn.setText("展开" if checked else "收起")

    def _show_pending_skill_dialog(self) -> None:
        """Show the skill-suggestion dialog (called after _on_finished)."""
        skill = self._pending_skill
        self._pending_skill = None
        if skill is None or self._agent is None:
            return
        reply = QMessageBox.question(
            self, "固化为技能",
            f"检测到你多次执行类似任务：\n{skill.prompt[:200]}\n\n是否保存为技能以便下次直接执行？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if reply == QMessageBox.StandardButton.Yes:
            name, ok = QInputDialog.getText(self, "技能名称", "技能名称：", text="my-skill")
            if ok and name.strip():
                self._agent.skills.create_skill(name.strip(), skill.keywords, skill.prompt)
                # Reload so the worker thread's SkillManager picks up the new
                # skill immediately — otherwise match() in _system_prompt would
                # still see the old (pre-save) in-memory cache and keep
                # re-suggesting the same intent every turn.
                self._agent.skills.reload()
                self._append_log(f"[skill] saved '{name}'")

    def _on_final_answer(self, text: str) -> None:
        """缓存本轮内核给出的最终答复（可能在流式正文之后、finished 之前到达）。

        只缓存不立即显示：显示统一放在 _on_finished 的 final flush 之后，
        那时才能可靠判断「本轮到底有没有可见正文」。
        """
        self._pending_final_answer = text or ""

    def _show_fallback_answer(self, text: str) -> None:
        """把内核/agent 事后构造的兜底答复补进对话气泡。

        这类文本（问候收尾、工具失败熔断占位、MAX_TURNS、关思考兜底作答、
        空回复提示）从未经过 on_content 流式通道；旧实现里 UI 只靠流式渲染，
        于是用户看到「模型想了半天，最后一个字也没有」。这里走与流式相同的
        标签剥离 / 空白收缩 / 合并刷新路径，保证格式一致且不重复。
        """
        text = _sanitize_stream_text(text)
        if not (text or "").strip():
            return
        text = self._summary_stripper.feed(text)
        text = self._blank_shrinker.feed(text)
        if not (text or "").strip():
            return
        if not self._streaming_assistant:
            self._append_chat('<p><b class="a">助手</b>: </p>')
            self._streaming_assistant = True
        self._pending_content.append(text)
        self._append_log("[ui] 已补显示内核兜底答复（本轮无流式正文）")

    def _on_finished(self) -> None:
        if not self._busy:  # guard against double-call from _on_error + bridge.finished
            return
        # 正常收尾 → 撤掉「终止」看门狗，否则它会在 30s 后把已经空闲的 UI
        # 强行判成超时。
        wd = getattr(self, "_stop_watchdog", None)
        if wd is not None:
            wd.stop()
        # 收尾前把还没刷出去的流式文本落盘，否则最后几个 chunk 会丢。
        self._flush_stream(final=True)
        # 内核事后构造的答复没走过 on_content；若本轮气泡一片空白，补显示一次。
        # 正常情况下 _turn_has_visible 为 True，这里不会重复输出。
        if not self._turn_has_visible and (self._pending_final_answer or "").strip():
            self._show_fallback_answer(self._pending_final_answer)
            self._flush_stream(final=True)
        self._pending_final_answer = ""
        # 正文已落盘 → 追加本轮检索命中的参考切片气泡。
        self._render_chunk_bubbles()
        self._busy = False
        self._streaming_assistant = False
        self._set_controls_busy(False)
        self.status_label.setText("就绪")
        # 常驻 worker：回合结束但线程不退出——它阻塞在下一条消息的 queue.get
        # 上，正是这样才保证所有回合都在同一线程执行（MLX KV 缓存按线程隔离，
        # 见 AgentWorker 类注释）。所以这里不 join、不置 None；旧实现 wait(2000)
        # 是因为每回合新建线程、run() 已返回，那时才能立刻 join。
        self._show_pending_skill_dialog()
        # 空闲了 → 拉起排队中的定时 agent 任务（一次一个）。
        self._drain_pending_scheduled()

    def _on_error(self, msg: str) -> None:
        self._append_chat(f'<p class="sys">⚠ {self._escape(msg)}</p>')
        self._append_log(f"[error] {msg}")
        # bridge.finished signal will call _on_finished from the worker's finally block

    # ------------------------------------------------------------------
    # blocking dialogs (run in UI thread, unblock worker)
    # ------------------------------------------------------------------
    def _on_confirm_request(self, message: str) -> None:
        # 兜底保护：确认消息过长会把 Yes/No 按钮顶出屏幕，这里截断到合理长度。
        if len(message) > 800:
            message = message[:800] + "…\n\n（内容过长已截断）"
        reply = QMessageBox.question(self, "确认操作", message,
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                     QMessageBox.StandardButton.No)
        self._callbacks.set_confirm_result(reply == QMessageBox.StandardButton.Yes)

    def _on_ask_request(self, prompt: str) -> None:
        text, ok = QInputDialog.getText(self, "需要你的输入", prompt)
        self._callbacks.set_ask_result(text if ok else None)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _setup_log_bridge(self) -> None:
        """将 RAG/sync 模块的 logger 输出桥接到 UI 的 log_view。

        通过 QSignalLogHandler 把 Python logging 消息安全地转发到
        UI 线程，让用户可以在日志面板中实时看到知识同步的详细进度。

        实现方式：将 handler 注册到 root logger，通过 Filter 只放行
        匹配 _RAG_LOG_PREFIXES 的日志记录。这样做的好处是：
        1. 不依赖 Python logging 层级传播（某些运行时环境下子 logger
           的 propagate 可能被意外关闭）
        2. 后续动态创建的 logger（如 RAG 模块的延迟导入）也会被覆盖
        3. 线程安全：QSignalLogHandler 通过 pyqtSignal 将日志从工作
           线程安全地转发到 UI 线程
        """
        global _LOG_HANDLER
        # 防止重复添加：先移除旧的 handler。
        if _LOG_HANDLER is not None:
            root = logging.getLogger()
            try:
                root.removeHandler(_LOG_HANDLER)
            except Exception:
                pass
            # Remove from _handlerList in-place (see QSignalLogHandler.close
            # for the slice-assignment rationale) then close the old handler.
            try:
                import logging as _logging
                _logging._handlerList[:] = [
                    wr for wr in _logging._handlerList
                    if wr() is not _LOG_HANDLER
                ]
            except Exception:
                pass
            try:
                _LOG_HANDLER.close()
            except Exception:
                pass
        self._log_handler = QSignalLogHandler()
        self._log_handler.message_received.connect(self._append_log)
        self._log_handler.setLevel(logging.DEBUG)

        # 添加 Filter：只放行 RAG 相关模块的日志
        class _RagLogFilter(logging.Filter):
            def filter(self, record):
                return any(
                    record.name.startswith(p) for p in _RAG_LOG_PREFIXES
                )

        self._log_handler.addFilter(_RagLogFilter())

        # 将 handler 挂到 root logger，配合 Filter 实现精确过滤。
        # 同时将相关父 logger 的 level 设为 DEBUG，确保子 logger 的
        # INFO 级别日志能通过有效级别检查。
        root = logging.getLogger()
        root.addHandler(self._log_handler)
        for prefix in _RAG_LOG_PREFIXES:
            logging.getLogger(prefix).setLevel(logging.DEBUG)
        # 同时设置已知子 logger 的 level，防止子 logger 从 root 继承
        # WARNING(30) 导致 INFO(20) 日志在传播到 handler 前被拦截。
        for _name in _RAG_SUB_LOGGERS:
            logging.getLogger(_name).setLevel(logging.DEBUG)
        # 本地推理只放行 INFO（KV 命中、prefill 进度、降级原因）；DEBUG 里
        # 有大量逐轮前缀诊断，全开会把 UI 日志面板刷爆。
        logging.getLogger(f"{_PKG_ROOT}.local").setLevel(logging.INFO)

        # 保存到模块级变量，供 closeEvent 清理使用。
        _LOG_HANDLER = self._log_handler
        # 验证日志桥接：这条消息应同时出现在终端和 UI 日志面板中。
        # 如果终端能看到但 UI 面板没有，说明信号槽或 Filter 有问题。
        # 如果 UI 面板能看到，说明桥接完全正常。
        logger.info("Log bridge: RAG/sync logs forwarded to UI panel")
        # 直接追加一条测试消息到 UI 日志面板（绕过 logger 桥接），
        # 验证 log_view 本身可以正常显示文本。
        # 日志桥接已就绪，不输出提示信息到日志区域

    def _append_chat(self, html: str) -> None:
        self.chat_view.append(html)
        self._scroll_to_bottom(self.chat_view)

    def _append_log(self, line: str) -> None:
        self.log_view.appendPlainText(line)
        self._scroll_to_bottom(self.log_view)

    @staticmethod
    def _scroll_to_bottom(widget, force: bool = False) -> None:
        """Pin the widget's viewport to the bottom so the latest content is
        always visible.

        直接把垂直滚动条置到最大值即可吸底 —— **绝不** ``setTextCursor(End)``：
        旧实现「光标移到末尾 + ensureCursorVisible + 滚动条置底」三连里，前两步
        会覆盖用户的光标与选区，用户正在选中文本准备复制时会被反复打断。
        滚动条置底达到同样的视觉效果且零副作用。

        默认只在**已经吸底**时跟随：用户上翻阅读时停止自动跟随，拉回底部
        即恢复（与主流终端行为一致）。``force=True`` 供流式写入方使用：它们
        在插入**前**记录的 at-bottom 状态（插入本身会抬高 maximum，事后判断
        会把在底部的用户误判成上翻）。
        """
        sb = widget.verticalScrollBar()
        if not force and sb.value() < sb.maximum() - 2:
            return  # 用户正在上翻，不打断
        sb.setValue(sb.maximum())

    def _on_restore_session(self) -> None:
        if self._busy:
            self.status_label.setText("正在运行中…（等待当前回合结束）")
            return
        agent = getattr(self, "_agent", None)
        if agent is None:
            QMessageBox.information(self, "恢复会话", "Agent 尚未初始化。")
            return
        if not agent.restore_session_snapshot():
            QMessageBox.information(self, "恢复会话", "没有可恢复的会话快照。")
            return
        self.chat_view.clear()
        self.think_view.clear()
        self.plan_view.clear()
        # 恢复后重建可见气泡，否则用户看到空白会误判恢复失败。
        for turn in getattr(agent.session, "turns", []):
            self._append_user(getattr(turn, "prompt", "") or "")
            answer = getattr(turn, "assistant_text", "") or ""
            if answer:
                self._append_chat(
                    f'<p><b class="a">助手</b>: {self._escape(answer)}</p>')
        try:
            self._update_context_usage()
        except Exception:
            pass
        self._append_log("[session] 已从快照恢复计划/工作记忆/最近原文")
        QMessageBox.information(self, "恢复会话", "会话快照已恢复。")

    def _on_clear_chat(self) -> None:
        if self._busy:
            self.status_label.setText("正在运行中…（等待当前回合结束）")
            return
        self.chat_view.clear()
        self.think_view.clear()
        self.plan_view.clear()
        self._streaming_assistant = False
        self._pending_content.clear()
        self._pending_reasoning.clear()
        self._turn_attachments = []
        self._chunk_refs.clear()
        self._total_tokens = 0
        self.token_label.setText("总计 0 tokens")
        if self._agent is not None:
            self._agent.reset()
        self._update_context_usage()

    @staticmethod
    def _escape(text: str) -> str:
        import html as _html
        return _html.escape(text).replace("\n", "<br>")

    def closeEvent(self, event) -> None:  # type: ignore[override]
        """Clean up background resources before the window closes.

        All QThread workers must be stopped here. If a worker thread is still
        running when the window's widgets are destroyed, the worker's signals
        fire into deleted C++ objects → ``RuntimeError: wrapped C/C++ object
        has been deleted``. For each worker we:
        1. Disconnect signals (so emit() becomes a no-op even if the thread
           sneaks in one last emit before we wait()).
        2. Request cooperative cancel (if the worker supports it).
        3. wait() with a timeout; if it doesn't finish, terminate() as a last
           resort — unsafe, but safer than the crash.
        """
        # --- 关窗竞态闸门：先置位，再等预加载线程收尾。预加载线程在 ensure()
        # 后会检查该标志，因此不会在 closeEvent 之后新建 worker / 发信号。
        self._closing = True
        for t in list(getattr(self, "_preload_threads", {}).values()):
            try:
                if t.is_alive():
                    t.join(timeout=5.0)
            except RuntimeError:
                pass
        # --- 先关配置/日志窗口：它们会把各自面板移回隐藏宿主。否则主窗口销毁时
        # 会连带销毁作为子窗口的对话框，而面板是对话框的子控件 —— 主窗口仍持有
        # 的引用会变成指向已释放 C++ 对象的悬空引用。
        for _name in ("_config_dialog", "_log_window", "_ocr_test_dialog"):
            try:
                _dlg = getattr(self, _name, None)
                if _dlg is not None:
                    _dlg.close()
            except Exception:
                pass
        # --- 先停定时任务调度器：避免关窗后往已销毁的对话气泡发结果。
        try:
            if getattr(self, "_scheduler", None) is not None:
                from ..scheduler import set_scheduler
                self._scheduler.shutdown(wait=False)
                set_scheduler(None)
        except Exception:
            pass
        # --- 停止日志轮询定时器
        try:
            self._log_poll_timer.stop()
        except Exception:
            pass
        # --- AgentWorker: cancel the agent run and join the thread.
        # Without this, closing the window during an agent run leaves the
        # worker thread alive; its bridge.finished/error/content signals
        # will emit into the already-destroyed Bridge → RuntimeError.
        if self._worker is not None:
            try:
                # 断的是 bridge（worker 自身没有信号，disconnect() 是 no-op，
                # 见 AgentWorker.disconnect_bridge 注释）
                self._worker.disconnect_bridge()
            except (TypeError, RuntimeError):
                pass
            # Cooperative cancel: set the _cancelled flag so the agent loop
            # exits after the current tool/chunk. This is faster than
            # terminate() and avoids corrupting tool state mid-execution.
            try:
                self._callbacks.cancel()
            except Exception:
                pass
            # 常驻线程空闲时阻塞在 queue.get：入队哨兵让它立刻退出循环，
            # 否则下面的 wait(3000) 必然超时、被迫走 terminate 强杀路径
            # （跳过 tools.shutdown，还留一个 _worker_terminated 标志）。
            try:
                self._worker.shutdown()
            except Exception:
                pass
            if self._is_worker_running(self._worker):
                self._worker.wait(3000)
                if self._is_worker_running(self._worker):
                    logger.warning("UI: agent worker did not finish in 3s, terminating")
                    self._worker.terminate()
                    self._worker.wait(2000)
                    # terminate() 不释放任何 Python/Qt 锁：被杀的线程可能正
                    # 持有 ToolRegistry._retriever_lock / MCPClient._lock /
                    # RAGEngine._store_lock。之后若再走 tools.shutdown() 会在
                    # `with self._lock:` 处永久阻塞 → 关窗口挂死。
                    # 因此标记一下，下面跳过所有需要取锁的释放动作。
                    self._worker_terminated = True
            self._worker = None
        # --- FetchModelsWorker: a quick HTTP call, usually finishes fast.
        if self._fetch_worker is not None:
            try:
                self._fetch_worker.disconnect()
            except (TypeError, RuntimeError):
                pass
            if self._is_worker_running(self._fetch_worker):
                self._fetch_worker.wait(2000)
                if self._is_worker_running(self._fetch_worker):
                    self._fetch_worker.terminate()
                    self._fetch_worker.wait(1000)
            self._fetch_worker = None
        # --- RsiImproveWorker: 显式改进可能跑数分钟，关窗时等一小会儿。
        if getattr(self, "_rsi_worker", None) is not None:
            try:
                self._rsi_worker.rsi_done.disconnect()
            except (TypeError, RuntimeError):
                pass
            if self._is_worker_running(self._rsi_worker):
                self._rsi_worker.wait(2000)
                if self._is_worker_running(self._rsi_worker):
                    self._rsi_worker.terminate()
                    self._rsi_worker.wait(1000)
            self._rsi_worker = None
        # --- harness 历史/回滚 worker：关窗前等一小会儿。
        for attr in ("_harness_history_worker", "_harness_rollback_worker"):
            worker = getattr(self, attr, None)
            if worker is None:
                continue
            try:
                worker.deleteLater()
            except RuntimeError:
                pass
            if self._is_worker_running(worker):
                worker.wait(2000)
                if self._is_worker_running(worker):
                    worker.terminate()
                    worker.wait(1000)
            setattr(self, attr, None)
        # --- SyncKnowledgeWorker: cooperative cancel (finishes current file).
        if self._sync_worker is not None:
            try:
                self._sync_worker.disconnect()
            except (TypeError, RuntimeError):
                pass
            if self._is_worker_running(self._sync_worker):
                self._sync_worker.cancel()
                self._sync_worker.wait(3000)
                if self._is_worker_running(self._sync_worker):
                    logger.warning("UI: sync worker did not finish in 3s, terminating")
                    self._sync_worker.terminate()
                    self._sync_worker.wait(2000)
            self._sync_worker = None
        # --- VectorDedupWorker: no cancel mechanism (scan+delete is fast),
        # just wait briefly so its signals don't fire into destroyed widgets.
        if self._dedup_worker is not None:
            try:
                self._dedup_worker.disconnect()
            except (TypeError, RuntimeError):
                pass
            if self._is_worker_running(self._dedup_worker):
                self._dedup_worker.wait(3000)
                if self._is_worker_running(self._dedup_worker):
                    logger.warning("UI: dedup worker did not finish in 3s, terminating")
                    self._dedup_worker.terminate()
                    self._dedup_worker.wait(2000)
            self._dedup_worker = None
        # --- InstallDepsWorker: no cancel mechanism, just wait.
        if self._deps_worker is not None:
            try:
                self._deps_worker.disconnect()
            except (TypeError, RuntimeError):
                pass
            if self._is_worker_running(self._deps_worker):
                self._deps_worker.wait(2000)
                if self._is_worker_running(self._deps_worker):
                    self._deps_worker.terminate()
                    self._deps_worker.wait(1000)
            self._deps_worker = None
        # --- 强杀残留的孤儿 worker：wait 超时保住的引用，退出前再等一次。
        # 多数此时已经跑完（只是当时没等及）；还在跑的 daemon 线程随进程退出
        # 由 OS 回收——但绝不能在这里丢引用（sip 析构运行中的 QThread → qFatal）。
        for orphan in getattr(self, "_orphan_workers", []):
            try:
                orphan.wait(500)
            except RuntimeError:
                pass
        self._orphan_workers = []
        # --- Release agent resources: MCP subprocesses, httpx client, RAG.
        # 线程被 terminate() 强杀时，它可能正持有这些子系统内部的锁，此处
        # 任何取锁操作都会永久阻塞 → 直接跳过，交给进程退出时由 OS 回收
        # （MCP 子进程是 start_new_session，shell_run 子进程有 atexit 钩子）。
        if self._agent is not None and not getattr(self, "_worker_terminated", False):
            try:
                self._agent.tools.shutdown()
            except Exception as e:
                logger.warning("UI: shutdown error: %s", e)
            # agent.close() 释放 fact-extraction 专用的 LLMClient（独立
            # httpx 连接池）。_rebuild_agent() 会做，但窗口直接关闭时不会走
            # 那条路径，连接池会随进程残留。
            try:
                self._agent.close()
            except Exception as e:
                logger.warning("UI: agent close error: %s", e)
        if self._llm is not None:
            try:
                self._llm.close()
            except Exception as e:
                logger.warning("UI: llm close error: %s", e)
        # 辅助模型（投机解码用）同样要关：旧实现只关 _llm，本地辅助权重
        # （~1.6GB）在关窗口时泄漏——进程退出前一直占着。
        # 先停闲时逐章摘要调度器：它可能在收尾时临时加载/使用辅助引擎，
        # 必须在 aux close 之前停止，避免竞态（stop 只置位，进行中的一章
        # 生成最多再跑几十秒即自行退出，不影响后续 close）。
        sched = getattr(self, "_summary_scheduler", None)
        if sched is not None:
            try:
                sched.stop()
            except Exception as e:
                logger.warning("UI: summary scheduler stop error: %s", e)
        if getattr(self, "_aux_llm", None) is not None:
            try:
                self._aux_llm.close()
            except Exception as e:
                logger.warning("UI: aux llm close error: %s", e)
            self._aux_llm = None

        # --- Remove the QSignalLogHandler from the root logger.
        # Without this, the handler (which holds a reference to the QPlainTextEdit
        # via its signal slot) keeps a C++ object reference alive after the widget
        # is destroyed. Any subsequent log call will emit message_received into
        # freed memory → RuntimeError.
        # 用**本窗口自己的** handler，而不是模块级全局：若创建过第二个窗口
        # （或窗口重建），先关的窗口会误删后建窗口的 handler。
        handler = getattr(self, "_log_handler", None) or _LOG_HANDLER
        if handler is not None:
            root = logging.getLogger()
            try:
                root.removeHandler(handler)
            except Exception:
                pass
            # Remove the handler from logging._handlerList IN-PLACE.
            #
            # logging.shutdown() is registered via atexit and its signature is
            #   def shutdown(handlerList=_handlerList):
            # The default argument binds to the list object at function
            # definition time.  If we replace _handlerList with a new list
            # (_handlerList = [...]), the default argument still points to the
            # OLD list, so shutdown() would still see the deleted handler.
            # Using slice assignment (_handlerList[:] = [...]) mutates the
            # list IN-PLACE, so the default argument sees the updated list.
            #
            # Without this, atexit shutdown() calls getattr(h, 'flushOnClose')
            # on a QSignalLogHandler whose Qt C++ object is already deleted,
            # raising RuntimeError.
            import logging as _logging
            try:
                _logging._handlerList[:] = [
                    wr for wr in _logging._handlerList
                    if wr() is not handler
                ]
            except Exception:
                pass
            try:
                handler.close()
            except Exception:
                pass
            # 模块级全局必须置空，否则 handler 及其 Qt 包装常驻进程。
            if handler is _LOG_HANDLER:
                globals()["_LOG_HANDLER"] = None
            self._log_handler = None
        try:
            from ..trace import close_all as _close_all_tracers
            _close_all_tracers()
        except Exception:
            pass
        super().closeEvent(event)


def run() -> None:
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":  # pragma: no cover
    run()
