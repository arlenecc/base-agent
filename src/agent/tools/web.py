"""Web tools: web_scan (fetch + extract text) and webexec_js (browser control)."""
from __future__ import annotations

import concurrent.futures
import ipaddress
import json
import os
import re
import socket
import threading
import time
from typing import Any, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import httpx

try:
    from bs4 import BeautifulSoup  # type: ignore
except Exception:  # pragma: no cover - bs4 optional at runtime
    BeautifulSoup = None  # type: ignore

from ..config import AgentConfig
from .base import Tool, ToolRegistry, ToolResult

# 单次抓取最多读入的字节数。httpx 的非流式 get() 会把整个响应体读进内存，
# 一个几 GB 的文件/流式接口就能把进程打满。
_MAX_FETCH_BYTES = 8 * 1024 * 1024
# 交给 BeautifulSoup 的字符上限：建完整 DOM 的内存峰值可达响应体的数十倍。
# 上面只限制了下载量，解析量还得单独限一道。
_MAX_PARSE_CHARS = 2 * 1024 * 1024
# 手动跟随的重定向上限（与 httpx 默认一致）。
_MAX_REDIRECTS = 5
# ---- web_scan 增强：动态页 / API 数据源 / iframe（2026-10-24）----
# 现代站点大量内容是 JS 异步渲染的（Azure Search UI、React SPA 等），
# 直接抓 HTML 只会得到 "Loading jobs please wait..." 这类空壳。web_scan
# 在不引入新工具、不引浏览器的前提下做三层兜底：
#   1) JSON 直采：响应体本身就是 JSON（模型给了 API 端点）→ 结构化摘要；
#   2) iframe 嵌套：抓子框架内容并拼回（有深度/数量上限）；
#   3) 端点发现：页面看着是「JS 渲染空壳」时，从内联脚本与同源 .js 里挖
#      候选 API 端点，逐个试探，命中即返回其数据。
_MAX_IFRAMES = 3            # 最多深入几个 iframe
_MAX_JS_FILES = 6           # 最多下载几个同源 .js 挖端点
_MAX_API_CANDIDATES = 8     # 最多试探几个候选 URL（含参数变体）
_MAX_SUB_FETCHES = 10       # 单次 web_scan 的子请求总上限
_DISCOVERY_DEADLINE_S = 25.0  # 发现阶段的总时间预算（含子请求）
_MIN_VISIBLE_CHARS = 200    # 可见文本少于此长度视为「空壳」
# 真实浏览器 UA：自定义 UA（base-agent/0.1）会被大量 CDN 直接 403/挑战页，
# 新闻媒体站（cnn.com 等）尤其严格。
_BROWSER_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
               "AppleWebKit/537.36 (KHTML, like Gecko) "
               "Chrome/131.0.0.0 Safari/537.36")
# 「空壳」特征串（加载提示/反爬挑战页）。
_LOADER_MARKERS = (
    "loading jobs please wait", "please wait while loading",
    "just a moment", "enable javascript", "checking your browser",
)
# 从脚本里挖端点：绝对 URL 或以 / 开头、含 api/ashx/asmx/svc/json/search 的路径。
# 注意 ``/`` 后的字符类必须用 ``*`` 不是 ``+``：``/api/...`` 里 ``/`` 与 ``api``
# 之间没有字符，``+`` 会永远匹配不上（实测踩过）。
_ENDPOINT_RE = re.compile(
    r"""["']((?:https?://[^"'\s]{4,160})|(?:/[A-Za-z0-9_\-./]*"""
    r"""(?:api|ashx|asmx|svc|json|search)[A-Za-z0-9_\-./?=&%]*))["']""",
    re.IGNORECASE,
)
# 明确不是数据端点的静态资源后缀。
_STATIC_ASSET_RE = re.compile(
    r"\.(?:png|jpe?g|gif|svg|css|js|woff2?|ttf|eot|ico|mp4|webp)(?:\?|$)",
    re.IGNORECASE,
)
# 透明代理 / VPN（Clash、WARP 等）把**所有**域名解析到 fake-ip 段
# 198.18.0.0/15（RFC 2544 基准测试网段，非真实内网）。ipaddress 把该段归为
# is_reserved，旧实现据此拦截 → 走代理的用户 web_scan 全部被误判为「私网」。
# 真实内网是 10/172.16-31/192.168/127/169.254，与 fake-ip 段互不重叠，
# 豁免它不放松对真正内网/云元数据的 SSRF 防护。
_FAKE_IP_NET = ipaddress.ip_network("198.18.0.0/15")


def _check_initial_url(url: str, allow_private: bool):
    """初始 URL 的私网/内网校验（SSRF 防护）。

    旧实现只校验 scheme，让 ``http://169.254.169.254/...`` 这类云元数据/
    内网地址可直接被模型读取。重定向目标始终由 ``_is_blocked_host`` 约束；
    这里把同样的约束补到**初始** URL，但保留 ``allow_private`` 开关以兼容
    本地调试扫 localhost 的合法需求。
    """
    if allow_private:
        return None
    host = urlparse(url).hostname or ""
    if _is_blocked_host(host, unresolvable_is_blocked=False):
        return ToolResult(
            False,
            error=(f"禁止访问私网/内网地址 {host or url[:80]}（SSRF 防护）。"
                   "如需访问本地或内网服务，请在配置中开启 web_allow_private_hosts。"),
        )
    return None


_DNS_CACHE_TTL = 60.0
_DNS_CACHE: dict = {}
_DNS_LOCK = threading.Lock()


def _resolve_host(host: str, timeout: float = 2.0):
    """带超时的 DNS 解析 + 短期缓存（防慢 DNS 阻塞与反复解析）。"""
    now = time.monotonic()
    with _DNS_LOCK:
        hit = _DNS_CACHE.get(host)
        if hit and hit[0] > now:
            return hit[1]
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        infos = pool.submit(socket.getaddrinfo, host, None).result(timeout)
    except Exception:
        infos = []
    finally:
        pool.shutdown(wait=False)
    with _DNS_LOCK:
        _DNS_CACHE[host] = (now + _DNS_CACHE_TTL, infos)
        if len(_DNS_CACHE) > 256:
            _DNS_CACHE.clear()
    return infos


def _is_blocked_host(host: str, unresolvable_is_blocked: bool = True) -> bool:
    """主机是否落在应拦截的网段（SSRF 防护）。

    follow_redirects=True 只约束协议不跨（http→file），管不了跨网络边界：
    公网 URL 可被 302 引到云元数据（169.254.169.254）、loopback、内网段。

    ``unresolvable_is_blocked``：解析失败时是否视为拦截。重定向目标默认
    拦截（不当跳转目标）；**初始 URL** 调用时传 False——离线/无 DNS 环境下
    把 ``example.com`` 这类公网域名误杀成私网反而破坏正常访问，解析失败应
    交由网络层（连接错误）处理，只对「明确解析到私网/回环 IP」拦截。
    """
    if not host:
        return True
    infos = _resolve_host(host)
    if not infos:
        return unresolvable_is_blocked  # 解析不了/超时：初始 URL 放行，重定向目标拦截
    for info in infos:
        ip_str = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_str.split("%")[0])
        except ValueError:
            return True
        if ip in _FAKE_IP_NET:
            # fake-ip 段（透明代理）不是真实内网，豁免（见 _FAKE_IP_NET 注释）。
            continue
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast or ip.is_unspecified):
            return True
    return False


def _strip_blocks_linear(text: str) -> str:
    """线性剥掉 ``<script>`` / ``<style>`` 块（bs4 缺失时的回退）。

    纯 ``str.find`` 扫描，任何输入 O(n)——正则回退（``<script.*?</script>``
    配 re.S）在超长且标签不闭合的 HTML 上会大量回溯（ReDoS）。
    """
    out: List[str] = []
    rest = text
    while True:
        # 找最早出现的 script / style 开标签
        idxs = [(rest.lower().find(f"<{tag}"), tag) for tag in ("script", "style")]
        idxs = [(i, t) for i, t in idxs if i >= 0]
        if not idxs:
            out.append(rest)
            break
        i, tag = min(idxs)
        out.append(rest[:i])
        close = rest.lower().find(f"</{tag}>", i)
        if close < 0:
            # 未闭合：丢弃剩余全部（正是正则回溯最坏的输入）
            break
        rest = rest[close + len(f"</{tag}>"):]
    return "".join(out)


def _truncate_marked(text: str, limit: int) -> str:
    """截断并**明确标注**——静默硬切会让模型把半截输出当成全文下结论。"""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n… [内容超过 {limit} 字符，已截断]"


def _read_capped(client, url: str) -> str:
    """GET ``url`` and return the body text, capped at ``_MAX_FETCH_BYTES``.

    **手动跟随重定向**（逐跳校验）：旧实现用 ``follow_redirects=True``，
    httpx 只禁跨协议跳转（→file://），管不了跨网络边界——公网 URL 可被
    302 引到云元数据 / loopback / 内网段（SSRF）。现在每跳都重新校验协议
    与目标网段（见 ``_is_blocked_host``）。

    流式读取优先：``client.get()`` 是非流式的——整个响应体会先完整读进内存，
    才轮到我们截断，对一个 2GB 的直链内存峰值仍然是 2GB。``client.stream()``
    让我们读够上限就关掉连接。测试替身/极简适配器可能只实现了 ``get()``，
    那条路径退化为「get 后截断」。
    """
    current = url
    for _hop in range(_MAX_REDIRECTS + 1):
        body, redirect = _fetch_once(client, current)
        if redirect is None:
            return body
        if not redirect.lower().startswith(("http://", "https://")):
            return "__HTTP_ERROR__redirect to non-http(s) blocked"
        if _is_blocked_host(urlparse(redirect).hostname or ""):
            return "__HTTP_ERROR__redirect to private/loopback address blocked"
        current = redirect
    return "__HTTP_ERROR__too many redirects"


def _fetch_once(client, url: str):
    """单次请求（不自动跟随重定向）。

    Returns ``(body_text, None)`` 或 ``(None, next_url)``（3xx 跳转）。
    """
    if hasattr(client, "stream"):
        chunks: list = []
        total = 0
        truncated = False
        try:
            with client.stream("GET", url, follow_redirects=False) as resp:
                if 300 <= resp.status_code < 400:
                    loc = resp.headers.get("location")
                    if loc:
                        return None, urljoin(url, loc)
                    return f"__HTTP_ERROR__{resp.status_code}", None
                if resp.status_code >= 400:
                    return f"__HTTP_ERROR__{resp.status_code}", None
                for block in resp.iter_bytes(chunk_size=65536):
                    if not block:
                        continue
                    remaining = _MAX_FETCH_BYTES - total
                    if remaining <= 0:
                        truncated = True
                        break
                    if len(block) > remaining:
                        chunks.append(block[:remaining])
                        total += remaining
                        truncated = True
                        break
                    chunks.append(block)
                    total += len(block)
                encoding = getattr(resp, "encoding", None) or "utf-8"
            text = b"".join(chunks).decode(encoding, errors="replace")
            del chunks
            if truncated:
                text += f"\n… [响应超过 {_MAX_FETCH_BYTES // (1024 * 1024)} MB，已截断]"
            return text, None
        except AttributeError:
            # 仅当 client 没有真正的 stream 实现（测试替身/残缺实现）才回退。
            pass
        except Exception:
            # 真实传输失败（超时/断流/连接错误）必须向上抛：否则会对同一 URL
            # 再发一次完整请求（最坏 2×30s 且重复下载），且已读内容被整段丢弃。
            raise

    resp = client.get(url, follow_redirects=False)
    try:
        if 300 <= resp.status_code < 400:
            loc = resp.headers.get("location")
            if loc:
                return None, urljoin(url, loc)
            return f"__HTTP_ERROR__{resp.status_code}", None
        if resp.status_code >= 400:
            return f"__HTTP_ERROR__{resp.status_code}", None
        # 优先按字节裁剪（真实 httpx 的 .content），拿不到字节时退化为
        # .text（更轻量的响应/测试替身只实现 text）。
        raw = getattr(resp, "content", None)
        if isinstance(raw, (bytes, bytearray)):
            truncated = len(raw) > _MAX_FETCH_BYTES
            text = raw[:_MAX_FETCH_BYTES].decode(
                getattr(resp, "encoding", None) or "utf-8", errors="replace")
            del raw
        else:
            text = resp.text or ""
            truncated = len(text) > _MAX_FETCH_BYTES
            text = text[:_MAX_FETCH_BYTES]
    finally:
        resp.close()

    if truncated:
        text += f"\n… [响应超过 {_MAX_FETCH_BYTES // (1024 * 1024)} MB，已截断]"
    return text, None


def _visible_text(html: str) -> str:
    """HTML → 可见文本（剥 script/style/noscript，去空行）。bs4 缺失时线性回退。"""
    if BeautifulSoup is not None:
        soup = BeautifulSoup(html[:_MAX_PARSE_CHARS], "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        content = soup.get_text(separator="\n")
    else:
        # bs4 缺失时的线性降噪回退：**不用正则**处理 script/style 块——
        # `<script.*?</script>` 配 re.S 在超长且标签不闭合的输入上会大量回溯
        # （ReDoS）。改用 str.find 线性扫描，任何输入都是 O(n)。
        content = _strip_blocks_linear(html[:_MAX_PARSE_CHARS])
        content = re.sub(r"<[^>]+>", " ", content)
    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    return "\n".join(lines)


def _looks_xml_feed(text: str) -> bool:
    """响应体是 RSS/Atom feed（新闻站的通用结构化数据源）。

    不要求 ``<?xml`` 声明——hnrss 等生成器的输出直接以 ``<rss`` 开头。
    """
    head = (text or "").lstrip()[:300].lower()
    return head.startswith(("<?xml", "<rss", "<feed")) \
        or ("<rss" in head and "<channel" in head) \
        or ("<feed" in head and "<entry" in head)


def _summarize_feed(text: str, url: str, max_items: int = 20) -> str:
    """把 RSS/Atom feed 压成「标题 | 链接 | 日期 | 摘要」的条目列表。

    新闻站的 feed 是最稳的信息源（纯 XML、体积小、无反爬），比抓首页 HTML
    靠谱得多。解析失败退回 _visible_text（feed 也是 XML，正文提取能剥出
    title/description 的混合文本，聊胜于无）。
    """
    import xml.etree.ElementTree as ET
    try:
        # 真实世界的 feed 常含 XML 1.0 非法控制字符（\x00-\x08 等，多来自
        # 用户投稿内容）——ET 解析直接抛 not well-formed。剥掉后再解析。
        cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "",
                         text or "", flags=re.S)
        root = ET.fromstring(cleaned.encode("utf-8", errors="ignore"))
    except Exception:
        visible = _visible_text(text)
        return f"[XML feed] {url}\n{visible[:4000]}" if visible.strip() \
            else f"[XML feed] {url}\n（feed 解析失败）"

    def _txt(el) -> str:
        return (el.text or "").strip() if el is not None else ""

    def _link(el) -> str:
        # Atom 的链接在 <link href="...">；RSS 在 <link> 文本里。
        for child in el:
            if child.tag.rsplit("}", 1)[-1] == "link":
                href = child.get("href") or _txt(child)
                if href:
                    return href
        return ""

    def _date(el) -> str:
        for name in ("pubDate", "published", "updated", "date"):
            for child in el.iter():
                if child.tag.rsplit("}", 1)[-1] == name:
                    return _txt(child)
        return ""

    items: List[str] = []
    channel_title = ""
    for chan in root.iter():
        if chan.tag.rsplit("}", 1)[-1] == "channel":
            channel_title = _txt(chan.find("title")) or _txt(
                next((c for c in chan if c.tag.rsplit("}", 1)[-1] == "title"), None))
            break
    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag not in ("item", "entry"):
            continue
        title = _txt(next((c for c in el if c.tag.rsplit("}", 1)[-1] == "title"), None))
        link = _link(el)
        desc = _txt(next((c for c in el if c.tag.rsplit("}", 1)[-1] in
                          ("description", "summary", "content")), None))
        date = _date(el)
        if not title and not link:
            continue
        line = f"- {title or link}"
        if date:
            line += f"（{date}）"
        if link:
            line += f"\n  {link}"
        if desc and desc != title:
            # feed 的 description 常是内嵌 HTML（<p>、<a> 等），剥成纯文本，
            # 换行压成空格——否则会打断「- 标题」条目结构。
            clean_desc = _visible_text(desc).strip() or desc
            line += f"\n  {' '.join(clean_desc.split())[:220]}"
        items.append(line)
        if len(items) >= max_items:
            break
    head = f"[RSS/Atom feed] {url}" + (f"（{channel_title}）" if channel_title else "")
    if not items:
        return f"{head}\n（未解析出条目；正文提取：{_visible_text(text)[:2000]}）"
    body = "\n".join(items)
    return f"{head}\n共列出 {len(items)} 条\n{body}"


def _discover_feed_links(html: str, url: str) -> List[str]:
    """从 HTML <head> 里发现声明的 RSS/Atom feed（<link rel="alternate">）。"""
    feeds: List[str] = []
    for m in re.findall(
            r"""<link[^>]+rel=["']alternate["'][^>]*>""", html or "", re.I):
        if not re.search(r"""type=["']application/(?:rss|atom)\+xml""", m, re.I):
            continue
        href = re.search(r"""href=["']([^"']+)["']""", m, re.I)
        if href:
            feeds.append(urljoin(url, href.group(1).strip()))
    return feeds


def _looks_js_rendered(text: str) -> bool:
    """可见文本是否薄到像「JS 渲染空壳」（或含加载提示串）。"""
    t = (text or "").strip().lower()
    if len(t) < _MIN_VISIBLE_CHARS:
        return True
    return any(marker in t for marker in _LOADER_MARKERS)


def _summarize_json(obj: Any, max_items: int = 10,
                    max_chars: int = 6000) -> str:
    """把任意 JSON 响应压成「模型可读」的结构化摘要（不原样倾倒几十万字符）。"""
    items: List[Any] = []
    lines: List[str] = []
    key: Optional[str] = None
    if isinstance(obj, dict):
        lines.append("JSON 对象，顶层键: " + ", ".join(list(obj)[:20]))
        for k in ("Results", "results", "items", "data", "value", "jobs"):
            v = obj.get(k)
            if isinstance(v, list) and v:
                items, key = v, k
                break
        if key is None:
            for k, v in obj.items():
                if isinstance(v, list) and v and k not in ("Facets", "facets"):
                    items, key = v, k
                    break
        if key is not None:
            cnt = obj.get("Count") or obj.get("count") or obj.get("total")
            lines.append(f"列表字段「{key}」: {len(items)} 项"
                         + (f"（总数 {cnt}）" if cnt else ""))
    elif isinstance(obj, list):
        items = obj
        lines.append(f"JSON 数组: {len(items)} 项")
    for it in items[:max_items]:
        if isinstance(it, dict):
            # Azure Search 之类的响应把实体嵌在内层（如 Document），自动展开
            pick = {k: v for k, v in it.items()
                    if isinstance(v, (str, int, float, bool)) and not k.startswith("@")}
            if len(pick) <= 2:
                inner = it.get("Document") or it.get("document") or it.get("doc")
                if isinstance(inner, dict):
                    pick = {k: v for k, v in inner.items()
                            if isinstance(v, (str, int, float, bool))}
            pick = {k: (v if not isinstance(v, str) or len(v) < 160 else v[:157] + "…")
                    for k, v in list(pick.items())[:14]}
            lines.append("- " + json.dumps(pick, ensure_ascii=False)[:400])
        else:
            lines.append(f"- {str(it)[:240]}")
    if len(items) > max_items:
        lines.append(f"… （其余 {len(items) - max_items} 项从略）")
    out = "\n".join(lines)
    if len(out) > max_chars:
        out = out[:max_chars] + "\n… [摘要超过字符上限，已截断]"
    return out or "（JSON 无可用字段）"


def _try_parse_json(text: str) -> Optional[Any]:
    """响应体是 JSON 时返回解析结果，否则 None（截断/HTML 都安全返回 None）。"""
    s = (text or "").lstrip()
    if not s or s[0] not in "{[":
        return None
    try:
        return json.loads(s[:_MAX_PARSE_CHARS])
    except (ValueError, RecursionError):
        return None


def _extract_iframe_urls(html: str, base_url: str) -> List[str]:
    """挖 <iframe src>（绝对化 + 去重 + 只留 http(s)）。"""
    urls: List[str] = []
    seen: set = set()
    if BeautifulSoup is not None:
        soup = BeautifulSoup(html[:_MAX_PARSE_CHARS], "html.parser")
        srcs = [f.get("src") for f in soup.find_all("iframe")]
    else:
        srcs = re.findall(r"<iframe[^>]+src=[\"']([^\"']+)[\"']", html, re.I)
    for src in srcs:
        if not src or not isinstance(src, str):
            continue
        abs_url = urljoin(base_url, src.strip())
        p = urlparse(abs_url)
        if p.scheme not in ("http", "https") or not p.netloc:
            continue
        if abs_url in seen:
            continue
        seen.add(abs_url)
        urls.append(abs_url)
    return urls


def _same_origin(a: str, b: str) -> bool:
    pa, pb = urlparse(a), urlparse(b)
    return (pa.scheme, pa.netloc) == (pb.scheme, pb.netloc)


def _sub_fetch_allowed(page_url: str, target: str) -> bool:
    """子请求（iframe / 候选端点）目标是否放行。

    同源仍做**字面量主机**判定：用户选择访问公网站点不代表授权访问
    ``http://localhost/...`` 这类同源假象（DNS rebinding / hosts 劫持场景）；
    只对无法解析的域名放宽，避免透明代理的 fake-ip 段误杀。

    透明代理/VPN 环境下所有域名都解析到 fake-ip 段（198.18.x.x），严格判定
    会把一切误判成内网（实测本机就是这样，导致所有候选端点被跳过）——同源
    豁免让这类环境可用，同时不放松对真正跨网目标的防护。
    """
    host = urlparse(target).hostname or ""
    if _same_origin(target, page_url):
        # 同源不等于安全：字面量 localhost/127.0.0.1/私网 IP 一律拒绝；
        # 域名解析失败时放行给网络层（fake-ip/离线环境兼容）。
        return not _is_blocked_host(host, unresolvable_is_blocked=False)
    return not _is_blocked_host(host)


def _scan_endpoints(blob: str, page_url: str) -> List[str]:
    """从脚本文本里挖候选数据端点（去重、去静态资源、同源优先）。"""
    out: List[str] = []
    seen: set = set()
    for raw in _ENDPOINT_RE.findall(blob or ""):
        if isinstance(raw, tuple):
            raw = raw[0]
        cand = raw.strip()
        if not cand or _STATIC_ASSET_RE.search(cand):
            continue
        abs_url = cand if cand.startswith("http") else urljoin(page_url, cand)
        p = urlparse(abs_url)
        if p.scheme not in ("http", "https") or not p.netloc:
            continue
        if abs_url in seen or abs_url == page_url:
            continue
        seen.add(abs_url)
        out.append(abs_url)
    # 同源的排前面（跨域端点大概率不是本站数据）
    out.sort(key=lambda u: (not _same_origin(u, page_url),))
    return out


def _mining_literals(blob: str, limit: int = 4) -> List[str]:
    """从脚本文本里挖「短标识符字面量」当查询参数值候选。

    用途：端点多形如 ``/api/X?Param=``（页面用 ``+变量`` 拼值），值候选只能
    从脚本自身找——如 Azure Search UI 的 settings 里 ``module:"job"``，
    ``job`` 正是该站搜索接口的可用值。

    优先取 **语义键的值**（module/type/category/mode/kind/entity/source/feed），
    再退回泛化的短词扫描；后者在特性检测脚本里大量出现
    （ontouchstart/touch…），价值低，只作补充。
    """
    out: List[str] = []
    seen: set = set()
    for key in ("module", "type", "category", "mode", "kind", "entity",
                "source", "feed", "searchtype"):
        for m in re.findall(rf'{key}\s*:\s*["\']([a-z][a-z0-9_\-]{{1,20}})["\']',
                            blob or "", re.I):
            if m not in seen:
                seen.add(m)
                out.append(m)
            if len(out) >= limit:
                return out
    for m in re.findall(r"""["']([a-z][a-z0-9_]{2,15})["']""", blob or ""):
        if m in seen or m in ("true", "false", "null", "none", "undefined"):
            continue
        seen.add(m)
        out.append(m)
        if len(out) >= limit:
            break
    return out


class WebScanTool(Tool):
    # 纯只读网络 I/O：可与其它只读工具并发（op 级门面规则不适用）。
    parallel_safe = True
    name = "web_scan"
    description = (
        "Fetch a URL and return its usable content. Handles three shapes: "
        "(1) normal HTML → visible text; (2) a JSON API endpoint → structured "
        "summary of the payload; (3) JS-rendered/empty-shell pages → follows "
        "iframes and auto-discovers the page's own XHR/JSON endpoints (from "
        "inline and same-origin scripts) and returns their data when found. "
        "Use raw=true to get the original HTML; render=true to first render "
        "with an attached browser bridge (needs browser_endpoint) for "
        "JS-heavy pages. Extracted text is capped at 8000 chars (raw HTML at "
        "20000) -- use a more specific URL if you need the omitted part. "
        "Private/loopback hosts are blocked unless web_allow_private_hosts is on."
    )
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "Absolute http(s) URL to fetch (private hosts blocked by default)."},
            "raw": {"type": "boolean", "description": "Return raw HTML instead of extracted text (default false)."},
            "render": {"type": "boolean", "description": "Render the page in an attached browser first (requires browser_endpoint) and return the rendered text. For JS-heavy/SPA pages."},
        },
        "required": ["url"],
    }

    config: AgentConfig
    registry: ToolRegistry
    _http: httpx.Client  # shared connection pool (lazy-init per instance)

    def bind(self, config: AgentConfig, registry: ToolRegistry) -> None:
        self.config = config
        self.registry = registry
        # follow_redirects=False：重定向由 _read_capped **手动**跟随并逐跳
        # 校验目标网段（SSRF 防护），httpx 的自动跟随只禁跨协议、不管跨网络。
        #
        # 连接级自动重试：跨境目标「TLS 握手超时」是间歇性的（实测同一 URL
        # 一次成功一次 ConnectTimeout），GET 的连接建立阶段重试是安全的。
        # HTTPTransport(retries=N) 只重试连接建立（含握手），不重试请求本身。
        #
        # web_proxy：显式代理（http://host:port）。httpx 默认只读环境变量
        # （HTTP(S)_PROXY），不读 macOS/Windows 系统代理设置——GUI 启动的
        # 应用常没有代理环境变量，直连被墙目标就是「永远 30s 超时」。配置
        # web_proxy 后所有 web_scan 走该代理。
        #
        # UA 用真实浏览器串：`base-agent/0.1` 这类自定义 UA 会被大量 CDN
        # （Cloudflare 等）直接 403/挑战页，cnn.com 之类媒体站尤其严格。
        proxy = (getattr(self.config, "web_proxy", "") or "").strip() or None
        transport = httpx.HTTPTransport(retries=2, proxy=proxy) if proxy \
            else httpx.HTTPTransport(retries=2)
        self._http = httpx.Client(
            # 15s 读超时（原 30s）：大型媒体站首页（cnn.com 等）数 MB HTML +
            # 跨境直连慢时，30s ReadTimeout 后还要再走 20s discovery 挖掘，
            # 单次 web_scan 拖到 60s 才失败（超出并行 allow）——模型卡在
            # 第一步绕路。15s 快速失败，错误信息引导 lite/feed 入口，模型
            # 更快转向可达的数据源。
            timeout=15.0, follow_redirects=False, transport=transport,
            headers={"User-Agent": _BROWSER_UA,
                     "Accept": "text/html,application/xhtml+xml,"
                               "application/xml;q=0.9,*/*;q=0.8",
                     "Accept-Language": "en-US,en;q=0.9,zh-CN;q=0.8,zh;q=0.7"})

    def run(self, url: str, raw: bool = False, render: bool = False) -> ToolResult:
        # raw / render 参数归一化：模型会把 false 传成**字符串** "false"（实测），
        # 字符串恒为 truthy → 全部请求都走 raw 模式返回 20k 原始 HTML，
        # 正文提取/截断/feed 解析全部被绕过（模型拿不到可用正文 → 反复重抓）。
        if not isinstance(raw, bool):
            raw = str(raw).strip().lower() not in ("false", "0", "", "no", "off")
        if not isinstance(render, bool):
            render = str(render).strip().lower() not in ("false", "0", "", "no", "off")
        # 协议白名单：url 由模型提供，不加限制的话 file:// / gopher:// 等
        # 可被用来读取本地文件或探测内网。
        if not url.lower().startswith(("http://", "https://")):
            return ToolResult(False, error=f"Only http/https URLs are supported: {url[:80]}")
        blocked = _check_initial_url(url, getattr(self.config, "web_allow_private_hosts", False))
        if blocked is not None:
            return blocked
        # render=true：先经浏览器 bridge 渲染（合并自原 webexec_js 的能力），
        # 拿到渲染后的文本直接返回；不再走静态抓取。
        if render:
            return self._render_via_bridge(url)
        http = getattr(self, "_http", None)
        if http is None:
            return ToolResult(False, error="web_scan 未绑定（registry.bind 未执行）")
        try:
            text = _read_capped(http, url)
        except httpx.TimeoutException as e:
            # 传输层错误透出 httpx 原文（如 "[Errno 61] Connection refused"）
            # 对模型难以据此改参数。分类给出可操作提示：大型媒体站首页普遍
            # 重 JS + 数 MB HTML，直连常超时——引导模型换轻量入口（lite/
            # 文本版、RSS feed）而不是原样重试。
            return ToolResult(
                False,
                error=f"Request failed (network unreachable or timed out after 15s): "
                      f"{type(e).__name__}: {e}. Large media sites (cnn.com etc.) "
                      f"often time out — try a lighter entry point of the same "
                      f"site (e.g. lite.cnn.com / text-only version / its RSS "
                      f"feed at a feeds.* or rss.* subdomain, discoverable from "
                      f"the homepage's <link rel=alternate>), or diagnose with "
                      f"shell_run(curl -I <url>).",
            )
        except httpx.HTTPError as e:
            return ToolResult(False, error=f"Request failed: {type(e).__name__}: {e}")
        except Exception as e:
            return ToolResult(False, error=f"Request failed: {type(e).__name__}: {e}")
        if text.startswith("__HTTP_ERROR__"):
            return ToolResult(False, error=f"HTTP {text[len('__HTTP_ERROR__'):]}")
        if raw:
            return ToolResult(True, output=_truncate_marked(text, 20000))

        # ---- 形状 0：响应体本身就是 RSS/Atom feed（新闻站的数据源）----
        # 新闻站首页普遍重 JS + 反爬，而 feed 是纯 XML、轻量、无挑战页。
        # 模型给 feed URL（或模型发现 HTML 里的 feed 后跟进）时直接结构化输出。
        if _looks_xml_feed(text):
            return ToolResult(
                True,
                output=_truncate_marked(_summarize_feed(text, url), 20000))

        # ---- 形状 1：响应体本身就是 JSON（API 类数据源）----
        # 模型直接给 JSON 端点时，旧实现会把它当 HTML 剥成一行乱码。
        payload = _try_parse_json(text)
        if payload is not None:
            return ToolResult(
                True,
                output=_truncate_marked(
                    f"[JSON 响应] {url}\n{_summarize_json(payload)}", 20000))

        # ---- 形状 2/3：HTML ----
        visible = _visible_text(text)
        sections: List[str] = [visible] if visible else []
        notes: List[str] = []

        # iframe 嵌套：子框架内容拼回（站内常用 iframe 嵌搜索/列表组件）。
        for ifr in _extract_iframe_urls(text, url)[:_MAX_IFRAMES]:
            if not _sub_fetch_allowed(url, ifr):
                notes.append(f"[iframe 已跳过（内网/回环目标）] {ifr}")
                continue
            try:
                sub = _read_capped(http, ifr)
            except Exception as e:
                notes.append(f"[iframe 抓取失败] {ifr}: {type(e).__name__}")
                continue
            if sub.startswith("__HTTP_ERROR__"):
                continue
            sub_visible = _visible_text(sub)
            if sub_visible.strip():
                sections.append(f"[iframe: {ifr}]\n{sub_visible}")

        # ---- 形状 3：JS 渲染空壳 → 先试站点声明的 RSS/Atom，再挖数据端点 ----
        # 新闻/媒体站几乎都在 <head> 里声明 feed（<link rel="alternate"
        # type="application/rss+xml">）；feed 是纯 XML 无反爬，比首页可靠得多，
        # 且轻量（ cnn.com 首页 30s 读不完，feed 几十 KB）。
        if _looks_js_rendered(visible):
            for feed_url in _discover_feed_links(text, url)[:2]:
                try:
                    sub = _read_capped(http, feed_url)
                except Exception:
                    continue
                if sub.startswith("__HTTP_ERROR__") or not _looks_xml_feed(sub):
                    continue
                sections.append(_summarize_feed(sub, feed_url, max_items=15))
                notes.append(f"[提示] 正文取自站点声明的 feed {feed_url}")
                break
            if not any(s.startswith("[RSS/Atom feed]") for s in sections):
                sections, notes = self._discover_and_fetch(
                    http, url, text, sections, notes)

        if notes:
            sections.append("\n".join(notes))
        out = "\n\n".join(s for s in sections if s.strip())
        # 输出上限 8000（原 20000=全局 L0 硬帽贴边）：本地 2B/4B 模型的注意力
        # 撑不住 20k 工具结果——实测塞满 20k 后模型直接 57 字符收尾不做总结；
        # 8k 字符 ≈ 5k token，与 raw 配额（30000×0.4）匹配，不会一轮就把预算
        # 吃穿导致上轮正文被折叠（模型失忆 → 重抓死循环）。
        out = _truncate_marked(out, 8000)
        if not out.strip():
            # 仍然空：把已发现的候选端点回给模型（比一句「无内容」有用）。
            cands = _scan_endpoints(text, url)
            hint = ("页面未提取到可见文本（可能是纯 JS 渲染或需要登录）。"
                    "可尝试 raw=true 查看原始 HTML。")
            if cands:
                hint += " 页面脚本中发现的候选数据端点:\n" + "\n".join(
                    f"  - {c}" for c in cands[:_MAX_API_CANDIDATES])
            return ToolResult(True, output=_truncate_marked(hint, 20000))
        # 提示语区分「可见文本少」与「有加载特征串」，并告知正文已在上方——
        # 旧文案一律说「页面为 JS 动态渲染」，模型容易误以为上方正文无效。
        if _looks_js_rendered(visible):
            if visible.strip():
                reason = ("含加载特征串" if any(m in visible.lower()
                          for m in _LOADER_MARKERS)
                          else f"可见文本仅 {len(visible.strip())} 字符")
                out += (f"\n\n[提示] 页面可见文本较少（{reason}），可能需要 "
                        f"JS 渲染或登录；上方为已提取到的正文。如内容不完整，"
                        f"可尝试 raw=true 查看原始 HTML。")
            else:
                out += ("\n\n[提示] 未提取到任何可见文本：页面很可能是纯 JS "
                        "渲染、需要登录或仅对浏览器 UA 开放。可尝试 raw=true "
                        "查看原始 HTML，或改用目标站点的公开 API。")
        # 12000 截断已在上方完成（含 JS 渲染提示之后），此处直接返回。
        return ToolResult(True, output=out)

    def _render_via_bridge(self, url: str) -> ToolResult:
        """render=true 时：经浏览器 bridge 导航并取渲染后的可见文本。

        合并自原 webexec_js 的「浏览器渲染」能力：对 JS 重/SPA 页面，静态抓取
        只能拿到空壳，这里让已连接的浏览器真实渲染后再取 innerText。依赖
        config.browser_endpoint（Playwright 式 HTTP bridge）。
        """
        endpoint = (getattr(self.config, "browser_endpoint", "") or "").strip()
        if not endpoint:
            return ToolResult(False, error=(
                "render=true 需要浏览器 bridge：请先在配置里设置 browser_endpoint "
                "（Playwright HTTP bridge，如 http://localhost:9222）。未配置时可"
                "先用默认抓取（web_scan 会自动走 RSS/JSON/端点发现兜底）。"
            ))
        # 取渲染后的可见文本（含必要的等待由 bridge 自行处理）。
        payload = {
            "url": url,
            "script": ("document.body && document.body.innerText"
                       " ? document.body.innerText"
                       " : (document.documentElement || {}).innerText || ''"),
            "action": "",
            "selector": "",
            "value": "",
        }
        # 复用抓取用的连接池，但单次请求放宽到 60s：浏览器渲染（导航 +
        # JS 执行）远比静态 GET 慢，15s 会误判超时。不另建 client，
        # shutdown 时的 _http 回收即可覆盖，避免连接池泄漏。
        try:
            resp = self._http.post(endpoint.rstrip("/") + "/exec",
                                   json=payload, timeout=60.0)
        except Exception as e:
            return ToolResult(False, error=f"Browser bridge error: {e}")
        try:
            if resp.status_code >= 400:
                return ToolResult(False, error=f"HTTP {resp.status_code}: {resp.text[:500]}")
            try:
                data = (resp.json() if resp.headers.get("content-type", "")
                        .startswith("application/json") else {"result": resp.text})
            except ValueError:
                data = {"result": resp.text[:2000],
                        "note": "bridge 返回了非 JSON 内容，已按原文截断返回"}
        finally:
            resp.close()
        # 优先取 result 文本；渲染为空时提示。
        text = ""
        if isinstance(data, dict):
            for k in ("result", "text", "content", "innerText"):
                v = data.get(k)
                if isinstance(v, str) and v.strip():
                    text = v
                    break
        if not text:
            text = json.dumps(data, ensure_ascii=False)
        if not text.strip():
            return ToolResult(False, error=f"浏览器渲染后未取到文本（{url}），页面可能需登录或为空白")
        return ToolResult(True, output=_truncate_marked(text, 20000))

    # ------------------------------------------------------------------
    # 动态页兜底：从页面脚本里挖站点自己的数据端点并试探
    # ------------------------------------------------------------------

    def _discover_and_fetch(self, http, url: str, html: str,
                            sections: List[str], notes: List[str]):
        """空壳页的端点发现 + 试探。

        顺序：内联脚本 → 同源 .js（有数量/体积上限）。候选逐个 GET，命中
        「有实质内容的 JSON」即采用并停止（带总时间与总子请求预算）。
        """
        deadline = time.monotonic() + _DISCOVERY_DEADLINE_S
        budget = {"sub": _MAX_SUB_FETCHES}

        def _sub_fetch(u: str) -> Optional[str]:
            if budget["sub"] <= 0 or time.monotonic() > deadline:
                return None
            budget["sub"] -= 1
            try:
                return _read_capped(http, u)
            except Exception:
                return None

        # 1) 内联脚本（整页 HTML 里的脚本段）
        inline = "\n".join(
            m for m in re.findall(r"<script[^>]*>(.*?)</script>", html,
                                  re.S | re.I))
        candidates = _scan_endpoints(inline, url)

        # 2) 同源 .js 文件（挖得更深，如 azure-search-ui-settings.min.js）
        #    注意：这里**不能**过滤 .js——端点字符串恰恰藏在 .js 里（静态资源
        #    过滤只用于端点候选本身，不用于「要下载来挖端点的脚本」）。
        #    排序：名字像配置/接口的脚本优先（settings/config/api/search/app），
        #    端点声明最可能在那里；jquery 之类库脚本排最后。
        js_urls = []
        for m in re.findall(r"<script[^>]+src=[\"']([^\"']+)[\"']", html, re.I):
            abs_u = urljoin(url, m.strip())
            if _same_origin(abs_u, url):
                js_urls.append(abs_u)

        def _js_priority(u: str) -> int:
            name = u.rsplit("/", 1)[-1].lower()
            if re.search(r"setting|config|option|api|search|main|app|bundle", name):
                return 0
            return 1

        js_urls.sort(key=_js_priority)
        # (endpoint, 来源脚本文本) —— 参数值候选从同一脚本里挖
        found: List[Tuple[str, str]] = [(c, inline) for c in candidates]
        js_blobs: List[str] = []
        for ju in js_urls[:_MAX_JS_FILES]:
            blob = _sub_fetch(ju)
            if blob and not blob.startswith("__HTTP_ERROR__"):
                js_blobs.append(blob)
                for c in _scan_endpoints(blob, url):
                    if c not in [u for u, _ in found]:
                        found.append((c, blob))
            if time.monotonic() > deadline:
                break

        # 数据类端点优先（search/list/query/job/post/get…）；页面型候选
        # （.aspx/.html/.php…）排最后——它们是导航链接不是数据接口。
        _PAGE_EXT_RE = re.compile(r"\.(?:aspx?|html?|php|jsp|cfm)(?:\?|$)",
                                  re.I)

        def _data_ish(u: str) -> int:
            name = u.rsplit("/", 1)[-1].lower()
            if _PAGE_EXT_RE.search(name):
                return 2
            if re.search(r"search|list|query|find|job|post|data|feed", name):
                return 0
            return 1

        found.sort(key=lambda pair: _data_ish(pair[0]))

        # 查询片段挖掘：端点路径与查询串常**分开放在不同脚本**里
        # （如 settings js 只给 "/api/SearchIndex/GetSearch"，" ?SearchText="
        # 写在另一个 js 的拼接处，且常嵌在更长字符串里）。从所有脚本文本中
        # 提取 ``?Param=`` 形状的片段，供裸路径端点补全。
        query_frags: List[str] = []
        for blob in [inline] + list(js_blobs):
            for m in re.findall(r"\?([A-Za-z_][A-Za-z0-9_]{1,30})=", blob or ""):
                frag = f"?{m}="
                if frag not in query_frags:
                    query_frags.append(frag)
        # 查询片段排序：参数名像「检索词」的优先（SearchText/q/query/text/
        # keyword/filter/category…），ip/utm/token 之类靠后——前者才是列表
        # 数据接口的入参。
        def _frag_priority(f: str) -> int:
            name = f.lstrip("?").split("=")[0].lower()
            if re.search(r"search|query|^q$|keyword|text|filter|category|"
                         r"type|term|find", name):
                return 0
            if re.search(r"^ip|utm|token|key|lang|locale|v$|cb$", name):
                return 2
            return 1

        query_frags.sort(key=_frag_priority)
        # 值字面量也跨脚本汇总：查询参数名在一个 js、它的可用值（module:"job"）
        # 常在另一个 js 里。
        all_blobs = "\n".join([inline] + list(js_blobs))

        tried: List[str] = []
        for cand, src_blob in found:
            if len(tried) >= _MAX_API_CANDIDATES or time.monotonic() > deadline:
                break
            if not _sub_fetch_allowed(url, cand):
                notes.append(f"[端点已跳过（内网/回环目标）] {cand}")
                continue
            # 端点常是「裸路径」或 ``?Param=`` 前缀（值由页面用 +变量 拼）。
            # 每个候选最多 3 个变体（裸 / 通配 / 最佳字面量），避免一个坏候选
            # 吃光总预算。
            variants = [cand]
            if "?" in cand:
                base_part, q = cand.split("?", 1)
                if q.endswith("=") or "=&" in q or q == "":
                    prefix = q if q.endswith("=") else (q + "=" if q else "")
                    variants.append(f"{base_part}?{prefix}*")
                    for lit in _mining_literals(all_blobs, limit=1):
                        variants.append(f"{base_part}?{prefix}{lit}")
            elif query_frags:
                frag = query_frags[0]
                variants.append(cand + frag + "*")
                for lit in _mining_literals(all_blobs, limit=1):
                    variants.append(cand + frag + lit)
            for attempt in variants:
                if len(tried) >= _MAX_API_CANDIDATES or time.monotonic() > deadline:
                    break
                tried.append(attempt)
                body = _sub_fetch(attempt)
                if not body or body.startswith("__HTTP_ERROR__"):
                    continue
                data = _try_parse_json(body)
                if data is None:
                    continue
                summary = _summarize_json(data)
                # 「有实质内容」：至少解析出列表项或非空对象
                substantive = (isinstance(data, list) and data) or (
                    isinstance(data, dict) and any(
                        isinstance(v, list) and v for v in data.values()))
                if substantive and summary.strip() not in ("", "（JSON 无可用字段）"):
                    sections.append(
                        f"[自动发现的数据端点] {attempt}\n{summary}")
                    notes.append(
                        f"[提示] 页面为 JS 动态渲染，以上数据来自其脚本中发现的接口 {attempt}")
                    return sections, notes

        if tried:
            notes.append("[提示] 页面可见文本较少，已试探以下脚本中的数据端点但未取得可用数据: "
                         + ", ".join(tried))
        else:
            notes.append("[提示] 页面可见文本较少，未在脚本中发现数据端点")
        return sections, notes
