# -*- coding: utf-8 -*-
"""HTTP 基础层：共享会话、通用 GET+JSON（带重试）、东财/腾讯端点常量。"""
from __future__ import annotations

import atexit
import ipaddress
import socket
import time
from urllib.parse import urlsplit

import requests

EM_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/126.0.0.0 Safari/537.36"),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-CN,zh;q=0.9",
}

EM_SPOT_HOSTS = ("82.push2.eastmoney.com", "push2.eastmoney.com",
                 "1.push2.eastmoney.com")   # 行情集群单主机偶发不可达，轮换兜底
EM_SPOT_PATH = "/api/qt/clist/get"
EM_KLINE_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
TX_KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
TX_MINUTE_URL = "https://web.ifzq.gtimg.cn/appstock/app/day/query"   # 分时：近 5 个交易日
EM_POOL_BASE = "https://push2ex.eastmoney.com"


# ---------------------------------------------------------------- 出站守卫

# DNS 解析结果缓存：host → (检查时刻, 是否放行)。避免每次请求都做一次
# getaddrinfo（本项目一次复盘要发几百个请求，解析成本可观）。
# 代价：DNS 记录在 TTL 内变更不会被立刻发现（重绑定防护窗口 = TTL）。
_DNS_TTL = 300.0
_DNS_CACHE: dict[str, tuple[float, bool]] = {}


def _host_is_public(host: str) -> bool:
    """主机是否解析到公网地址（成功结果带 TTL 缓存；失败不缓存）。

    失败不缓存是刻意的：DNS 抖动是瞬时故障，缓存 5 分钟会把一次抖动放大成
    「整轮复盘全部拒发」。
    """
    cached = _DNS_CACHE.get(host)
    now = time.time()
    if cached and now - cached[0] < _DNS_TTL:
        return cached[1]
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError as e:                       # 解析失败：请求也必然失败，提前拒绝
        raise ValueError(f"主机无法解析: {host} ({e})") from e
    ok = True
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast or ip.is_unspecified):
            ok = False
            break
    _DNS_CACHE[host] = (now, ok)
    return ok


def _policy_check(url: str) -> str:
    """出站**策略**校验（确定性失败，不值得重试）→ 返回规范化 host。

    与 DNS 解析分开：协议/本机/内网字面量的判定是确定性的，重试多少次结果
    都一样；而 DNS 解析失败是**瞬时故障**（抖动），必须可重试（见
    `_http_get_json` 的重试循环）。
    """
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"仅允许 http/https 地址: {url[:80]}")
    host = parts.hostname.rstrip(".").lower()
    if host == "localhost" or host.endswith((".local", ".internal")):
        raise ValueError(f"拒绝访问本机/内网主机: {host}")
    return host


def assert_public_url(url: str) -> None:
    """出站 URL 守卫：只放行 http/https 且主机解析到公网地址的请求。

    拒绝 localhost / 环回 / 私有 / 链路本地 / 保留 / 组播地址——校验的是
    **解析后**的地址而不只是字面量（防"公网域名解析到内网"的重绑定）。
    本项目端点全是编译期常量、无用户输入，本校验是纵深防御而非输入过滤。

    2026-12-02：接入**统一出口** `_http_get_json`（此前只有竞价分时一个调用点
    走守卫，主取数路径完全不走）。DNS 解析按 host 缓存 TTL=_DNS_TTL 秒。
    """
    host = _policy_check(url)
    if not _host_is_public(host):
        raise ValueError(f"主机 {host} 解析到非公网地址，已拒绝")


# ---------------------------------------------------------------- 基础请求

_SESSION = requests.Session()  # 连接复用：200+ 只日K逐只请求时减少握手开销
_SESSION.headers.update(EM_HEADERS)

# 「独立观测」专用会话：东财在不同连接上会返回不同版本的历史数据（见
# pools.pool_raw），换连接才算一次独立观测。此前每次 fresh=True 都新建一个
# Session 且**从不 close** → 一轮复盘可泄漏 8~16 个连接池/套接字。
# 现在：复用一个会话对象，每次独立观测后丢弃其池化连接（保证仍是新连接），
# 进程退出时关闭会话。
_FRESH_SESSION: requests.Session | None = None


def _fresh_session() -> requests.Session:
    """独立观测用的会话（复用一个对象，不再每次新建）。"""
    global _FRESH_SESSION
    if _FRESH_SESSION is None:
        s = requests.Session()
        s.headers.update(EM_HEADERS)
        _FRESH_SESSION = s
    return _FRESH_SESSION


def _drop_pooled_connections(session: requests.Session) -> None:
    """丢弃会话的池化连接：下一次请求必须走**新连接**（独立观测的前提），
    但会话对象本身复用、不再泄漏。"""
    for adapter in getattr(session, "adapters", {}).values():
        pm = getattr(adapter, "poolmanager", None)
        if pm is not None:
            try:
                pm.clear()
            except Exception:                       # noqa: BLE001 清池失败不影响
                pass


def close_sessions() -> None:
    """关闭会话（进程收尾用；也可由测试显式调用）。"""
    global _FRESH_SESSION
    for s in (_SESSION, _FRESH_SESSION):
        try:
            if s is not None:
                s.close()
        except Exception:                           # noqa: BLE001
            pass
    _FRESH_SESSION = None


# 进程退出时关闭会话（2026-12-02 复审 B-6）：此前 close_sessions() **从未被
# 调用**（全仓零调用点、无 atexit 注册），`_fresh_session` 的 docstring 里
# 「进程退出时关闭会话」是句空话 → 一轮复盘泄漏 8~16 个连接池/套接字。
atexit.register(close_sessions)


class EmptyDataError(ValueError):
    """HTTP 成功但响应无 data 字段（上游无该标的数据，非瞬时网络故障）。

    ValueError 的子类：老调用方按 ValueError/Exception 捕获的行为不变；新调用方
    （分时采集）用它区分「这个代码没数据，跳过」与「网络抖动，重试/改日再采」。
    """


def _http_get_text(url: str, params: dict | None = None, timeout: int = 8,
                   headers: dict | None = None) -> str:
    """GET + 纯文本（新浪快照等非 JSON 端点用）。

    同样走统一出口的出站守卫（assert_public_url）。刻意用**模块级 requests.get**
    而非共享会话：新浪这一级是快照的降级源，一次要拉 60+ 页；保持与改动前
    完全一致的单请求连接行为（也便于测试打桩），守卫才是本次的重点。

    不做 raise_for_status：与改动前的新浪取数路径一致（该端点的错误页会以
    非 JSON 返回，由下层解析器判失败）。
    """
    assert_public_url(url)
    hdr = dict(EM_HEADERS)
    if headers:
        hdr.update(headers)
    return requests.get(url, params=params, headers=hdr, timeout=timeout).text


def _http_get_json(url: str, params: dict, referer: str, timeout: int = 6,
                   retries: int = None, fresh: bool = False) -> dict:
    """GET + JSON 解析，带重试（FETCH_RETRIES 次，间隔 FETCH_SLEEP 秒）。

    fresh=True 用一条**独立连接**发请求（不复用共享会话）：东财部分接口在不同
    连接上会返回不同版本的历史数据（见 pools.pool_raw），换连接才算一次独立
    观测。独立观测结束后丢弃该会话的池化连接（保证下次仍是新连接）。

    出站守卫（assert_public_url）在每次请求前执行——本函数是全项目 HTTP 的
    **统一出口**，守卫接在这里即覆盖所有取数路径。

    2026-12-02 复审 B-5：守卫此前在**重试循环之外**——`socket.getaddrinfo` 一次
    失败即抛 ValueError，DNS 抖动被挡在重试之外（实测：DNS 首失败 → 解析只调
    1 次、请求 0 次；对照组 DNS 正常但请求失败 → 请求 3 次）。而
    `_host_is_public` 的 docstring 自称「DNS 抖动是瞬时故障」——**意图与实现
    不符**。现在拆成两段：
      ① **策略**校验（协议 / 本机 / 内网字面量）——确定性，循环外做一次，
         失败即拒（重试无意义）；
      ② **DNS 解析**——瞬时故障，在**重试循环内**做，首失败可重试。
    """
    from config import FETCH_RETRIES, FETCH_SLEEP
    if retries is None:
        retries = FETCH_RETRIES
    _policy_check(url)              # 确定性策略：失败不重试
    headers = dict(EM_HEADERS, Referer=referer)
    session = _fresh_session() if fresh else _SESSION
    last_err = None
    # 清池必须在 try/finally（复审#4）：此前成功返回与 EmptyDataError 都在
    # _drop_pooled_connections 之前直接退出 → keep-alive 连接被下一次 fresh
    # 请求复用，「换连接才算独立观测」的保证失效（东财不同连接返回不同历史
    # 快照的场景下会反复拿到同一份不完整快照）。现在无论成功/无数据/重试
    # 耗尽，fresh 请求结束一律清池。
    try:
        for attempt in range(max(1, retries)):
            try:
                assert_public_url(url)  # 含 DNS 解析：瞬时失败可重试
                r = session.get(url, params=params, headers=headers, timeout=timeout)
                r.raise_for_status()
                j = r.json()
                data = j.get("data")
                if data is None:
                    raise EmptyDataError(f"响应无 data 字段: {str(j)[:120]}")
                return data
            except EmptyDataError:
                # 「无数据」是上游的确定答复，不是瞬时故障：重试只会每只白等
                # FETCH_RETRIES 次请求加 FETCH_SLEEP（此前落进下面的通配被重试）
                raise
            except Exception as e:
                last_err = e
                if attempt < retries - 1:
                    time.sleep(FETCH_SLEEP)
        raise last_err
    finally:
        if fresh:
            _drop_pooled_connections(session)
