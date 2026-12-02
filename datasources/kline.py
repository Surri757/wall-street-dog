# -*- coding: utf-8 -*-
"""个股日K：东财直连 → 腾讯直连 → 新浪（节流）三源降级；含熔断与增量取数。"""
from __future__ import annotations

import contextlib
import datetime as dt
import math
import threading
import time
from typing import Optional

import pandas as pd

from config import HISTORY_DAYS
from .http import (EM_KLINE_URL, EmptyDataError, TX_KLINE_URL, _http_get_json)
from .util import to_secid, to_tx_symbol

try:
    import akshare as ak
except ImportError:
    ak = None


# ---------------------------------------------------------------- 日K

def _daily_em_direct(code: str, end_date: dt.date) -> pd.DataFrame:
    secid = to_secid(code)
    start = (end_date - dt.timedelta(days=HISTORY_DAYS)).strftime("%Y%m%d")
    params = {
        "secid": secid,
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": "101", "fqt": "1",  # 日线 + 前复权
        "beg": start, "end": end_date.strftime("%Y%m%d"),
    }
    data = _http_get_json(EM_KLINE_URL, params,
                          referer=f"https://quote.eastmoney.com/{code}.html")
    klines = data.get("klines") or []
    rows = []
    for line in klines:
        p = str(line).split(",")
        if len(p) >= 6:
            rows.append({"date": p[0], "open": p[1], "close": p[2],
                         "high": p[3], "low": p[4], "volume": p[5]})
    return _finalize_bars(pd.DataFrame(rows))


def _turnover_em(code: str, start: dt.date, end: dt.date) -> dict:
    """东财日K 的 f61 字段（与 _daily_em_direct 同一端点、同一套表头）。

    异常口径（2026-12-02 复审#4/#6/#9，与 fetch_daily 同款纪律）：
    - **源故障**（网络/主机不可达）→ 异常向上抛；
    - **该股在此源无数据**（klines 缺失/为空，或结构合法但 f61 全为 "-"
      停牌占位）→ 抛 EmptyDataError，换源即可，不计源故障；
    - **格式漂移/数值污染**（klines 非空但零行结构合法＝列数漂移；或结构
      合法、有可解析数值但零有限值＝全 nan/inf）→ 抛 RuntimeError 计入源
      故障。此前把整段停牌的 "-" 占位也误判为漂移 → 累积在线源熔断（复审#4）。
    """
    params = {
        "secid": to_secid(code),
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": "101", "fqt": "1",
        "beg": start.strftime("%Y%m%d"), "end": end.strftime("%Y%m%d"),
    }
    data = _http_get_json(EM_KLINE_URL, params,
                          referer=f"https://quote.eastmoney.com/{code}.html",
                          retries=1)
    klines = data.get("klines") or []
    out: dict = {}
    n_struct = 0      # 结构合法行（列数 >= 11，含 f61 位）
    n_numeric = 0     # f61 可解析为 float（含 nan/inf 等非有限值）
    for line in klines:
        p = str(line).split(",")
        if len(p) >= 11:
            n_struct += 1
            try:
                v = float(p[10])
            except ValueError:                 # 停牌日 "-" 占位：合法但无数据
                continue
            n_numeric += 1
            if math.isfinite(v):               # nan/inf 污染 → 丢弃（复审#6）
                out[p[0]] = v
    if not out:
        if not klines:
            raise EmptyDataError(f"东财日K无 {code} 的换手数据")
        if n_struct == 0:
            # 非空 klines 但零行结构合法（列数漂移）→ 源故障（复审#9）
            raise RuntimeError(f"东财日K格式漂移: {code} klines {len(klines)} 行"
                               "列数不足 11（f61 口径变化）")
        if n_numeric > 0:
            # 结构合法、有可解析数值但零有限值（全 nan/inf）→ 源故障（复审#6）
            raise RuntimeError(f"东财日K格式漂移: {code} klines {len(klines)} 行"
                               "换手全为非有限值（nan/inf）")
        # 结构合法、f61 全为 "-" 停牌占位 → 整段停牌，合法但无数据（复审#4）
        raise EmptyDataError(f"东财日K {code} 区间全停牌（f61 全占位），无换手数据")
    return out


def fetch_turnover(code: str, start: dt.date, end: dt.date) -> dict:
    """个股区间内每日换手率（百分数）→ {"YYYY-MM-DD": 换手率}。

    两源互备：东财日K → 新浪日K。东财会整晚主动断连（2026-11-25 实测，编号主机
    亦然），新浪是主流程日K降级链一直在用的源；两源数值逐日一致（同日实测全筑
    股份 11-20 / 11-23：13.9% / 15.8%）。只服务少数几只票的补充字段，不重试。

    返回值口径（2026-12-01 起与「源故障」可区分）：
    - {} = **所有源都正常应答、但该股无换手数据**（新股/停牌/无成交）；
    - 抛异常 = **至少一级源真故障**（网络/依赖不可用）。

    2026-12-02 复审 B-3 修正：此前用**一个 `answered` 布尔**混着表达两件事
    （源正常应答「无数据」 vs 源真故障），于是——东财抛 EmptyDataError（该股无
    数据，源正常）→ answered=True；随后新浪抛网络故障 → 因 `not answered` 不
    成立 → **返回 {} 而不抛**。上层收到 {} 当成「源正常但该股无数据」→ **不计入
    熔断计数** → 熔断永不触发。即「只有源故障才计数」这条口径此前只在「两级源
    都故障」时成立。

    现在的口径：EmptyDataError（源正常答复「该股无数据」）与真故障**分开记**，
    只要**任何一级源真故障**就上抛——否则一次新浪抖动会被东财的「无数据」掩盖，
    调用方看不到源已坏，熔断计数永远不涨。
    """
    last_err: Exception | None = None
    for fn in (_turnover_em, _turnover_sina):
        try:
            return fn(code, start, end)
        except EmptyDataError:
            continue           # 源正常应答，只是该股无数据 → 试下一级源
        except Exception as e:  # noqa: BLE001 源故障 → 换下一级源，但**记下**
            last_err = e
            continue
    if last_err is not None:
        raise last_err          # 有任何一级真故障 → 上抛（调用方计入熔断计数）
    return {}                   # 各级源都正常答复「该股无数据」


def _daily_tx_direct(code: str, end_date: dt.date) -> pd.DataFrame:
    """直连腾讯日K（前复权），列序: date, open, close, high, low, ..."""
    symbol = to_tx_symbol(code)
    start = (end_date - dt.timedelta(days=HISTORY_DAYS)).strftime("%Y-%m-%d")
    end = end_date.strftime("%Y-%m-%d")
    params = {"param": f"{symbol},day,{start},{end},{HISTORY_DAYS + 60},qfq"}
    # 走 _http_get_json：此前是单发 get 无重试，一次抖动就白掉一个源
    data = _http_get_json(TX_KLINE_URL, params, referer="https://gu.qq.com/",
                          retries=2)
    node = data.get(symbol) or {}
    klines = node.get("qfqday") or node.get("day") or []
    rows = []
    for p in klines:
        if len(p) >= 6:
            rows.append({"date": p[0], "open": p[1], "close": p[2],
                         "high": p[3], "low": p[4], "volume": p[5]})
    return _finalize_bars(pd.DataFrame(rows))


_SINA_LOCK = threading.Lock()  # 新浪日K大量抓取易封 IP：串行 + 节流
_SINA_CALL_TIMEOUT = 20.0      # 秒：akshare 内部请求不带超时，靠外层兜底挂死


@contextlib.contextmanager
def _sina_guard():
    """调 akshare 新浪接口时的锁与超时保护（日K、换手率共用）。

    锁与请求都限时：此前在持锁状态下调用无超时的 akshare，连接一悬挂，
    锁永不释放，8 个工作线程全部卡死在 acquire 上。
    """
    if not _SINA_LOCK.acquire(timeout=_SINA_CALL_TIMEOUT):
        raise TimeoutError("新浪日K源忙（上一请求未返回），跳过")
    try:
        import socket
        prev = socket.getdefaulttimeout()
        # requests 未显式设超时时沿用 socket 默认值——只在这一个调用的窗口内
        # 临时生效，finally 恢复，不改宿主进程的全局默认
        socket.setdefaulttimeout(_SINA_CALL_TIMEOUT)
        try:
            yield
        finally:
            socket.setdefaulttimeout(prev)
    finally:
        _SINA_LOCK.release()


def _daily_sina(code: str, end_date: dt.date) -> pd.DataFrame:
    if ak is None:
        raise ImportError("akshare 未安装")
    symbol = to_tx_symbol(code)
    start = end_date - dt.timedelta(days=HISTORY_DAYS)
    with _sina_guard():
        raw = ak.stock_zh_a_daily(symbol=symbol,
                                  start_date=start.strftime("%Y%m%d"),
                                  end_date=end_date.strftime("%Y%m%d"),
                                  adjust="qfq")
        time.sleep(0.2)  # 节流，避免触发新浪封 IP
    if isinstance(raw, pd.DataFrame) and "volume" in raw.columns:
        # 新浪日K成交量单位是股，东财/腾讯是手：统一为手（跨源拼接/比值才一致）
        raw["volume"] = pd.to_numeric(raw["volume"], errors="coerce") / 100.0
    return _finalize_bars(raw)


def _turnover_sina(code: str, start: dt.date, end: dt.date) -> dict:
    """新浪日K 的换手率列（=成交量/流通股本，小数口径）→ {date: %}。

    异常口径同 _turnover_em：源故障（节流/封锁/依赖缺失/非空缺列/全非有限值）
    向上抛 RuntimeError；空响应或该股无数据抛 EmptyDataError。
    """
    if ak is None:
        raise ImportError("akshare 不可用（新浪日K降级链断了）")
    try:
        with _sina_guard():
            raw = ak.stock_zh_a_daily(symbol=to_tx_symbol(code),
                                      start_date=start.strftime("%Y%m%d"),
                                      end_date=end.strftime("%Y%m%d"), adjust="")
            time.sleep(0.2)
    except Exception as e:                     # noqa: BLE001 节流/封锁/解析失败
        raise RuntimeError(f"新浪日K换手取数失败: {type(e).__name__}: {e}")
    if not isinstance(raw, pd.DataFrame):
        raise EmptyDataError("新浪日K换手响应非 DataFrame")
    if "turnover" not in raw.columns:
        # 非空响应缺必需列 = 格式漂移（源故障，复审#6）；空响应 = 该股无数据
        if len(raw):
            raise RuntimeError(f"新浪日K格式漂移: {code} 非空 {len(raw)} 行缺 turnover 列")
        raise EmptyDataError(f"新浪日K无 {code} 的换手数据")
    out: dict = {}
    for d, v in zip(raw["date"], raw["turnover"]):
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v):                   # inf 此前经 v==v 漏过（复审#6）
            out[str(d)[:10]] = 100.0 * v
    if not out:
        if len(raw):
            # 口径同 _turnover_em（复审#9/#6）：非空但零有限值 = 格式漂移，计源故障
            raise RuntimeError(f"新浪日K格式漂移: {code} {len(raw)} 行零行可解析换手")
        raise EmptyDataError(f"新浪日K无 {code} 的换手数据")
    return out


def _finalize_bars(raw: Optional[pd.DataFrame]) -> pd.DataFrame:
    need = ["date", "open", "close", "high", "low"]
    if raw is None or raw.empty or not all(c in raw.columns for c in need):
        # EmptyDataError：fetch_daily 据此区分「该股在此源无数据」与「源故障」
        raise EmptyDataError("日K数据为空或字段缺失")
    out = raw[need].copy()
    out["date"] = pd.to_datetime(out["date"]).dt.date
    for c in ("open", "close", "high", "low"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    if "volume" in raw.columns:
        out["volume"] = pd.to_numeric(raw["volume"], errors="coerce")
    else:
        out["volume"] = float("nan")  # 二波检测需要量能；缺失时按 NaN 处理
    out = out.dropna(subset=["close", "high", "low"])
    out = out.sort_values("date").reset_index(drop=True)
    if len(out) < 2:
        raise EmptyDataError("日K有效数据不足")
    return out


_DAILY_OK_FN = None          # 记住首个成功的日K源，后续优先使用
_DAILY_OK_SINCE = 0.0        # 记忆起点（秒）：备用源记忆带 TTL，到期重探首选源
_SOURCE_MEMORY_TTL = 120.0   # 秒：东财/腾讯各瞬时失败一次就永久锁死新浪（最慢、
                             # 最易封 IP）；到期把首选源放回队首重试一次
_EM_DAILY_FAILS = 0          # 东财日K连续失败计数，>=3 后本次运行不再尝试
_EM_DAILY_MAX_FAILS = 3
_TX_DAILY_FAILS = 0          # 腾讯日K连续失败计数（同东财，避免每只白等超时）
_TX_DAILY_MAX_FAILS = 3
_DAILY_LOCK = threading.Lock()  # 上面的状态被并发线程读写，必须持锁变更


def _pick_daily_sources() -> list:
    with _DAILY_LOCK:
        ordered = [_daily_em_direct, _daily_tx_direct, _daily_sina]
        fresh = (_DAILY_OK_FN is not None
                 and (_DAILY_OK_FN is _daily_em_direct
                      or time.time() - _DAILY_OK_SINCE < _SOURCE_MEMORY_TTL))
        if fresh:
            ordered = [_DAILY_OK_FN] + [f for f in ordered if f is not _DAILY_OK_FN]
        return [f for f in ordered
                if not (f is _daily_em_direct and _EM_DAILY_FAILS >= _EM_DAILY_MAX_FAILS)
                and not (f is _daily_tx_direct and _TX_DAILY_FAILS >= _TX_DAILY_MAX_FAILS)]


def _daily_report_failure(fn) -> None:
    global _EM_DAILY_FAILS, _TX_DAILY_FAILS
    with _DAILY_LOCK:
        if fn is _daily_em_direct:
            _EM_DAILY_FAILS += 1
        if fn is _daily_tx_direct:
            _TX_DAILY_FAILS += 1


_DAILY_FAIL_LOGGED: set = set()  # 已打印过失败讯息的源（每源只报首次，防刷屏）


def _daily_report_success(fn) -> None:
    global _DAILY_OK_FN, _DAILY_OK_SINCE, _EM_DAILY_FAILS, _TX_DAILY_FAILS
    with _DAILY_LOCK:
        if fn is _daily_em_direct:
            _EM_DAILY_FAILS = 0
        if fn is _daily_tx_direct:
            _TX_DAILY_FAILS = 0
        if fn is not _DAILY_OK_FN:
            label = {_daily_em_direct: "东财直连(带UA)",
                     _daily_tx_direct: "腾讯直连",
                     _daily_sina: "新浪akshare"}[fn]
            if fn is _daily_sina:
                print(f"  [数据源] 日K切换至: {label}"
                      f"（新浪串行节流防封IP，预计每只约1.5秒）")
            else:
                print(f"  [数据源] 日K切换至: {label}")
            _DAILY_OK_FN = fn
            _DAILY_OK_SINCE = time.time()


def fetch_daily(code: str, end_date: dt.date) -> Optional[pd.DataFrame]:
    """单只股票前复权日K，降级链：东财直连 → 腾讯直连 → 新浪。

    首个成功源被记住（备用源的记忆带 TTL，到期重探首选源）；东财/腾讯连续
    失败 3 次后本次运行直接跳过（避免每只白等超时）——**只计源故障**，
    「该股在此源无数据」（退市/未上市/代码不存在）不计熔断。
    失败返回 None（由上层跳过）。每源首次失败打一行日志（此前整条链零日志，
    三源全败无声——对照 spot.py 的 [尝试]/[错误] 输出）。
    """
    for fn in _pick_daily_sources():
        try:
            df = fn(code, end_date)
        except EmptyDataError:
            continue        # 该股在此源无数据：换源，不计源故障、不刷日志
        except Exception as e:
            _daily_report_failure(fn)
            with _DAILY_LOCK:
                first = fn not in _DAILY_FAIL_LOGGED
                _DAILY_FAIL_LOGGED.add(fn)
            if first:
                label = {_daily_em_direct: "东财直连(带UA)",
                         _daily_tx_direct: "腾讯直连",
                         _daily_sina: "新浪akshare"}.get(fn, str(fn))
                print(f"  [尝试] 日K源 {label} 失败（{type(e).__name__}），降级下一源")
            continue
        _daily_report_success(fn)
        return df
    return None

