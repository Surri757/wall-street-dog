# -*- coding: utf-8 -*-
"""本轮换手率取数（换手门槛用，2026-11-25）。

涨停日的换手率就在当日涨停池行里（东财 hs）；断板日该票不在涨停池，只能取日K。
用户要求「一天都不可以少」——断板日换手率直接决定一只票进不进名单，不能指望
哪个接口当天心情好。所以是「本地库优先 + 多源互备 + 取到即入库」：

    ① 本地换手库  out/research/vane/turnover/<日期>.csv（code, 换手率%）
       每次运行写入：当天全市场快照的换手率（主流程本来就会下载全部股票的换手）、
       涨停池各行换手率、以及下面各源取到的数。零网络，先查这里。
    ② 在线两源互备：东财日K → 新浪日K（data_source.fetch_turnover）
    ③ baostock（turn；盘后约 17:35 入库）
    ④ 紫阳日K缓存、主工程近几日全市场快照（只读）

全部取不到的日子返回里就没有——调用方按「缺数据」如实标注并报警，
不猜数、不当成 0。

熔断（2026-12-01）：在线源**连续失败 3 次**才在本进程内熔断，且只有**源故障**
（网络/依赖不可用）才计数；「源正常应答但该股无数据」（新股/停牌/无成交）不算
失败。此前一次空结果就把整源熔断（进程级全局的源集合），一只冷门票即可让后续
所有候选的断板日换手取不到 → turn_ok 门槛按残缺数据判定 → 候选被误挡。

来由（2026-11-25 实测）：东财各主机整晚主动断连、baostock 登录超时，全筑股份的
两个断板日被判「缺数据」而挡在门槛外，而它那两天实际换手 13.9% / 15.8%，按规则
本该过线；同一时刻新浪日K可用，且数值与东财、baostock 逐日一致。
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import os
import socket
from pathlib import Path

import fstore
import outdir

from . import config as C

STORE_KEEP_DAYS = 80      # 本地换手库保留的文件数（≈ 4 个月交易日）
DEAD_STREAK_MAX = 3       # 在线源连续失败多少次才熔断（本进程内不再逐只白等）

_MEMO: dict = {}          # (code, start, end, need) → {date: 换手率}，进程内有效
# 熔断状态：源名 → **连续失败次数**（≥ DEAD_STREAK_MAX 即视为该源本进程内不可用）。
# 只记**源故障**（网络/依赖不可用）；「源正常应答但该股无数据」（新股/停牌/无
# 成交）**不计失败**。此前一次空结果就把整源熔断（_DEAD 是进程级全局的源集合），
# 一只冷门票即可让后续所有候选的断板日换手取不到 → turn_ok 门槛按残缺数据
# 判定 → 候选被误挡（2026-12-01 修复）。
_DEAD: dict = {}
_ZIYANG_BARS = ...        # 紫阳日K缓存惰性加载一次：None=不可用；否则为 dict
_SPOT_MEMO: dict = {}     # 日期 → {code: 换手率%}（主工程快照，进程内有效）
_DAY_MEMO: dict = {}      # (TURNOVER_DIR, 日期) → {code: 换手率%}（本地换手库整表）
_PENDING: dict = {}       # 日期 → {code: 换手率%} 待批量落库（避免逐点整表重写）


# ---------------------------------------------------------------- 本地换手库
def _day_path(day: str) -> str:
    return os.path.join(C.TURNOVER_DIR, f"{day}.csv")


def _read_day(day: str) -> dict:
    """某日的本地换手库 {code: %}；文件不存在或读坏返回 {}。

    进程内 memo：同一日被读多次时不必重复解析整表 CSV（实测 20 次读 5000 行
    ≈117ms）。memo 与写入联动（_write_day 同时更新它），故不会读到旧值。
    **memo 键含换手库目录**——测试会临时改 TURNOVER_DIR，只按日期键会把上一
    个目录的数据带进下一个（曾因此读到别的用例写入的 500.0 假换手）。
    """
    key = (C.TURNOVER_DIR, day)
    hit = _DAY_MEMO.get(key)
    if hit is not None:
        return hit
    try:
        text = Path(_day_path(day)).read_text(encoding="utf-8-sig")
    except OSError:
        _DAY_MEMO[key] = {}
        return _DAY_MEMO[key]
    out: dict = {}
    for r in csv.DictReader(io.StringIO(text)):
        try:
            out[str(r["code"]).zfill(6)] = float(r["turnover"])
        except (KeyError, TypeError, ValueError):
            continue
    _DAY_MEMO[key] = out
    return out


def _write_day(day: str, merged: dict) -> None:
    """整表落盘（原子写）并同步进程内 memo。"""
    fstore.write_csv(_day_path(day), ["code", "turnover"],
                     [{"code": c, "turnover": v} for c, v in sorted(merged.items())])
    _DAY_MEMO[(C.TURNOVER_DIR, day)] = dict(merged)


def record_many(batches: dict[str, dict]) -> None:
    """批量写入：{日期: {code: 换手率%}}，**每个日期只重写一次整表**。

    此前逐点 record → 每个数据点都把当日整表（5000 行）重写一遍：8 只候选
    × 20 日 = 160 次整表重写 = 80 万行 I/O。批量接口把同一日的多点合并成
    一次写入（8× 降幅）。
    """
    by_day: dict[str, dict] = {}
    for day, mapping in (batches or {}).items():
        add = {}
        for code, v in (mapping or {}).items():
            x = _num(v)
            if x is not None:
                add[str(code).zfill(6)] = x
        if add:
            by_day.setdefault(day, {}).update(add)
    for day, add in by_day.items():
        merged = {**_read_day(day), **add}
        _write_day(day, merged)


def record(day: str, mapping: dict) -> None:
    """把一批 {code: 换手率%} 并入本地换手库的某一日（原子写、幂等）。空批不写。"""
    record_many({day: mapping})


def stage(day: str, code: str, value) -> None:
    """把单点换手率**记入待落库缓冲**（不立即写盘）。

    逐点写盘会把当日整表重写 N 次（见 record_many 注释）。取数阶段只 stage，
    全部候选处理完由 flush() 按日期一次性落库。
    """
    x = _num(value)
    if x is None:
        return
    _PENDING.setdefault(day, {})[str(code).zfill(6)] = x


def flush() -> None:
    """把缓冲里的换手率一次性落库（每个日期一次整表写）。"""
    if not _PENDING:
        return
    pending = dict(_PENDING)
    _PENDING.clear()
    record_many(pending)


def record_snapshot(day: str) -> None:
    """把主工程当日全市场快照里的换手率入库（主流程已下载，零额外网络）。"""
    got = _snapshot(day)
    if got:
        record(day, got)


def prune(keep: int = STORE_KEEP_DAYS) -> None:
    """本地换手库滚动清理：只留最近 keep 个交易日的文件。"""
    try:
        files = sorted(f for f in os.listdir(C.TURNOVER_DIR)
                       if f.endswith(".csv") and len(f) == 14)
    except OSError:
        return
    for f in files[:-keep] if len(files) > keep else []:
        try:
            os.remove(os.path.join(C.TURNOVER_DIR, f))
            _DAY_MEMO.pop((C.TURNOVER_DIR, f[:-4]), None)   # 被删文件的 memo 一并清掉
        except OSError:
            pass


# ---------------------------------------------------------------- 取数
def daily_turnover(code: str, start: dt.date, end: dt.date,
                   need: list | None = None, defer_write: bool = False) -> dict:
    """补齐个股在 need 这些交易日（ISO 日期列表；缺省=区间内取到的全部）的换手率（%）。

    依次过：本地换手库 → 在线两源 → baostock → 紫阳缓存/近几日快照；每过一层
    都把新取到的数写回本地库，need 全部补齐即停。返回 {date: %}（可能仍缺）。

    熔断（2026-12-01）：在线源连续失败 DEAD_STREAK_MAX 次才熔断，且**只有源
    故障才计数**——「源正常应答但该股无数据」（新股/停牌/无成交）不算失败。
    此前一次空结果即把整源熔断（进程级全局），一只冷门票就让后续所有候选的
    断板日换手取不到 → turn_ok 门槛按残缺数据判定 → 候选被误挡。

    落盘（2026-12-02）：默认**取到即入库**（写当日整表）。defer_write=True 时
    只入缓冲不写盘，由调用方在全部候选处理完后 flush() 一次性落库——逐点写盘
    会把当日整表（5000 行）重写一遍：8 只候选 × 20 日 = 160 次整表重写 =
    80 万行 I/O；批量落库后同一日只写一次（8× 降幅）。
    """
    key = (code, start, end, tuple(need or ()))
    if key in _MEMO:
        return _MEMO[key]
    got: dict = {}
    # 各源签名不同，这里统一成无参调用（need 只对本地库有意义：它按日存、查得快）
    chain = (("store", lambda: _from_store(code, need)),
             ("online", lambda: _online_turnover(code, start, end)),
             ("baostock", lambda: _baostock_turnover(code, start, end)),
             ("local", lambda: _local_turnover(code, start, end)))
    for name, src in chain:
        if _DEAD.get(name, 0) >= DEAD_STREAK_MAX:
            continue                           # 该源已连续失败到阈值：不再白等
        if name in ("online", "baostock"):
            # 在线源：异常 = 源故障（计入连续失败）；空结果 = 源正常但该股无数据
            try:
                part = src()
                broken = False
            except Exception as e:             # noqa: BLE001 源故障
                part, broken = {}, True
                _DEAD[name] = _DEAD.get(name, 0) + 1
                if _DEAD[name] >= DEAD_STREAK_MAX:
                    print(f"[风向标] 换手源 {name} 连续失败 {_DEAD[name]} 次"
                          f"（{type(e).__name__}），本进程内跳过该源")
        else:
            part = src()                      # 本地源：异常照旧上抛（不是源故障）
            broken = False
        if not part:
            if not broken and name in ("online", "baostock"):
                # 空结果但源正常应答（该股无数据）：不计失败、不熔断
                _DEAD.pop(name, None)
            continue
        if name in ("online", "baostock"):
            _DEAD.pop(name, None)              # 源恢复：连续失败计数清零
        new = {d: v for d, v in part.items() if d not in got}
        for d, v in new.items():
            stage(d, code, v)                 # 只入缓冲，落盘交给 flush()
        got.update(new)
        if need is not None and all(d in got for d in need):
            break
    if not defer_write:
        flush()                               # 默认：取到即入库（单只调用）
    _MEMO[key] = got
    return got


def _from_store(code: str, need) -> dict:
    out: dict = {}
    for d in need or ():
        v = _read_day(d).get(code)
        if v is not None:
            out[d] = v
    return out


def _online_turnover(code: str, start: dt.date, end: dt.date) -> dict:
    """在线两源（东财→新浪）取个股换手率。

    口径（2026-12-01）：**源故障向上抛**（让调用方计入熔断的连续失败计数）；
    源正常应答但该股无数据 → 返回 {}（不算失败、不熔断）。此前两者都吞成 {}，
    一只冷门票即可把整源熔断。
    """
    try:
        from data_source import fetch_turnover
    except Exception as e:                     # noqa: BLE001 依赖缺失 = 源故障
        raise RuntimeError(f"换手在线源不可用: {type(e).__name__}: {e}")
    return fetch_turnover(code, start, end)


def _baostock_turnover(code: str, start: dt.date, end: dt.date) -> dict:
    """baostock 日换手率。库自身请求不带超时：登录时临时设 socket 默认超时
    （连接继承之），登录后立即恢复默认值——不改宿主进程的全局设置。

    口径同 _online_turnover：源故障向上抛，源正常但该股无行返回 {}。
    """
    try:
        import baostock as bs
    except ImportError as e:
        raise RuntimeError(f"baostock 不可用: {e}")
    prev = socket.getdefaulttimeout()
    if prev is None:
        socket.setdefaulttimeout(20)
    try:
        if bs.login().error_code != "0":
            raise RuntimeError("baostock 登录失败")
    finally:
        socket.setdefaulttimeout(prev)
    sym = ("sh." if code.startswith("6") else "sz.") + code   # 本模块只看主板
    try:
        rs = bs.query_history_k_data_plus(
            sym, "date,turn", start_date=start.strftime("%Y-%m-%d"),
            end_date=end.strftime("%Y-%m-%d"), frequency="d", adjustflag="3")
        rows = []
        while (rs.error_code == "0") and rs.next():
            rows.append(rs.get_row_data())
    except Exception as e:                     # noqa: BLE001 读失败 = 源故障
        raise RuntimeError(f"baostock 查询失败: {type(e).__name__}: {e}")
    out: dict = {}
    for r in rows:
        if len(r) >= 2:
            try:
                out[r[0]] = float(r[1])
            except (TypeError, ValueError):
                continue
    return out


def _local_turnover(code: str, start: dt.date, end: dt.date) -> dict:
    """本地已有的换手率（零网络）。① 紫阳日K缓存——它的候选宇宙基本覆盖强势股、
    历史长（换手率为百分数）；② 主工程近几日全市场快照——滚动窗口只留最近 3 个
    交易日（换手率为小数）。只读，不触发任何拉取。"""
    global _ZIYANG_BARS
    out: dict = {}
    if _ZIYANG_BARS is ...:
        try:
            from ziyang.seatdata import load_bars_cache
            _ZIYANG_BARS = load_bars_cache() or {}
        except Exception:                      # noqa: BLE001 紫阳未装/缓存损坏
            _ZIYANG_BARS = None
    df = (_ZIYANG_BARS or {}).get(code)
    if df is not None and len(df) and "turnover" in df.columns:
        for d, v in zip(df["date"], df["turnover"]):
            x = _num(v)
            if x is not None:
                out[str(d)[:10]] = x
    d = start
    while d <= end:
        snap = _snapshot(d.isoformat())
        x = snap.get(code)
        if x is not None:
            out.setdefault(d.isoformat(), x)
        d += dt.timedelta(days=1)
    return {d: v for d, v in out.items()
            if start.isoformat() <= d <= end.isoformat()}


def _snapshot(day: str) -> dict:
    """主工程某日快照的全市场换手率 {code: %}（只有最近 3 个交易日留得住）。

    读的是**主流程的输出目录**（outdir.current()）——此前硬编码 "out"：用
    --out D:\\foo 运行时快照在别处，这里读不到 → 换手取不到 → 候选被
    「缺数据」误挡在门槛外。
    """
    if day not in _SPOT_MEMO:
        try:
            import cache_store
            spot = cache_store.load(outdir.current(),
                                    dt.date.fromisoformat(day)).get("spot")
            rows = (spot[["code", "turnover"]].to_dict("records")
                    if spot is not None and len(spot) and "turnover" in spot.columns
                    else [])
            _SPOT_MEMO[day] = {
                str(r["code"]).zfill(6): 100.0 * float(r["turnover"])
                for r in rows if _num(r.get("turnover")) is not None}
        except Exception:                      # noqa: BLE001 快照缺失/损坏 → 无
            _SPOT_MEMO[day] = {}
    return _SPOT_MEMO[day]


def _num(v) -> float | None:
    try:
        return float(v) if v is not None and v == v else None
    except (TypeError, ValueError):
        return None
