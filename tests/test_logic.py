# -*- coding: utf-8 -*-
"""离线逻辑测试：不依赖网络，用合成数据验证筛选与二板定龙头口径。

运行: python tests/test_logic.py
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cache_store
import ledger
import data_source
import pipeline
import report as rpt
import screener as scr
import second_board

import shutil


def _network(fn):
    """标记「需要外网」的用例：WSD_OFFLINE=1 时由 tests/conftest.py 跳过。

    不直接写 @pytest.mark.network：本文件还要能当脚本直接跑
    （python tests/test_logic.py，README 记的自检命令），顶层 import pytest
    会让没装 pytest 的环境直接 ImportError。收集期 pytest 一定已在 sys.modules
    里（就是它自己在导入本模块），脚本模式则没有——按这个判，两种入口都不炸。
    """
    if "pytest" in sys.modules:
        import pytest
        return pytest.mark.network(fn)
    return fn


def _tmp_turnover_dir(fn):
    """把 vane.config.TURNOVER_DIR 重定向到临时目录（测试不得写真实运行目录）。

    2026-12-01：test_vane_scan_pipeline / test_vane_turn_gate 经
    _turn_stats → daily_turnover → record() 把**假换手率**（500.0 等）写进真实
    运行目录 out/research/vane/turnover/*.csv —— 真实复盘读到假换手（如
    600004 某日 500%）。out/ 是 gitignore 的运行时目录，但里面的 600001~600008 /
    300006 行可判定 100% 是测试产物。

    装饰器形态：finally 必还原（异常路径也还原），且不改动用例体。
    """
    def wrapper(*args, **kwargs):
        import shutil
        import tempfile

        import vane.config as VC
        tmp = tempfile.mkdtemp(prefix="zc_turnover_")
        keep = VC.TURNOVER_DIR
        VC.TURNOVER_DIR = tmp
        try:
            return fn(*args, **kwargs)
        finally:
            VC.TURNOVER_DIR = keep
            shutil.rmtree(tmp, ignore_errors=True)

    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


def test_main_board():
    for c in ["600000", "601398", "603288", "605117", "000001", "002594", "003816"]:
        assert scr.is_main_board(c), c
    for c in ["300750", "301236", "688981", "689009", "830799", "920002", "430047"]:
        assert not scr.is_main_board(c), c
    print("PASS is_main_board")


def test_limit_prices():
    assert scr.limit_prices(10.00, "浦发银行") == (11.00, 9.00)
    assert scr.limit_prices(10.00, "ST某某") == (10.50, 9.50)
    assert scr.limit_prices(10.03, "普通股") == (11.03, 9.03)
    assert scr.limit_prices(7.27, "*ST某某") == (7.63, 6.91)  # 7.27*1.05=7.6335 -> 7.63
    print("PASS limit_prices")


def test_build_candidates():
    spot = pd.DataFrame([
        # 主板普通，收盘封板：昨收10，涨停价11
        dict(code="600000", name="封板股", close=11.00, high=11.00, low=10.10, prev_close=10.0,
             pct=10.0, amount=1e8, turnover=5.0),
        # 主板普通，曾涨停炸板：最高触及11，收盘10.5
        dict(code="600001", name="炸板股", close=10.50, high=11.00, low=10.00, prev_close=10.0,
             pct=5.0, amount=1e8, turnover=5.0),
        # ST 5% 封板：10.5 即涨停
        dict(code="600002", name="ST测试", close=10.50, high=10.50, low=10.00, prev_close=10.0,
             pct=5.0, amount=1e8, turnover=5.0),
        # 曾跌停但收盘翘板
        dict(code="600003", name="翘板股", close=9.40, high=9.80, low=9.00, prev_close=10.0,
             pct=-6.0, amount=1e8, turnover=5.0),
        # 振幅 7% 未触涨跌停：(10.6-9.9)/10=7%
        dict(code="600004", name="振幅股", close=10.30, high=10.60, low=9.90, prev_close=10.0,
             pct=3.0, amount=1e8, turnover=5.0),
        # 振幅 6.9% 不入选
        dict(code="600005", name="平凡股", close=10.20, high=10.59, low=9.90, prev_close=10.0,
             pct=2.0, amount=1e8, turnover=5.0),
        # 创业板涨停，应被主板过滤
        dict(code="300001", name="创业板", close=11.00, high=11.00, low=10.10, prev_close=10.0,
             pct=10.0, amount=1e8, turnover=5.0),
    ])
    cands = scr.build_candidates(spot)
    codes = {c["code"]: c for c in cands}
    assert set(codes) == {"600000", "600001", "600003", "600004"}, set(codes)
    assert "600002" not in codes  # ST 股被剔除
    assert codes["600000"]["pools"] == ["涨停"] and codes["600000"]["zt_status"] == "封板"
    assert codes["600001"]["zt_status"] == "炸板"
    assert codes["600003"]["pools"] == ["跌停"] and codes["600003"]["dt_status"] == "翘板"
    assert codes["600004"]["pools"] == ["振幅"]
    print("PASS build_candidates")


def test_cache_is_valid():
    """缓存有效性：版本/日期/时间戳 + 「复盘日盘中写的一律作废」（过零点回归）。

    回归点：盘中作废判定此前包在 trade_date == today 里——前一天 14:xx 的
    盘中快照过了零点就被永久判成收盘数据。

    时间戳按**北京时间**构造：is_intraday_cache 用北京时间换算 epoch
    （此前按宿主机本地时区，非 CST 机器上判定整体平移 8 小时）。
    这里若用 dt.datetime.combine(...) 不带 tzinfo，转 epoch 时走的是**宿主机
    本地时区**——本机恰好是 UTC+8（等同北京）所以看不出，换一台 UTC 机器
    就会把「盘中 14:00」算成「北京 22:00」（已在收盘缓冲之后）而断言失败。
    """
    V = cache_store.CACHE_VERSION
    today = dt.date.today()
    yday = today - dt.timedelta(days=1)
    import clock as _clock
    _tz = _clock.cn_tz()
    assert _tz is not None, "缺 tzdata → 北京时间换算不可用"
    close_ts = dt.datetime.combine(today, dt.time(15, 30), _tz).timestamp()   # 收盘缓冲后
    noon_ts = dt.datetime.combine(today, dt.time(14, 0), _tz).timestamp()     # 盘中

    def mk(date, ts, version=V):
        return {"date": date, "ts": ts, "version": version}

    assert data_source.cache_is_valid(mk(today, close_ts), today)
    assert not data_source.cache_is_valid(mk(yday, close_ts), today)     # 日期不符
    assert not data_source.cache_is_valid({"date": today, "ts": close_ts}, today)  # 缺 version
    assert not data_source.cache_is_valid(mk(today, close_ts, V - 1), today)  # 旧版本
    assert not data_source.cache_is_valid(mk(today, 0), today)           # 无时间戳
    # 复盘日盘中写的缓存一律作废：与今天几号、现在几点都无关
    y_noon = dt.datetime.combine(yday, dt.time(14, 0), _tz).timestamp()
    assert not data_source.cache_is_valid(mk(today, noon_ts), today)
    assert not data_source.cache_is_valid(mk(yday, y_noon), yday)        # 过零点后仍作废
    assert cache_store.is_intraday_cache(mk(yday, y_noon), yday)
    assert not cache_store.is_intraday_cache(mk(yday, close_ts - 86400), yday)
    print("PASS cache_is_valid")


def test_window_dates():
    d = {x: dt.date(2026, 8, x) for x in (17, 18, 19, 20, 21, 24)}
    cal = [d[17], d[18], d[19], d[20], d[21], d[24]]  # 17周一 ... 21周五, 24下周一
    # 周一~周四：周内滚动，最多保留最近 3 个
    assert cache_store.window_dates(cal, d[17]) == [d[17]]
    assert cache_store.window_dates(cal, d[18]) == [d[17], d[18]]
    assert cache_store.window_dates(cal, d[19]) == [d[17], d[18], d[19]]
    assert cache_store.window_dates(cal, d[20]) == [d[18], d[19], d[20]]  # 周四，周一滚出
    # 周五：最近 3 个交易日（周三/四/五）；周末悬停等价
    assert cache_store.window_dates(cal, d[21]) == [d[19], d[20], d[21]]
    # 下周一：清空上一轮，窗口=[下周一]
    assert cache_store.window_dates(cal, d[24]) == [d[24]]
    print("PASS window_dates")


def test_cache_store():
    tmp = "out_cache_test"
    d = {x: dt.date(2026, 8, x) for x in (17, 18, 19, 20, 21, 24)}
    cal = [d[17], d[18], d[19], d[20], d[21], d[24]]

    for x in (17, 18, 19, 20):
        cache_store.save_spot(tmp, d[x], pd.DataFrame({"code": [f"60000{x}"]}))
    cache_store.save_result(tmp, d[20], [{"ok": True}], [], [{"ok": True}])

    got = cache_store.load(tmp, d[20])
    assert got["spot"] is not None and got["results"]

    # v28 起缓存按部件分文件（<date>.pkl 元数据+结果 / .spot.pkl 快照 /
    # .bars.pkl 日K）：prune 必须把同一交易日的三个文件一起清掉
    def _days(directory):
        return sorted({f.split(".")[0] for f in os.listdir(directory)})

    # 周四(20)：窗口=[二,三,四]，周一滑出清除
    cache_store.prune(tmp, cal, d[20], keep=3)
    files = sorted(os.listdir(os.path.join(tmp, "cache")))
    assert _days(os.path.join(tmp, "cache")) == ["20260818", "20260819",
                                                 "20260820"], files
    assert "20260817.spot.pkl" not in files and "20260817.pkl" not in files

    # 周五(21)收盘后：窗口=周三/四/五，周一周二滑出清除
    cache_store.prune(tmp, cal, d[21], keep=3)
    files = sorted(os.listdir(os.path.join(tmp, "cache")))
    assert _days(os.path.join(tmp, "cache")) == ["20260819", "20260820"], files

    # 下周一(24)：清空上一轮
    cache_store.prune(tmp, cal, d[24], keep=3)
    files = sorted(os.listdir(os.path.join(tmp, "cache")))
    assert files == [], files

    # 旧版单文件缓存清理
    open(os.path.join(tmp, "cache_spot.pkl"), "wb").close()
    cache_store.prune(tmp, cal, d[24], keep=3)
    assert not os.path.exists(os.path.join(tmp, "cache_spot.pkl"))
    shutil.rmtree(tmp)
    print("PASS cache_store")


def test_pool_candidates():
    zt = [["600000", 0, "测试甲", 11000, 10.0, 1e8, 0, 0, 5.0, 2,
           93000, 93000, 5e7, 0, "行业", {"days": 1, "ct": 1}],
          ["300001", 0, "创业板", 11000, 10.0, 1e8, 0, 0, 5.0, 1,
           93000, 93000, 5e7, 0, "行业", {"days": 1, "ct": 1}]]
    zb = [["600001", 0, "测试乙", 10500, 11000, 5.0, 1e8, 0, 0, 5.0,
           93000, 2, 9.5, 1.0, {"days": 1, "ct": 1}, "行业"]]
    cands, extras = data_source.build_candidates_from_pools(zt, zb)
    m = {c["code"]: c for c in cands}
    assert set(m) == {"600000", "600001"}
    assert m["600000"]["zt_status"] == "封板" and m["600000"]["pools"] == ["涨停"]
    assert abs(m["600000"]["close"] - 11.0) < 1e-9
    assert extras["600000"]["lianban"] == 2
    assert m["600001"]["zt_status"] == "炸板" and extras["600001"]["zhaban_times"] == 2
    assert abs(m["600001"]["amp"] - 9.5) < 1e-9
    assert all(c["fill"] for c in cands)
    assert data_source.build_candidates_from_pools([], []) == (None, None)
    print("PASS pool candidates")


def test_pool_candidates_dict():
    """东财池 2026-08 起返回字段名字典行，必须与旧位置数组同样可解析。"""
    zt = [{"c": "600000", "m": 1, "n": "测试甲", "p": 11000, "zdp": 10.0,
           "amount": 1e8, "hs": 5.0, "lbc": 2, "fbt": 92500, "zbc": 0,
           "fund": 8e7, "hybk": "化学制品", "ltsz": 4.3e9,
           "zttj": {"days": 2, "ct": 2}},
          {"c": "300001", "m": 0, "n": "创业板", "p": 11000, "zdp": 10.0,
           "amount": 1e8, "hs": 5.0, "lbc": 1, "fbt": 92500, "zbc": 0,
           "fund": 5e7, "hybk": "化学制品",
           "zttj": {"days": 14, "ct": 7}}]          # 14天7板，非连续
    zb = [{"c": "600001", "m": 1, "n": "测试乙", "p": 10500, "ztp": 11000,
           "zdp": 5.0, "amount": 1e8, "hs": 5.0, "fbt": 93000, "zbc": 2,
           "zf": 9.5, "zs": 1.0, "zttj": {"days": 8, "ct": 5},
           "hybk": "化学制品"}]                      # 8天5板（实测北纬科技）
    cands, extras = data_source.build_candidates_from_pools(zt, zb)
    m = {c["code"]: c for c in cands}
    assert set(m) == {"600000", "600001"}, set(m)
    assert m["600000"]["zt_status"] == "封板"
    assert abs(m["600000"]["close"] - 11.0) < 1e-9
    assert abs(m["600000"]["turnover"] - 0.05) < 1e-9   # hs 百分数 → 小数
    assert extras["600000"]["lianban"] == 2
    assert extras["600000"]["fund"] == 8e7                # 封单额透传
    assert extras["600000"]["ltsz"] == 4.3e9              # 流通市值透传
    assert extras["600000"]["fbt"] == "0925"             # 92500 → "0925"
    assert m["600001"]["zt_status"] == "炸板" and extras["600001"]["zhaban_times"] == 2
    assert abs(m["600001"]["amp"] - 9.5) < 1e-9
    # 连板数只认 lbc：zttj 的「天数」不是连板数（此前 14天7板 → 14、8天5板 → 8）
    assert "lianban" not in extras["600001"]             # 炸板池无 lbc，不产出
    row14 = data_source.norm_pool_row(zt[1], "zt")
    assert row14["lianban"] == 1 and row14["zttj_days"] == 14 and row14["zttj_ct"] == 7
    row8 = data_source.norm_pool_row(zb[0], "zb")
    assert row8["lianban"] == 0 and row8["zttj_days"] == 8 and row8["zttj_ct"] == 5
    # 池外显式标了封板的票不被炸板池改写状态
    both = data_source.build_candidates_from_pools(zt[:1], [dict(zb[0], c="600000")])
    assert both[0][0]["zt_status"] == "封板" and both[1]["600000"]["lianban"] == 2
    assert both[1]["600000"]["zhaban_times"] == 2
    # 单行解析：dict 行缺代码返回 None
    assert data_source.norm_pool_row({"n": "无代码"}, "zt") is None
    print("PASS pool candidates (dict format)")


def test_norm_pool_row_units():
    """池换手率统一换算小数、封板时间 HHMMSS→HHMM、无法识别行返回 None。"""
    row = data_source.norm_pool_row(
        {"c": "600519", "n": "X", "p": 15000, "hs": 1.69,
         "lbc": 3, "fbt": 92500, "hybk": "白酒"}, "zt")
    assert row["turnover"] == 0.0169 and row["fbt"] == "0925"
    assert row["lianban"] == 3 and row["close"] == 15.0
    assert data_source.norm_pool_row("garbage", "zt") is None
    # 0 行解析告警：_parse_pool 有数据但全不可解析时返回空列表
    assert data_source.parse_pool("zt", ["bad", 42]) == []
    print("PASS norm pool row units")


def test_incremental_bars():
    """增量拼接精度：昨日缓存 + 今日快照行 == 全量日K；除权被拦截。"""
    n = 60
    x = np.arange(n)
    close = 10 + 0.03 * x + np.sin(x / 3.0) * 0.8
    vol = 1000 + 300 * np.abs(np.sin(x / 2.0))
    dates = [dt.date(2026, 6, 1) + dt.timedelta(days=int(i)) for i in x]
    full = pd.DataFrame({"date": dates, "open": close - 0.05, "close": close,
                         "high": close + 0.12, "low": close - 0.12, "volume": vol})
    trade_date, seed = dates[-1], full.iloc[:-1].reset_index(drop=True)
    last = full.iloc[-1]
    cand = {"prev_close": float(full["close"].iloc[-2]),
            "open": float(last["open"]), "high": float(last["high"]),
            "low": float(last["low"]), "close": float(last["close"]),
            "volume": float(last["volume"])}

    merged = scr.incremental_bars(cand, seed, trade_date)
    assert merged is not None and len(merged) == n
    pd.testing.assert_frame_equal(
        merged[["date", "open", "close", "high", "low", "volume"]],
        full[["date", "open", "close", "high", "low", "volume"]])

    # 除权（昨收对不上）→ 拒绝拼接
    bad = dict(cand, prev_close=cand["prev_close"] * 0.95)
    assert scr.incremental_bars(bad, seed, trade_date) is None
    # 快照缺 open → 拒绝
    miss = {k: v for k, v in cand.items() if k != "open"}
    assert scr.incremental_bars(miss, seed, trade_date) is None
    # 缓存已含复盘日 → 拒绝（由调用方直接复用）
    assert scr.incremental_bars(cand, full, trade_date) is None
    print("PASS incremental bars")


def test_second_board():
    """五维评分 v2：题材30+首板25+二板25+情绪15+辨识10，缺失惩罚 -2/项。"""
    n = 10
    close = [10.0] * n
    close[-3], close[-2], close[-1] = 10.0, 11.0, 12.1   # 昨日+10%涨停，今日+10%涨停
    opn = [c - 0.1 for c in close]
    opn[-2], opn[-1] = 10.4, 11.55                       # 昨日实体开盘，今日高开5%
    bars = pd.DataFrame({
        "date": [dt.date(2025, 6, 1) + dt.timedelta(days=i) for i in range(n)],
        "open": opn, "close": close,
        "high": [c + 0.05 for c in close], "low": [c - 0.05 for c in close],
        "volume": 1000.0,
    })
    cand = {"code": "600001", "name": "测试龙头", "zt_status": "封板",
            "close": 12.1, "turnover": 0.10}
    extras = {"lianban": 2, "fbt": "0930", "industry": "PCB", "zhaban_times": 0,
              "ltsz": 2.5e9}
    ctx = {"industry_count": {"PCB": 3}, "industry_max_lianban": {"PCB": 2},
           "industry_yesterday_count": {"PCB": 1},
           "persistent_industries": {"PCB"},
           "break_rate": 0.20, "promotion_rate": 0.45, "yzt_ret": 2.5,
           "yesterday_fbt": {"600001": "0925"},
           "yesterday_turnover": {"600001": 0.12},
           "yesterday_seal": {"600001": 2.5},
           "cycle_stage": "发酵", "zb_pool_ok": True}
    r = second_board.detect_second_board(cand, bars, extras, ctx)
    assert r["board_pass"], r
    # A=10+8+7(发酵) B=8+3(实体)+5+6(昨封2.5) C=7(高开优)+6(换手10%)+7(无炸板)
    # D=4+4+4+3(周期发酵) E=6+2 = 90（B维已按 n=1414 翻转：一字6/实体3）
    assert r["board_score"] == 90, r
    assert "持续题材" in r["board_note"]            # 实证标签（不计分，分数仍93）
    for key in ("题材", "首板", "二板", "情绪", "辨识"):
        assert f"{key}:" in r["board_note"], key
    assert "发酵" in r["board_note"] and "昨封2.5" in r["board_note"]
    assert "昨涨停+2.5%" in r["board_note"]              # 赚钱效应入评分
    assert "发酵期" in r["board_note"]                    # 情绪周期入 D 维
    assert "流通25亿小盘" in r["board_note"]              # 2.5e9 → 小盘

    # 满分护栏：低价深盘 + 实体首板 + 全维度拉满 = 92；一字首板同配置 = 95
    r_max = second_board.detect_second_board(
        dict(cand, close=4.5), bars, extras, ctx)
    assert r_max["board_score"] == 92, r_max
    assert "深低价" in r_max["board_note"]
    bars_w = bars.copy()
    bars_w.loc[bars_w.index[-2], "open"] = float(bars["close"].iloc[-3]) * 1.095  # 首板一字
    r_w = second_board.detect_second_board(cand, bars_w, extras, ctx)
    assert r_w["board_score"] == 93 and "一字" in r_w["board_note"], r_w  # 90+6-3
    r_wmax = second_board.detect_second_board(dict(cand, close=4.5), bars_w, extras, ctx)
    assert r_wmax["board_score"] == 95, r_wmax  # B维翻转后的真满配

    # 数据驱动分档：准一字 + 缩量 = C维满分 25（强于高开优+充分换手的 20）
    bars2 = bars.copy()
    bars2.loc[bars2.index[-1], "open"] = float(bars["close"].iloc[-2]) * 1.095  # 高开9.5%≈准一字
    r_lock = second_board.detect_second_board(
        dict(cand, turnover=0.03), bars2, extras, ctx)
    assert "准一字" in r_lock["board_note"] and "缩量板" in r_lock["board_note"]
    assert r_lock["board_score"] == r["board_score"] + 5, r_lock

    # 昨日数据缺失：中性分 + 缺失惩罚，显著低于全数据票
    ctx2 = {k: v for k, v in ctx.items()
            if k not in ("yesterday_fbt", "yesterday_turnover", "yesterday_seal",
                         "yzt_ret")}
    r2 = second_board.detect_second_board(cand, bars, extras, ctx2)
    assert "封板时间未知" in r2["board_note"]
    assert "缺失" in r2["board_note"]
    assert r2["board_score"] < r["board_score"] - 10

    # 全维度数据缺失：中性分叠加 + 缺失惩罚后不得过 60 线
    empty = second_board.detect_second_board(
        cand, bars, {}, {"industry_count": {}, "industry_max_lianban": {}})
    assert empty["board_score"] < 60, empty
    assert "缺失" in empty["board_note"]

    # 概念口径 A 维：最热概念热度 + 领涨身位 + 板块加速
    ctx_c = dict(ctx)
    ctx_c["concept_boards"] = {
        "固态电池": {"pct": 4.2, "up": 70, "down": 10, "lead": "测试龙头", "bk": "BK0001"},
        "储能": {"pct": 0.8, "up": 40, "down": 30, "lead": "别的股", "bk": "BK0002"},
    }
    ctx_c["_board_kline"] = {"BK0001": [100.0, 101.0, 102.0, 103.0, 106.0]}
    ex_c = dict(extras, concepts=["固态电池", "储能"])
    rc = second_board.detect_second_board(cand, bars, ex_c, ctx_c)
    note = rc["board_note"]
    assert "固态电池" in note and "概念领涨" in note and "加速" in note
    # A=10(热)+8(领涨)+7(加速)=25，其余维度同 r（行业兜底被概念覆盖后不应更低）
    assert rc["board_score"] >= r["board_score"], (rc["board_score"], r["board_score"])

    # 概念领涨缺失时的身位分
    ctx_c2 = dict(ctx_c)
    ctx_c2["concept_boards"] = {
        "固态电池": {"pct": 4.2, "up": 70, "down": 10, "lead": "他人", "bk": "BK0001"}}
    rc2 = second_board.detect_second_board(cand, bars, ex_c, ctx_c2)
    assert "概念领涨" not in rc2["board_note"]
    assert rc2["board_score"] < rc["board_score"]

    # 非二连板（lianban=1 且昨日非涨停）→ 拒绝
    bad_cand = {"code": "600002", "name": "首板股", "zt_status": "封板",
                "close": 11.0, "turnover": 0.10}
    bad_extras = {"lianban": 1}
    assert not second_board.detect_second_board(
        bad_cand, bars, bad_extras, {})["board_pass"]
    print("PASS second board")


def test_gap_score_single_source():
    """C 维高开缺口打分必须是单一实现（board_rules.gap_score）。

    历史教训：second_board 曾与已移除的 N 字评分器各自解析同一个
    BOARD_GAP_BEST 却给出相反极性，用户同一晚会拿到两套矛盾的高开指令。
    """
    import io as _io
    import board_rules
    # 1) 档位与极性（准一字最优 = 2026-08-30 重校后的现行口径）
    assert board_rules.gap_score(0.10) == (10, "准一字")
    assert board_rules.gap_score(0.095) == (10, "准一字")
    assert board_rules.gap_score(0.05)[0] == 7      # 最优区 3~7%
    assert board_rules.gap_score(0.03)[0] == 7
    assert board_rules.gap_score(0.07)[0] == 7
    assert board_rules.gap_score(0.02)[0] == 6      # 其余高开
    assert board_rules.gap_score(0.08)[0] == 6
    assert board_rules.gap_score(0.005)[0] == 3     # <1% 视为弱
    assert board_rules.gap_score(-0.02) == (3, "低开-2.0%")
    # 2) 源码级守卫：评分器不得内联解析缺口档位
    for mod in ("second_board",):
        src = _io.open(mod + ".py", encoding="utf-8").read()
        assert "BOARD_GAP_BEST" not in src, \
            f"{mod} 又自己解析缺口档位了——必须走 board_rules.gap_score，否则两处会再次分叉"
        assert "gap_score(" in src, f"{mod} 未调用共用实现"
    print("PASS gap score single source")


def test_board_report():
    """报告只保留二板定龙头：评分≥70 才进信号清单；CSV 带日期与关键列。"""
    tmp = "out_board_test"
    d = dt.date(2025, 6, 10)
    cands = [{"code": "600001", "name": "二板龙头", "pools": ["涨停"],
              "zt_status": "封板", "dt_status": "", "close": 12.1, "amp": 10.0,
              "pct": 10.0, "amount": 2e8, "turnover": 0.1},
             {"code": "600002", "name": "未入选封板", "pools": ["涨停"],
              "zt_status": "封板", "dt_status": "", "close": 11.0, "amp": 10.0,
              "pct": 10.0, "amount": 1e8, "turnover": 0.05},
             {"code": "600003", "name": "翘板股", "pools": ["跌停"],
              "zt_status": "", "dt_status": "翘板", "close": 9.0, "amp": 8.0,
              "pct": -5.0, "amount": 1e8, "turnover": 5.0}]
    base = {"ok": True, "skip_reason": "", "lianban": 2, "zhaban_times": 0,
            "industry": "PCB", "fbt": "0931", "fund": 1e8, "seal_ratio": 0.5,
            "ltsz": 4e9, "board_pass": False, "board_score": 0, "board_note": ""}
    results = [
        {**cands[0], **base, "board_pass": True, "board_score": 82,
         "board_note": "热门题材(PCB,3家涨停) | 首板封板早(0925)"},
        {**cands[1], **base, "lianban": 1, "board_score": 45, "board_note": "题材独苗"},
        {**cands[2], **base},   # 翘板股：非封板，零日K路径，无评分
    ]
    ctx = {"lianban_ladder": {2: 3, 3: 1}, "market_max_lianban": 3,
           "yzt_today_pct": [1.0, -2.0, 3.0], "cycle_stage": "高潮",
           "cycle_note": "高度7创新高"}
    txt, csv, _ = rpt.write_report(results, [], cands, d, tmp,
                                signal_only=True, ctx=ctx)
    body = open(txt, encoding="utf-8").read()
    # 核心输出必须渲染：此前 board 列表算出来后唯一用途是 len(board) 计数，
    # _block 只在 --all 下调用，默认报告从不显示名单，而本测试只断言「未入选的
    # 不在 body」，于是缺陷长期全绿。
    assert "600001" in body, "过线候选未渲染——核心输出不可见"
    assert "二板龙头" in body
    assert "二板定龙头 · 信息口径" in body          # 双轨分离：明示非买入指令
    assert "82分" in body and "82%" not in body      # 序数加权和不得印成概率
    assert "明日可买" in body                        # 次日可成交性标记
    assert "600002" not in body and "600003" not in body       # 未入选不展示
    assert "今日买入候选" not in body and "KDJ" not in body     # 区块已按需求移除
    assert "连板高度: 3 板（3板×1 2板×3）" in body
    assert "红盘 2/3" in body and "常态约+2%~4%" in body
    assert "情绪周期: 高潮期（高度7创新高）" in body            # 周期行
    assert "总仓位 [██████░░░░] 60%" in body                      # 量化仓位条
    cdf = pd.read_csv(csv, dtype={"code": str})
    assert set(cdf["trade_date"]) == {"2025-06-10"}
    for col in ("board_score", "seal_ratio", "ltsz", "fbt", "zt_money_effect",
                "cycle_stage", "weekday"):
        assert col in cdf.columns, col
    assert set(cdf["cycle_stage"].dropna()) == {"高潮"}    # 周期列写入归档
    assert set(cdf["weekday"].dropna()) == {"周二"}        # 2025-06-10 是周二
    assert "kdj_cross" not in cdf.columns and "wave_pass" not in cdf.columns
    # 归档存在
    arch = os.path.join(tmp, "archive")
    assert os.path.exists(os.path.join(arch, "signals_20250610.csv"))
    shutil.rmtree(tmp, ignore_errors=True)
    print("PASS board report")


def test_calibrate_summarize():
    """校准器分桶汇总：可成交主口径 + 聚类推断 + 日簇不足降级。"""
    import calibrate

    def mk(score, date, ow, net, promo, open_pct, close_pct):
        return {"board_score": score, "date": date, "next_open_pct": open_pct,
                "next_close_pct": close_pct, "max3_pct": close_pct + 2.0,
                "promoted": promo, "one_word": int(ow), "fillable": int(not ow),
                "tradable_ret": net + 0.152, "net_ret": net}

    d1, d2, d3 = "2026-08-10", "2026-08-11", "2026-08-12"
    rows = [
        mk(85, d1, False, 2.0, 1, 4.0, 6.0),    # 80-100，可成交
        mk(82, d2, True, -1.0, 1, 9.8, 8.0),    # 80-100，**一字买不到** → 应被排除
        mk(75, d1, False, -0.5, 1, 3.0, 2.5),   # 70-79，可成交
        mk(72, d3, False, 0.3, 0, 2.0, 2.3),    # 70-79，可成交
        mk(65, d2, False, 0.8, 0, 1.0, 1.8),    # 60-69，可成交
        mk(62, d3, False, -0.2, 0, 0.5, 0.3),   # 60-69，可成交
    ]
    out = calibrate.summarize(rows)
    # 新表头：日簇 / 可成交 / 一字% / 净开→收% / 聚类t
    for col in ("日簇", "可成交", "一字%", "净开→收%", "聚类t", "[参考]次收%"):
        assert col in out, col
    assert "80-100" in out and "70-79" in out and "60-69" in out and "基线(全部)" in out
    # 一字样本必须被排除在可成交统计外：80-100 桶 2 条，可成交只剩 1 条、一字 50%
    line80 = [l for l in out.splitlines() if l.startswith("80-100")][0]
    assert "50%" in line80, line80
    # 外部锚点与口径说明保留
    assert "34.7%" in out
    assert "可成交净收益超额" in out and "晋级率超额(信息口径)" in out
    # 过线可成交组日期 {d1,d3}、未过线 {d2,d3} → 仅 1 个配对日 < MIN_INFER_DAYS
    assert "无法推断" in out, "日簇不足时必须明说无法推断，不能给看似有效的 t"
    assert "只是点估计" in out
    # 单调性判据已换轨到可成交口径
    assert "可成交净收益**单调性" in out or "可成交净收益单调性" in out.replace("**", "")
    print("PASS calibrate summarize")


def test_cluster_inference():
    """聚类推断纯函数：CR0 标准误、按日配对差值、单簇降级、BH-FDR。"""
    import calibrate as cal

    # 单簇 → t/ci 必须为 None（不能当 0，也不能当显著）
    one = [{"date": "2026-08-10", "v": 1.0}, {"date": "2026-08-10", "v": 3.0}]
    st = cal.cluster_mean(one, "v")
    assert st["n"] == 2 and st["clusters"] == 1
    assert st["mean"] == 2.0 and st["t"] is None and st["ci"] == (None, None)
    assert cal.fmt_t(st) == "单簇"

    # 缺簇键的行仍计入均值，只是算不出 SE（均值与聚类分开过滤）
    nodate = [{"v": 1.0}, {"v": 3.0}]
    st = cal.cluster_mean(nodate, "v")
    assert st["mean"] == 2.0 and st["clusters"] == 0 and st["t"] is None

    # 两簇手算核对：值 [0,0]（d1）与 [4,4]（d2），mean=2
    # u = [-2,-2,+2,+2]；A_d1=-4, A_d2=+4 → Σ A_g² = 32
    # CR0 小样本校正 G/(G-1)=2 → SE = sqrt(32*2)/4 = sqrt(64)/4 = 2.0；t = 2/2 = 1.0
    two = [{"date": "d1", "v": 0.0}, {"date": "d1", "v": 0.0},
           {"date": "d2", "v": 4.0}, {"date": "d2", "v": 4.0}]
    st = cal.cluster_mean(two, "v")
    assert abs(st["mean"] - 2.0) < 1e-9
    assert abs(st["se"] - 2.0) < 1e-9, st
    assert abs(st["t"] - 1.0) < 1e-9, st

    # 按日配对差值：d1 组内差 1-0=1，d2 差 3-2=1 → 差恒为 1、SE=0 → t 无定义
    a = [{"date": "d1", "v": 1.0}, {"date": "d2", "v": 3.0}]
    b = [{"date": "d1", "v": 0.0}, {"date": "d2", "v": 2.0}]
    d = cal.cluster_diff(a, b, "v")
    assert d["days"] == 2 and d["dropped"] == 0 and abs(d["diff"] - 1.0) < 1e-9
    assert d["se"] == 0.0 and d["t"] is None      # 零方差不得报成显著

    # 单边日丢弃计数
    d = cal.cluster_diff(a, [{"date": "d1", "v": 0.0}], "v")
    assert d["days"] == 1 and d["dropped"] == 1

    # 两组无共同日期 → diff 为 None（调用方须降级，不能崩）
    d = cal.cluster_diff([{"date": "d1", "v": 1.0}], [{"date": "d9", "v": 1.0}], "v")
    assert d["days"] == 0 and d["diff"] is None and d["t"] is None

    # BH-FDR：q 单调不减于排序后的 p，且 None 原样保留
    q = cal.bh_fdr([0.01, 0.04, None, 0.03])
    assert q[2] is None
    assert abs(q[0] - 0.01 * 3 / 1) < 1e-9, q     # m=3（有效 p 个数）
    assert q[1] == q[3] or q[1] >= q[3]           # 单调性
    # 显式传入更小的有效检验数（共线合并）→ q 变小
    assert cal.bh_fdr([0.01, 0.04, 0.03], m=2)[0] < q[0] + 1e-12

    # 双侧 p：t=1.96 → ≈0.05；t=None → None
    assert abs(cal._two_sided_p(1.959964) - 0.05) < 1e-4
    assert cal._two_sided_p(None) is None
    print("PASS cluster inference")


def test_calibrate_forward_states():
    """前向数据三态：ok（含缓存命中）/ nodata（信号日后暂无交易日）/ fail（行情不可达）。

    另覆盖复权口径：bars 是前复权序列（东财 fqt=1 / 腾讯 qfq），而调用方传入的
    base_close 是归档 CSV 里的**原始**收盘。两者不等时必须以 bars 内信号日自身
    收盘为基准，否则跨除权日的前向收益系统性偏负、promoted 误判。

    行情源 monkeypatch，不联网。"""
    import calibrate
    import pandas as pd

    d0 = dt.date(2026, 8, 28)
    ok_bars = pd.DataFrame({
        "date": [d0, dt.date(2026, 8, 31)],
        "open": [50.0, 55.0], "close": [53.31, 58.64],
        "high": [54.0, 58.64], "low": [49.9, 54.5]})
    nodata_bars = ok_bars.iloc[:1].copy()          # 只有信号日本身
    shifted_bars = ok_bars.iloc[1:].copy()         # 不含信号日（停牌/退市/源漂移）

    orig = calibrate.data_source.fetch_close_range
    calls = {"n": 0}

    def fake(code, start, end):
        calls["n"] += 1
        if code == "600001" or code == "600004":
            return ok_bars
        if code == "600002":
            return nodata_bars
        if code == "600005":
            return shifted_bars
        return None

    calibrate.data_source.fetch_close_range = fake
    try:
        cache = {}
        st, m = calibrate.fetch_forward("600001", d0, 53.31, cache)
        assert st == "ok" and m is not None
        assert abs(m["next_open_pct"] - (55.0 / 53.31 - 1) * 100) < 1e-6
        assert abs(m["next_close_pct"] - (58.64 / 53.31 - 1) * 100) < 1e-6
        assert m["promoted"] == 1                    # +10% 晋级
        n_after_first = calls["n"]
        st2, m2 = calibrate.fetch_forward("600001", d0, 53.31, cache)
        assert st2 == "ok" and m2 == m
        assert calls["n"] == n_after_first           # 缓存命中不再请求

        # 复权混用回归：传入的原始收盘 99.99 与前复权序列内收盘 53.31 不一致。
        # 旧实现直接拿 99.99 当基准，会算出 -45% 的假暴跌且 promoted=0。
        st, m = calibrate.fetch_forward("600004", d0, 99.99, cache)
        assert st == "ok"
        assert abs(m["next_open_pct"] - (55.0 / 53.31 - 1) * 100) < 1e-6, \
            "基准用了传入的原始收盘而非前复权序列内收盘——复权口径混用"
        assert abs(m["next_close_pct"] - (58.64 / 53.31 - 1) * 100) < 1e-6
        assert m["promoted"] == 1

        # 信号日不在返回区间内 → fail 且不缓存；绝不回退到混用口径
        st, m = calibrate.fetch_forward("600005", d0, 10.0, cache)
        assert st == "fail" and m is None
        assert ("600005", d0) not in cache

        st, m = calibrate.fetch_forward("600002", d0, 10.0, cache)
        assert st == "nodata" and m is None

        st, m = calibrate.fetch_forward("600003", d0, 10.0, cache)
        assert st == "fail" and m is None
        assert ("600003", d0) not in cache           # 失败不缓存，下次自动重试
    finally:
        calibrate.data_source.fetch_close_range = orig
    print("PASS calibrate forward states")


def test_forward_tradable_metrics():
    """fetch_forward 的可成交口径：tradable_ret / net_ret / one_word 边界。"""
    import calibrate
    import trade_rules as tr
    from config import COST_ROUND_TRIP

    d0 = dt.date(2026, 8, 28)
    d1 = dt.date(2026, 8, 31)

    def bars_of(open1, close1=58.64, base=53.31):
        return pd.DataFrame({
            "date": [d0, d1], "open": [50.0, open1],
            "close": [base, close1], "high": [54.0, max(open1, close1)],
            "low": [49.9, min(open1, close1)]})

    orig = calibrate.data_source.fetch_close_range
    cases = {"600001": bars_of(55.0), "600002": bars_of(58.65),
             "600003": bars_of(58.40)}
    calibrate.data_source.fetch_close_range = lambda c, s, e: cases.get(c)
    try:
        limit = tr.limit_price(53.31)          # 手算对照，不复制取整公式
        # 53.31×1.10=58.641，交易所四舍五入到分 → 58.64。旧公式（round(v*100+0.5)
        # 双重舍入）曾给 58.65，2026-09-15 修正为 floor(v*100+0.5) 与 candidates.round2 同语义
        assert abs(limit - 58.64) < 1e-9, limit

        # (1) 次日开盘 55.0 远低于涨停价 → 可成交
        st, m = calibrate.fetch_forward("600001", d0, 53.31, {})
        assert st == "ok"
        assert m["one_word"] == 0 and m["fillable"] == 1
        exp_tr = (58.64 / 55.0 - 1.0) * 100.0
        assert abs(m["tradable_ret"] - exp_tr) < 1e-9, m
        assert abs(m["net_ret"] - (exp_tr - COST_ROUND_TRIP * 100.0)) < 1e-9, m
        # tradable_ret 的基准是**次日开盘**，与传入的 base_close 无关 →
        # 这就是它天然免疫前复权/原始价混用的原因
        st2, m2 = calibrate.fetch_forward("600001", d0, 99.99, {})
        assert abs(m2["tradable_ret"] - exp_tr) < 1e-9, m2
        # 信息口径的基准同样取 bars 内信号日自身收盘（上一轮修的复权混用），
        # 因此也不随传入的 base_close 变化——base_close 只是有效性哨兵
        assert abs(m2["next_close_pct"] - (58.64 / 53.31 - 1) * 100) < 1e-6

        # (2) 次日开盘恰等于涨停价 → 一字，排队买不到
        st, m = calibrate.fetch_forward("600002", d0, 53.31, {})
        assert m["one_word"] == 1 and m["fillable"] == 0, m

        # (3) 开盘略低于涨停价但在 LIMIT_EPS 容差内 → 仍判一字
        st, m = calibrate.fetch_forward("600003", d0, 53.31, {})
        assert 58.40 < limit and m["one_word"] == 1 and m["fillable"] == 0, m
        # net_ret 对一字样本仍然计算（语义＝「若成交则如何」），不置 0
        assert m["net_ret"] != 0.0
    finally:
        calibrate.data_source.fetch_close_range = orig
    print("PASS forward tradable metrics")


def test_forward_cache_schema():
    """load_forward_cache：缺新口径列的旧行必须判 stale 并重拉，不得静默丢弃。

    这是本轮最高风险的数据丢失路径——旧行被丢 + main() 尾部 to_csv **全量覆写**
    = 历史样本永久消失（_forward.csv 只有 199 行 / 23 个交易日，丢不起）。
    """
    import calibrate

    full = {"code": "600001", "date": "2026-08-28",
            "next_open_pct": 3.0, "next_close_pct": 5.0, "max3_pct": 8.0,
            "promoted": 1, "one_word": 0, "fillable": 1,
            "tradable_ret": 1.94, "net_ret": 1.79}
    old = {"code": "600002", "date": "2026-08-28",          # --refresh 之前的旧 schema
           "next_open_pct": 3.0, "next_close_pct": 5.0, "max3_pct": 8.0,
           "promoted": 1}
    nan_row = dict(full, code="600003", net_ret=float("nan"))

    cache, stale = calibrate.load_forward_cache(pd.DataFrame([full, old, nan_row]))
    key1 = ("600001", dt.date(2026, 8, 28))
    key2 = ("600002", dt.date(2026, 8, 28))
    key3 = ("600003", dt.date(2026, 8, 28))
    assert key1 in cache and cache[key1]["net_ret"] == 1.79
    assert cache[key1]["promoted"] == 1 and isinstance(cache[key1]["promoted"], int)
    assert key2 not in cache, "旧 schema 行必须判缓存未命中以触发重拉"
    assert key3 not in cache, "NaN 同样必须判未命中，不能当成 0"
    assert stale == 2, stale

    # 空表不崩
    cache, stale = calibrate.load_forward_cache(pd.DataFrame())
    assert cache == {} and stale == 0
    cache, stale = calibrate.load_forward_cache(None)
    assert cache == {} and stale == 0
    print("PASS forward cache schema")


def test_source_stratification():
    """来源分层：_source_of 归一化 + source_section 分层表与门槛敏感性。"""
    import calibrate

    # _source_of：pandas 缺列给的是 NaN，而 NaN 是**真值**，必须显式判
    assert calibrate._source_of({"source": "backfill"}) == "backfill"
    assert calibrate._source_of({"source": "live"}) == "live"
    assert calibrate._source_of({"source": None}) == "live*"
    assert calibrate._source_of({}) == "live*"
    assert calibrate._source_of({"source": float("nan")}) == "live*"
    assert calibrate._source_of({"source": "BACKFILL"}) == "backfill"

    def mk(score, date, src, net, ow=False):
        return {"board_score": score, "date": date, "source": src,
                "next_open_pct": 1.0, "next_close_pct": 2.0, "max3_pct": 4.0,
                "promoted": 1, "one_word": int(ow), "fillable": int(not ow),
                "tradable_ret": net + 0.152, "net_ret": net,
                "board_note": "题材:独苗" + ("·缺失1项" if src == "backfill" else "")}

    days = [f"2026-09-{i:02d}" for i in range(1, 10)]
    rows = []
    for i, d in enumerate(days):
        rows.append(mk(75, d, "live", 1.0 + (i % 3) * 0.3))
        rows.append(mk(65, d, "backfill", -0.5 + (i % 2) * 0.2))
    out = calibrate.source_section(rows)
    assert "backfill" in out and "live" in out
    assert "缺失罚" in out and "不可直接比较" in out
    # 门槛敏感性：覆盖 66~74，现行门槛 70 必须标出
    for th in ("66", "68", "70", "72", "74"):
        assert th in out, th
    assert "←现行" in out
    # 旧 schema（无 fillable/net_ret）→ 降级为破折号，不崩、不当成 0
    legacy = [{"board_score": s, "date": d, "next_open_pct": 1.0,
               "next_close_pct": 2.0, "max3_pct": 4.0, "promoted": 1}
              for s, d in ((75, "2026-09-01"), (65, "2026-09-02"))]
    out2 = calibrate.source_section(legacy)
    assert "—" in out2 and "live*" in out2, out2
    print("PASS source stratification")


def test_calibrate_features():
    """维度特征提取：数值列 + board_note 正则（离线）。"""
    import calibrate
    r = {"ltsz": 2.7e9, "close": 3.63, "turnover": 0.08, "zhaban_times": 0,
         "board_note": "题材:软件开发5家·最高板·发酵 | 首板:0938封板·实体·昨换4%·昨封0.2 | "
                       "二板:准一字·无炸板 | 情绪:炸板19%·晋级25%·赚钱效应未知 | 辨识:流通27亿小盘·3.63元深低价"}
    f = calibrate.build_features(r)
    assert f["小盘<30亿"] and f["低价<10元"] and f["换手5-20%"] and f["无炸板"]
    assert f["首板早封≤1000"] and not f["首板晚封>1130"]
    assert f["准一字开盘"] and f["题材发酵"] and not f["题材退潮"]
    assert f["昨封弱<0.5"] and not f["昨封强≥2"]
    # note 变体：高开优 / 退潮 / 缺失
    r2 = {"ltsz": "", "close": 12.0, "turnover": 0.03, "zhaban_times": 2,
          "board_note": "题材:种植业3家·跟风板·退潮 | 首板:1436晚封 | 二板:高开+4.7%优·炸2次 | 数据:缺失5项(-10)"}
    f2 = calibrate.build_features(r2)
    assert f2["题材退潮"] and not f2["题材发酵"]
    assert f2["高开3-7%优"] and f2["换手<5%"] and f2["有炸板"]
    assert f2["首板晚封>1130"] and f2["数据缺失≥3"]
    # 情绪周期特征：优先取列，列缺时回退 note；六阶段互斥（对照组非空）
    f3 = calibrate.build_features(dict(r2, cycle_stage="高潮"))
    assert f3["周期·高潮"] and not f3["周期·分歧"] and "周期·冰点" in f3
    f4 = calibrate.build_features(dict(r2, board_note="情绪:炸板19%·高潮期"))
    assert f4["周期·高潮"]
    # 二板日封成比分档（CSV 列直取；0/缺失不出特征）
    assert calibrate.build_features(dict(r2, seal_ratio=2.4))["今封≥0.5"]
    assert not calibrate.build_features(dict(r2, seal_ratio=0.2))["今封≥0.5"]
    assert "今封≥0.5" not in calibrate.build_features(dict(r2))
    # 星期特征：列直取 / 按日期推导，五日互斥
    f5 = calibrate.build_features(dict(r2, weekday="周四"))
    assert f5["周四"] and not f5["周一"]
    f6 = calibrate.build_features(dict(r2, date="2026-08-28"))   # 周五推导
    assert f6["周五"] and not f6["周四"]

    # pool_raw 进程内记忆化：同 (kind,date) 二次调用不再发请求
    # （某日首次落存档时会用新连接多取一次做独立观测，所以每个新日期是 2 次请求）
    import tempfile

    import datasources.pools as pools_mod
    calls = {"n": 0}
    orig_http = pools_mod._http_get_json
    # 存档目录重定向到临时目录：本用例的假池不能落进真实的 out/archive/pools。
    # 一旦落进去，「首次落存档要多取一次做独立观测」的前提就不成立（存档里已有
    # 该日 → 只发 1 次请求），用例第二次跑必红，还顺手污染了本机真实存档。
    orig_archive = pools_mod.POOL_ARCHIVE
    tmp_archive = tempfile.mkdtemp(prefix="pool_archive_")
    pools_mod.POOL_ARCHIVE = tmp_archive

    def fake_http(url, params, referer, timeout=6, retries=None, fresh=False):
        calls["n"] += 1
        return {"pool": [{"c": "600000", "n": "x", "p": 10000, "hs": 1, "lbc": 2,
                          "fbt": 93000, "hybk": "T", "zdp": 10, "amount": 1}],
                "tc": 1}

    pools_mod._http_get_json = fake_http
    pools_mod._POOL_MEMO.clear()
    try:
        a1 = pools_mod._pool_raw("zt", "20260901")
        a2 = pools_mod._pool_raw("zt", "20260901")
        assert a1 is a2 and calls["n"] == 2          # 命中记忆，未重复请求
        pools_mod._pool_raw("zt", "20260902")
        assert calls["n"] == 4
    finally:
        pools_mod._http_get_json = orig_http
        pools_mod._POOL_MEMO.clear()
        pools_mod.POOL_ARCHIVE = orig_archive
        shutil.rmtree(tmp_archive, ignore_errors=True)
    print("PASS calibrate features")


def test_calibrate_oos():
    """样本外检验：四态判读（✔保持 / ✘消失 / ◐正但不显著 / ⚠簇数不足）+ 等待。

    旧判据是 `keep = pool > base` 两个点估计比大小，OOS 只有 8 个独立交易日时
    把「不显著」硬判成保持或消失都是错的。新判据主口径＝可成交净收益，且必须
    过 MIN_INFER_DAYS 个**配对交易日**才给结论。
    """
    import calibrate

    def row(d, s, p, net, ow=False):
        return {"date": d, "board_score": s, "promoted": p,
                "next_open_pct": 1.0, "next_close_pct": 2.0, "max3_pct": 4.0,
                "one_word": int(ow), "fillable": int(not ow),
                "tradable_ret": net + 0.152, "net_ret": net}

    days = [f"2026-09-{i:02d}" for i in range(1, 11)]      # 10 个 OOS 交易日 > 8 门槛
    # ⚠ 陷阱：日度差值若恒定则方差 0 → se=0 → t=None，会掉进「簇数不足」而不是
    # 预期的 ✔/✘。每组净收益必须带日间波动。
    keep_rows = [row("2026-08-20", 75, 1, 1.0)]            # 拟合窗口内，应被排除
    for i, d in enumerate(days):
        keep_rows.append(row(d, 75, 1, 2.0 + (i % 3) * 0.2))
        keep_rows.append(row(d, 65, 0, 0.0 + (i % 2) * 0.1))
    out = calibrate.oos_section(keep_rows)
    assert "样本外检验" in out and "2026-08-27" in out      # 拟合窗口标注
    assert "10 个独立交易日" in out, out
    assert "✔ 保持" in out, out

    # ✘ 消失：过线组可成交净收益低于未过线组 → 差 ≤ 0，按预注册应回退
    gone = []
    for i, d in enumerate(days):
        gone.append(row(d, 75, 0, -1.0 + (i % 3) * 0.2))
        gone.append(row(d, 65, 1, 0.5 + (i % 2) * 0.1))
    out2 = calibrate.oos_section(gone)
    assert "✘ 消失" in out2 and "回退" in out2, out2

    # ◐ 方向为正但不显著。构造可手算：过线组净收益在 0/1 间交替（均值 0.5），
    # 未过线组恒定 0.45 → 日度差 −0.45/+0.55 交替，均值 +0.05、sd≈0.527、
    # se≈0.167、t≈0.30，方向为正但远不显著。
    weak = []
    for i, d in enumerate(days):
        weak.append(row(d, 75, 1, 0.0 if i % 2 else 1.0))
        weak.append(row(d, 65, 0, 0.45))
    out3 = calibrate.oos_section(weak)
    assert "◐" in out3 and "不显著" in out3, out3

    # ⚠ 簇数不足：只有 2 个 OOS 交易日 → 不得给 ✔/✘/◐ 任何结论
    thin = [row("2026-09-01", 75, 1, 2.0), row("2026-09-02", 65, 0, 0.0)]
    out4 = calibrate.oos_section(thin)
    assert "簇数不足" in out4, out4
    for bad in ("✔ 保持", "✘ 消失", "◐"):
        assert bad not in out4, f"簇数不足时不该出现 {bad}"

    # 无样本外数据 → 等待提示，不崩溃
    out5 = calibrate.oos_section([row("2026-08-20", 75, 1, 1.0)])
    assert "尚无样本外" in out5
    print("PASS calibrate oos")


def test_mood_stages():
    """情绪周期判定：六阶段 + 序列不足/未知路径（离线纯函数）。"""
    import mood

    def d(h, promo=None, brk=None, money=None):
        return {"height": h, "promo": promo, "break_rate": brk, "money": money}

    # 退潮：高度 7→4 断板
    s, w = mood.classify_stage([d(7), d(6), d(4)])
    assert s == "退潮" and "断板" in w
    # 冰点：高度2 且晋级率 10%
    s, _ = mood.classify_stage([d(3, 0.3), d(2, 0.10)])
    assert s == "冰点"
    # 高潮：高度 8 创新高、炸板 25%
    s, w = mood.classify_stage([d(6, 0.3, 0.3), d(8, 0.4, 0.25)])
    assert s == "高潮" and "创新高" in w
    # 发酵：高度自低位抬升（5 > 前4.5均）但未创序列新高（前高6）
    s, w = mood.classify_stage([d(6, 0.2, 0.3), d(3, 0.2, 0.3),
                                d(5, 0.30, 0.3, 1.0)])
    assert s == "发酵" and "抬升" in w
    # 回暖：赚钱转正但高度未抬升
    s, _ = mood.classify_stage([d(4, 0.2, 0.4), d(4, 0.2, 0.4, 1.5)])
    assert s == "回暖"
    # 分歧：其余（高度滞涨、无赚钱数据）
    s, _ = mood.classify_stage([d(4, 0.2, 0.4), d(4, 0.2, 0.4)])
    assert s == "分歧"
    # 退潮（亏钱效应路径）：高度稳但 -3%
    s, _ = mood.classify_stage([d(5, 0.2, 0.3), d(5, 0.2, 0.3, -3.0)])
    assert s == "退潮"
    # 序列不足 → 未知
    s, w = mood.classify_stage([d(5)])
    assert s == "未知" and "序列不足" in w
    # 阶段→D槽分/仓位建议映射完整
    for st in ("发酵", "高潮", "回暖", "分歧", "冰点", "退潮", "未知"):
        assert st in mood.STAGE_D_SCORE and st in mood.STAGE_ADVICE

    # build_series 首日「昨日池」锚点：须取窗口前一交易日（cal[-lookback-1]），
    # 此前误取 cal[-1]（未来日）→ 序列首日 promo 分母错位污染 cycle_series.csv
    dates = [dt.date(2026, 9, d) for d in (7, 8, 9, 10, 11, 14, 15, 16, 17, 18)]
    asked: list[str] = []

    def fake_pool_raw(kind, ymd):
        asked.append((kind, ymd))
        return []                       # 全空池 → day_metrics 走默认，只验日期

    orig = (mood.data_source.pool_raw, mood.data_source.parse_pool)
    mood.data_source.pool_raw = fake_pool_raw
    mood.data_source.parse_pool = lambda kind, raw: raw or []
    try:
        mood.build_series(dt.date(2026, 9, 18), dates, lookback=3)
        zt_days = [ymd for k, ymd in asked if k == "zt"]
        # 首个回看日 09-15 的「昨日」必须是 09-14（窗口前一交易日），而非 09-17
        assert "20260914" in zt_days, zt_days
    finally:
        mood.data_source.pool_raw, mood.data_source.parse_pool = orig
    print("PASS mood stages")


def test_concept_boards_parse():
    """概念板块快照解析（mock 行情源）：拆包曾漏 _num/_to_int 导入致解析必崩。"""
    import datasources.concepts as con

    def fake_http(url, params, referer, timeout=8, retries=None):
        # 首页返回2个板块 + total=2（不分页）；第二次调用（slist 等）不会发生
        return {"total": 2, "diff": [
            {"f12": "BK0001", "f14": "固态电池", "f3": 4.21, "f104": 70,
             "f105": 10, "f128": "测试龙头"},
            {"f12": "BK0002", "f14": "储能", "f3": 0.8, "f104": 40,
             "f105": 30, "f128": "别的股"},
        ]}

    orig = con._http_get_json
    con._http_get_json = fake_http
    try:
        boards = con.fetch_concept_boards()
    finally:
        con._http_get_json = orig
    assert boards and len(boards) == 2
    b = boards["固态电池"]
    assert b["pct"] == 4.21 and b["up"] == 70 and b["down"] == 10
    assert b["lead"] == "测试龙头" and b["bk"] == "BK0001"
    print("PASS concept boards parse")


def test_ledger_health():
    """信号健康度判读：✓正常 / ⚠偏离预警 / ⚠簇数不足 / 空台账 + pnl_net 优先。"""
    import calibrate as cal
    tmp = "out_health_test"
    os.makedirs(os.path.join(tmp, "archive"), exist_ok=True)
    cols = ["signal_date", "code", "name", "tier", "buy_date", "buy_open",
            "status", "sell_date", "sell_open", "pnl"]

    def write(rows, columns=None):
        with open(os.path.join(tmp, "archive", "open_pool_ledger.csv"),
                  "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=columns or cols)
            w.writeheader()
            w.writerows(rows)

    def mk(n, pnl, same_day=False, extra=None):
        """n 笔已平仓；same_day=True 时全部挤在同一个 signal_date。"""
        out = []
        for i in range(n):
            r = {"signal_date": "2025-06-01" if same_day else f"2025-06-{i + 1:02d}",
                 "code": f"6000{i:02d}", "name": "A", "tier": "0",
                 "buy_date": "2025-06-02", "buy_open": "10", "status": "bought",
                 "sell_date": "2025-06-03", "sell_open": "10.3", "pnl": pnl}
            r.update(extra or {})
            out.append(r)
        return out

    # ✓ 正常：8 个**不同** signal_date，均值 +2.9% 高于史测 0.31%
    write(mk(8, 0.029))
    body = cal.ledger_section(tmp)
    assert "✓" in body and "正常" in body, body
    assert "8笔/8个交易日" in body, body

    # ⚠ 偏离预警：同样 8 个日期，均值 -3% → dev=-3.31pp ≤ -2pp 阈值
    write(mk(8, -0.03))
    body = cal.ledger_section(tmp)
    assert "⚠" in body and "降仓/停用" in body, body

    # ⚠ 簇数不足：8 笔但全在同一天。旧实现数够 8 笔就判 ✓/⚠——
    # 实测台账 59 笔只跨 4 个 signal_date、其中 30 笔挤在同一天，笔数不是样本量。
    write(mk(8, -0.03, same_day=True))
    body = cal.ledger_section(tmp)
    assert "无法推断" in body and "8笔/1个交易日" in body, body
    assert "不是独立样本" in body, body
    assert "降仓/停用" not in body, "簇数不足时不得下达降仓指令"

    # pnl_net 优先：同时有两列时必须用扣成本的那个（0.029 → 净 -0.03 应触发预警）
    write(mk(8, 0.029, extra={"pnl_net": -0.03}), cols + ["pnl_net"])
    body = cal.ledger_section(tmp)
    assert "均值-3.00%" in body, body
    assert "降仓/停用" in body, "未优先使用 pnl_net（扣成本口径）"

    # 仅 2 笔 → 仍是簇数不足，且不得出现已废弃的「还需N笔」文案
    write(mk(2, -0.03))
    body = cal.ledger_section(tmp)
    assert "无法推断" in body and "还需" not in body, body
    # 空目录
    shutil.rmtree(tmp, ignore_errors=True)
    tmp2 = "out_health_empty"
    os.makedirs(tmp2, exist_ok=True)
    assert "台账尚未建立" in cal.ledger_section(tmp2)
    shutil.rmtree(tmp2, ignore_errors=True)
    print("PASS ledger health")


def test_report_plain_file():
    """落盘纯文本 / 返回值彩色：同一份报告两种形态，ANSI 码不得写进文件。

    必须强制开启颜色才测得到——测试环境下 stdout 不是 tty，termstyle 默认关闭着色，
    不 monkeypatch 就永远测不出「ANSI 被写进文件」这个回归（实测 143 行里 94 行带 ESC）。
    """
    import termstyle

    def mk(code, name, score, note=""):
        return {"code": code, "name": name, "pools": ["涨停"], "zt_status": "封板",
                "dt_status": "", "open": 10.1, "prev_close": 10.0, "close": 11.0,
                "pct": 10.0, "amp": 8.0, "amount": 1e8, "turnover": 0.08,
                "ok": True, "skip_reason": "", "lianban": 2, "zhaban_times": 0,
                "industry": "PCB", "fbt": "0931", "fund": 1e8, "seal_ratio": 0.5,
                "ltsz": 4e9, "board_pass": score >= 70, "board_score": score,
                "board_note": note, "vol_ratio": 1.0}

    results = [mk("600001", "二板龙头", 82, "题材:独苗 | 首板:0931封板 | 二板:高开+5.0%优")]
    tmp = "out_plain_test"
    orig = termstyle._ENABLED
    termstyle._ENABLED = True
    try:
        txt_path, _, colored = rpt.write_report(
            results, [], results, dt.date(2025, 6, 10), tmp,
            signal_only=True, ctx={"cycle_stage": "发酵"})
        body = open(txt_path, encoding="utf-8").read()
        assert "\x1b" not in body, "报告文件不得含 ANSI 转义码（编辑器/grep 不可读）"
        assert "\x1b" in colored, "返回值应保留彩色供终端打印"
        assert termstyle.strip_ansi(colored) == body, "剥码后必须与落盘内容逐字符相等"
        arch = open(os.path.join(tmp, "archive", "report_20250610.txt"),
                    encoding="utf-8").read()
        assert "\x1b" not in arch, "归档报告同样不得含 ANSI 码"
        # 表头框线四边等显示宽度：中文按 2 列显示、按 1 字符计数，
        # 旧版手工数空格导致「生成 22:19    ║」突出框外
        # 注意用元组精确匹配：`l[:1] in "╔║╠╚"` 对空行也成立（空串是任意串的子串）
        box = [l for l in body.splitlines() if l[:1] in ("╔", "║", "╠", "╚")]
        assert len(box) == 5, box
        widths = {termstyle.disp_width(l) for l in box}
        assert len(widths) == 1, f"框线不等宽: {[(l, termstyle.disp_width(l)) for l in box]}"
    finally:
        termstyle._ENABLED = orig
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS report plain file")


def test_name_normalization():
    """股票名内部空格归一：东财把 3 字名存成「南 京 港」。

    内部空格会被算进显示宽度，破坏所有按 pad 对齐的名称列，还会写进归档 CSV
    长期污染数据。两条路径都要覆盖：新数据在 candidates 入口归一
    （strip() 去不掉内部空格），历史脏数据在 ledger._load 读取入口归一
    （一处修好即覆盖全部 8 个渲染点）。
    """
    import candidates

    spot = pd.DataFrame([
        dict(code="600000", name="南 京 港", close=11.00, high=11.00, low=10.10,
             prev_close=10.0, pct=10.0, amount=1e8, turnover=5.0),
        dict(code="600001", name="  远 望 谷 ", close=11.00, high=11.00, low=10.10,
             prev_close=10.0, pct=10.0, amount=1e8, turnover=5.0),
        dict(code="600002", name="浦发银行", close=11.00, high=11.00, low=10.10,
             prev_close=10.0, pct=10.0, amount=1e8, turnover=5.0),
    ])
    got = {c["code"]: c["name"] for c in candidates.build_candidates(spot)}
    assert got.get("600000") == "南京港", got
    assert got.get("600001") == "远望谷", got        # 首尾与内部空格一并去掉
    assert got.get("600002") == "浦发银行", got      # 正常名称不受影响

    tmp = "out_name_test"
    os.makedirs(os.path.join(tmp, "archive"), exist_ok=True)
    cols = ["signal_date", "code", "name", "tier", "buy_date", "buy_open",
            "status", "sell_date", "sell_open", "pnl"]
    p = os.path.join(tmp, "archive", "open_pool_ledger.csv")
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerow({"signal_date": "2026-09-01", "code": "002040",
                    "name": "南 京 港", "tier": "0", "buy_date": "2026-09-02",
                    "buy_open": "10", "status": "bought", "sell_date": "",
                    "sell_open": "", "pnl": ""})
    rows = ledger._load(p, cols)
    assert rows and rows[0]["name"] == "南京港", rows
    shutil.rmtree(tmp, ignore_errors=True)
    print("PASS name normalization")


def test_wrap_helpers():
    """折行工具回归守卫：不得丢字、不得重复、不得劈开词组、不得超宽。"""
    import termstyle as ts

    assert ts.wrap("短文本", 96) == ["短文本"]          # 不超宽原样返回

    txt = ("旧规则期 35笔/3日 均值-1.11% 中位-5.14% 胜26% 净值-5.91% 回撤-7.4% "
           "另附一段很长的说明文字用来触发折行，确认不会丢字也不会重复。")
    out = ts.wrap(txt, 60, "  ")
    assert len(out) > 1, out
    for ln in out:
        assert ts.disp_width(ln) <= 60, (ts.disp_width(ln), ln)
    # 去掉缩进与空格后必须还原原文的非空白字符序列——既查丢失也查**重复**。
    # 曾经的 bug：空格断行分支 append 了整个 cur（已含尾巴），尾巴又被带到下一行，
    # 于是「按日等权净值」印了两遍。财务报告里重复数字是严重错误。
    joined = "".join(out).replace(" ", "")
    assert joined == txt.replace(" ", ""), (joined, txt)
    assert joined.count("旧规则期") == 1, "折行不得重复文字"

    # wrap_segs：尽量不在段中间断开
    segs = ["题材:持续题材·电力5家·最高板·发酵", "首板:1054封板·实体·昨封0.1",
            "二板:高开+2.6%·无炸板", "辨识:流通58亿"]
    out2 = ts.wrap_segs(segs, 60, "└ ", "     ")
    assert all(ts.disp_width(l) <= 60 for l in out2), out2
    flat = "".join(out2)
    for sg in segs:
        assert sg in flat, f"段被劈开: {sg}"
    # 首行前缀必须保留，且第一个段前面**不能**多出分隔符
    # （曾用 cur.strip() 判断是否已装段，传了 first_prefix 就两个 bug 一起犯：
    #   先是首段前多一个「│」，改成 added 标志后又把前缀整个丢了）
    assert out2[0].startswith("└ " + segs[0]), out2[0]
    assert "└  │" not in flat and "└ │" not in flat, flat

    # dim_wrap：着色不得改变文本内容，且同样不超宽
    long_note = "数学终审（五R）：12 个月 t=-0.19 对称硬币，130 个条件格无一通过多重比较"
    out3 = ts.dim_wrap(long_note, "  ", 60)
    assert all(ts.disp_width(ts.strip_ansi(l)) <= 60 for l in out3), out3
    assert "".join(ts.strip_ansi(l) for l in out3).replace(" ", "") \
        == long_note.replace(" ", "")
    print("PASS wrap helpers")


def test_stats_line_daily_equal_weight():
    """_stats_line 按日等权，不得把同日并发仓当串行全仓复利。"""
    import termstyle

    # 同日 2 只 +5%/−5% → 当日组合 0%，净值 0%。
    # 旧版逐笔连乘会得 1.05×0.95−1 = −0.25%（103 笔时输出过「复合−80.21%」）
    same_day = [{"pnl": 0.05, "sell_date": "2026-09-01"},
                {"pnl": -0.05, "sell_date": "2026-09-01"}]
    # 长标签 + 多日：用来验证折行后仍不超宽（单行实测可达 126 列）
    cross_day_wide = [{"pnl": 0.05 + i * 0.001, "sell_date": f"2026-09-{i+1:02d}"}
                      for i in range(9)]
    out = "\n".join(ledger._stats_line(same_day, "测试"))
    assert "2笔/1日" in out, out
    assert "均值+0.00%" in out and "中位+0.00%" in out, out
    assert "净值+0.00%" in out, out
    assert "回撤0.0%" in out, out
    assert "复合" not in out, "不得再出现把并发仓当串行复利的「复合」"
    # 返回值必须是**已折行**的列表：单行实测 106~126 列，会撑破 78 列版面
    assert isinstance(ledger._stats_line(same_day, "测试"), list)
    for ln in ledger._stats_line(cross_day_wide, "旧规则期累计（tier0-only 之前）"):
        assert termstyle.disp_width(ln) <= 100, (termstyle.disp_width(ln), ln)

    # 跨日才应复利：D1 +5%、D2 −5% → 1.05×0.95−1 = −0.25%，峰值 1.05 → 回撤 −5.0%
    cross_day = [{"pnl": 0.05, "sell_date": "2026-09-01"},
                 {"pnl": -0.05, "sell_date": "2026-09-02"}]
    out2 = "\n".join(ledger._stats_line(cross_day, "测试"))
    assert "2笔/2日" in out2, out2
    assert "净值-0.25%" in out2, out2
    assert "回撤-5.0%" in out2, out2
    # 右偏分布必须同时给中位数：均值被少数大赚拉高（fills.csv 均值+0.39%/中位−1.27%）
    skewed = [{"pnl": 0.10, "sell_date": "2026-09-01"},
              {"pnl": -0.02, "sell_date": "2026-09-02"},
              {"pnl": -0.02, "sell_date": "2026-09-03"}]
    out3 = "\n".join(ledger._stats_line(skewed, "测试"))
    assert "均值+2.00%" in out3 and "中位-2.00%" in out3, out3
    # 缩进统一：三组统计不得一组有缩进、另两组顶格（旧版 .strip() 造成的层级错觉）
    for ln in ledger._stats_line(cross_day, "观察档累计", style=termstyle.dim):
        assert termstyle.strip_ansi(ln).startswith("  "), ln
    print("PASS stats line daily equal weight")


def test_report_summary():
    """报告头部决策摘要：三行速读与区块数据一致。"""
    def mk(code, name, open_, prev, close, vr, lb=1):
        return {"code": code, "name": name, "pools": ["涨停"], "zt_status": "封板",
                "dt_status": "", "open": open_, "prev_close": prev, "close": close,
                "pct": 10.0, "amp": 8.0, "amount": 1e8, "turnover": 0.08,
                "ok": True, "skip_reason": "", "lianban": lb, "zhaban_times": 0,
                "industry": "", "fbt": "", "fund": float("nan"),
                "seal_ratio": float("nan"), "ltsz": float("nan"),
                "board_pass": False, "board_score": 0, "board_note": "",
                "vol_ratio": vr}
    results = [mk("600001", "池票A", 10.1, 10.0, 11.0, 1.0, lb=2)]
    tmp = "out_summary_test"
    txt, _, _ = rpt.write_report(results, [], results, dt.date(2025, 6, 10), tmp,
                              signal_only=True, ctx={"cycle_stage": "发酵"})
    body = open(txt, encoding="utf-8").read()
    i_sum = body.index("明日决策摘要")
    i_speed = body.index("市场情绪速览")
    assert i_sum < i_speed                          # 摘要在速览之前
    seg = body[i_sum:i_speed]
    # 双轨分离：信息轨（评分识别龙头）与行动轨（可执行清单）必须分开出现
    assert "信息轨：二板定龙头" in seg
    assert "行动轨：打板画像" in seg
    assert "非建仓指令" in seg
    assert "五R 判死" in seg                       # 开盘池已降级，摘要须如实标注
    assert "发酵期·建议仓位 50%" in seg
    # 版面守卫：报告分隔线 78 列，任何行都不该严重溢出。
    # 用 disp_width 而非 len——中文占 2 列。瘦身前实测最宽 220 列（五维明细行）。
    import termstyle as _ts
    wide = [(n, _ts.disp_width(l), l[:40]) for n, l in enumerate(body.splitlines(), 1)
            if _ts.disp_width(l) > 100]
    assert not wide, f"有 {len(wide)} 行超过 100 显示列: {wide[:3]}"
    # 回归守卫：旧摘要把打板画像写成「槽位①(主)…+4.2%/84%」，该数字与 config 的
    # +4.69%、board_rules 的 +4.43%/+4.7% 互相矛盾。期望值一律走 config.EXPECT，
    # 渲染层不得再写字面量。
    assert "+4.2%/84%" not in seg
    assert "槽位①" not in seg
    shutil.rmtree(tmp, ignore_errors=True)
    print("PASS report summary")


def test_no_lookahead_fields():
    """无未来函数守卫：决策规则函数只准访问收盘可知字段（白名单）。

    白名单 = 信号日收盘时点已确定的数据。任何新字段加入规则前必须先确认
    其在当日 15:00 收盘时可知，否则属于未来函数（回测虚高、实盘亏损）。
    """
    import ast as _ast
    import io as _io
    ALLOWED = {
        # 当日收盘可知：行情/池/评分/环境
        "zt_status", "vol_ratio", "open", "prev_close", "close", "pct", "amp",
        "turnover", "amount", "lianban", "zhaban_times", "fbt", "fbt_y",
        "fund", "seal_ratio", "seal_ratio_y", "ltsz", "industry", "name",
        "code", "board_pass", "board_score", "board_note", "concepts", "skip_reason", "pools",
        # 台账内部字段（登记/结算时写入，非行情；结算用的 T+1/T+2 行情
        # 在对应交易日运行时才读——与 sell_date/sell_open 同类）
        "signal_date", "buy_date", "buy_open", "buy_price", "status",
        "sell_date", "sell_open", "pnl", "tier", "vr",
        "fill", "fill_date", "pnl_net",
        # 市场环境键（今日收盘可算：池统计/昨池对照/周期判定）
        "break_rate", "promotion_rate", "yzt_ret", "cycle_stage",
        "industry_count", "industry_max_lianban", "industry_yesterday_count",
        "persistent_industries", "concept_boards", "yesterday_fbt",
        "yesterday_turnover", "yesterday_seal", "zb_pool_ok", "zt_pool_ok",
        "_board_kline", "_stock_concepts",
        # 概念板块快照内部键（今日盘后）
        "up", "down", "lead", "pct", "bk",
        "yzt_today_pct", "cycle_note", "market_max_lianban",
        "lianban_ladder", "today_2plus_count", "yesterday_zt_count",
        "height", "zt_count", "promo", "money", "date",
        "fill",   # 历史补录标记（build_candidates_from_pools 写入，非行情）
        "source",  # 归档行血缘标记（live 实跑 / backfill 回灌），供 calibrate 分层，
                   # 由写入方生成该行时确定，非行情、不参与选股判定
        "trade_date", "weekday",  # 归档行标识列（记录性，非行情）
        "high", "low", "volume",   # 今日 spot 的 OHLCV（收盘可知）
        "results", "spot", "bars", # 滚动缓存结构键（数据装配，非决策字段）
        "_slam_boost", "_otier", "_wtier",  # 运行时标注键（由收盘可知字段派生）
        "best_concept",  # analyzer 富集时算好的最热概念名（概念板块当日涨幅派生，
                         # 收盘可知；second_board 消费以免对同一股重复求 max）
        # 紫阳甄选台账键（ziyang 模块，2026-09-17 接入关注清单）：甄选行由
        # 信号日**收盘数据 + 当晚龙虎榜**生成（全部在 T+1 开盘前可知），
        # 只参与次日关注排序，不含任何 T+1 信息——非未来函数
        "zy_rank", "zy_tags", "zy_score",
        "rank", "score", "eve_tags",   # ziyang 台账原始列（同上，盘后生成）
        # 静态统计表 config.EXPECT 与 out/archive/bucket_stats.json 的**模式键**：
        # 它们是表结构，不是行情字段也不是决策输入。EXPECT 在 config.py 里硬编码、
        # 收盘前后完全一样；bucket_stats 由 calibrate 基于**历史已实现样本**算出，
        # report._detail 只拿它做「同档实测」标注，不参与任何当日选股判定，
        # 因此与本守卫要防的「用当日收盘不可知的数据做决策」无关。
        # 显式归类而非改用下标语法绕过守卫——绕过会让下次新增读取时重复误报。
        # config.EXPECT
        "prereg", "current", "verdict", "fill_rate", "median", "t", "rule_split",
        "days", "net", "fillable_rate",                    # bucket_stats.json
        # 旁路模块同步状态（out/sync_status.json，本轮运行状态、非行情）：
        # modules=模块名→{ok,msg,error}；不参与任何选股判定
        "modules", "ok", "msg", "error",
    }
    TARGETS = {"board_rules.py": None, "second_board.py": None,
               "report.py": None, "ledger.py": None}
    for fname in TARGETS:
        tree = _ast.parse(_io.open(fname, encoding="utf-8").read())
        for node in _ast.walk(tree):
            if not isinstance(node, _ast.FunctionDef):
                continue
            for n in _ast.walk(node):
                if (isinstance(n, _ast.Call) and isinstance(n.func, _ast.Attribute)
                        and n.func.attr == "get" and n.args
                        and isinstance(n.args[0], _ast.Constant)
                        and isinstance(n.args[0].value, str)
                        and n.args[0].value not in ALLOWED):
                    raise AssertionError(
                        f"{fname}:{node.name} 访问了未知字段 "
                        f"'{n.args[0].value}'——若为收盘可知请加入白名单并注明来源，"
                        f"否则即未来函数")


def test_module_contracts():
    """模块连接契约：门面导出完整性 + ctx 键生产/消费匹配 + 子包无横向私有依赖。

    这是「数据源管道与模块连接是否流畅」的常驻自动化验证：
    - 任何业务模块经 data_source 用到的名字必须由门面导出；
    - second_board 消费的每一个 ctx 键必须有生产者（防键名漂移导致静默中性分）；
    - datasources 子包内部禁止横向私有导入（concepts→pools._x 类耦合禁止复发）；
    - 业务层禁止绕过门面直接 import datasources 子模块。
    """
    import ast
    import io
    import os
    import re

    import data_source

    # 1) 门面导出完整性
    used = set()
    for f in ("main.py", "work.py", "screener.py", "mood.py", "backfill.py",
              "calibrate.py", "report.py", "second_board.py",
              "board_rules.py", "ledger.py",
              "pipeline.py", "candidates.py", "bars.py", "analyzer.py"):
        src = io.open(f, encoding="utf-8").read()
        used |= set(re.findall(r"data_source\.([A-Za-z_][A-Za-z0-9_]*)", src))
    missing = [n for n in sorted(used) if not hasattr(data_source, n)]
    assert not missing, f"门面缺失导出: {missing}"

    # 2) ctx 契约：second_board 消费的键 ⊆ 生产者产出的键
    producers = set()
    for f in ("datasources/pools.py", "mood.py", "main.py", "screener.py",
              "pipeline.py", "analyzer.py"):
        src = io.open(f, encoding="utf-8").read()
        producers |= set(re.findall(r'ctx\["([A-Za-z_][A-Za-z0-9_]*)"\]\s*=\s', src))
        producers |= set(re.findall(r'"([A-Za-z_][A-Za-z0-9_]*)":', src))
    for mod in ("second_board",):
        m_src = io.open(mod + ".py", encoding="utf-8").read()
        consumers = set(re.findall(r'ctx\.get\("([A-Za-z_][A-Za-z0-9_]*)"\)', m_src))
        consumers |= set(re.findall(r'ctx\["([A-Za-z_][A-Za-z0-9_]*)"\]', m_src))
        leaked = consumers - producers - {"_stock_concepts", "_board_kline"}  # 运行时缓存键由 screener 注入
        assert not leaked, f"{mod} 消费了无人生产的 ctx 键: {leaked}"

    # 3) datasources 子包禁止横向私有导入（http/util 是允许的底层）
    for mod in os.listdir("datasources"):
        if not mod.endswith(".py") or mod == "__init__.py":
            continue
        tree = ast.parse(io.open(os.path.join("datasources", mod), encoding="utf-8").read())
        for node in ast.walk(tree):
            if (isinstance(node, ast.ImportFrom) and node.module
                    and node.module not in ("http", "util", "config", "cache_store")):
                for a in node.names:
                    assert not a.name.startswith("_"),                         f"datasources/{mod} 横向私有导入 {node.module}.{a.name}"

    # 4) 业务层禁止绕过门面
    for f in ("main.py", "work.py", "screener.py", "mood.py", "backfill.py",
              "calibrate.py", "report.py", "second_board.py",
              "pipeline.py", "candidates.py", "bars.py", "analyzer.py"):
        src = io.open(f, encoding="utf-8").read()
        assert "from datasources" not in src and "import datasources." not in src,             f"{f} 绕过 data_source 门面直接依赖子包"

    # 5) 分层方向：只允许向低层导入（域内白名单除外）
    LAYER = {"candidates": 1, "bars": 1,                 # 纯数据层
             "mood": 2, "second_board": 2,             # 领域层
             "board_rules": 2,                           # 选股规则层
             "analyzer": 3, "report": 3, "ledger": 3,    # 编排/展示/台账层
             "pipeline": 4, "main": 5, "work": 5}        # 流水线/入口层
    SAME_LAYER_OK = {("second_board", "mood"),           # 评分读取周期分值表
                     # C 维高开缺口打分的单一实现归 board_rules（历史教训：
                     # 两处各自实现同一常量曾给出相反极性）
                     ("second_board", "board_rules")}
    for mod, layer in LAYER.items():
        if mod == "screener":
            continue
        src = io.open(mod + ".py", encoding="utf-8").read()
        for dep in re.findall(r"from (pipeline|analyzer|candidates|bars|second_board|mood|board_rules|report|main|work) import", src):
            if dep == mod:
                continue
            assert LAYER.get(dep, 0) < layer or (mod, dep) in SAME_LAYER_OK,                 f"{mod}(L{layer}) -> {dep}(L{LAYER.get(dep, '?')}) 违反分层单向规则"
    # 6) calib 包（横切研究工具）：禁止依赖生产 L3+ 模块与绕过门面访问子包。
    #    calib 只准用 data_source 门面 / trade_rules / config / calib 内部——
    #    它是 calibrate 的实现体，不是生产链一环，混进 report/ledger/pipeline
    #    依赖会让研究工具与生产展示层双向纠缠。
    for modname in os.listdir("calib"):
        if not modname.endswith(".py") or modname == "__init__.py":
            continue
        csrc = io.open(os.path.join("calib", modname), encoding="utf-8").read()
        assert "from datasources" not in csrc and "import datasources." not in csrc,                 f"calib/{modname} 绕过 data_source 门面直接依赖子包"
        for dep in re.findall(r"from (pipeline|analyzer|report|ledger|main|work) import", csrc):
            raise AssertionError(f"calib/{modname} 依赖生产 L3+ 模块 {dep}（研究工具不得进生产链）")
    print("PASS module contracts")


def test_trade_rules():
    """排板成交模型 + 卖出规则（纯函数，合成K线）。"""
    import trade_rules as tr
    n = 12
    close = [10.0] * n
    close[8], close[9] = 11.0, 12.1          # 8=首板, 9=二板(事件日)
    close[10] = 13.31                        # T+1 封死(12.1*1.1)
    close[11] = 14.64                        # T+2 再封板 → R1 持有到 T+3 开盘卖
    opn = [9.9] * n
    opn[10] = 12.5                           # T+1 高开但非一字
    opn[11] = 14.64                          # T+2 一字开盘
    high = [c + 0.1 for c in close]
    high[10] = 13.31                         # T+1 盘中触涨停(回封成交)
    df = pd.DataFrame({
        "date": [dt.date(2026, 6, 1) + dt.timedelta(days=i) for i in range(n)],
        "open": opn, "close": close, "high": high, "low": [c - 0.1 for c in close],
        "volume": 1000.0,
    })
    fill = tr.simulate_fill(df, 9)
    assert fill["fill"] and not fill["one_word_open"] and fill["sealed_close"]
    ex = tr.simulate_exit(df, 9, fill)
    assert ex["rule"] == "R1封板持有"
    assert abs(ex["ret"] - (14.64 / 13.31 - 1)) < 1e-9 or ex["exit_idx"] == 11

    # R2：T+1 炸板 → T+1 不可卖（A 股 T+1），T+2 开盘卖
    df2 = df.copy()
    df2.loc[10, "close"] = 12.5
    df2.loc[11, "open"] = 11.8                     # T+2 低开
    fill2 = tr.simulate_fill(df2, 9)
    assert fill2["fill"] and not fill2["sealed_close"]
    ex2 = tr.simulate_exit(df2, 9, fill2)
    assert ex2["rule"] == "R2炸板T+2卖"
    assert abs(ex2["ret"] - (11.8 / tr.limit_price(12.1) - 1)) < 1e-9

    # R3：一字开盘不成交
    df3 = df.copy()
    df3.loc[10, "open"] = 13.31
    fill3 = tr.simulate_fill(df3, 9)
    assert not fill3["fill"] and fill3["one_word_open"]
    assert tr.simulate_exit(df3, 9, fill3)["rule"] == "R3未成交"

    # STAGE_POSITION 完整性
    import mood
    for st in ("高潮", "发酵", "回暖", "分歧", "冰点", "退潮", "未知"):
        assert 0 <= mood.STAGE_POSITION[st] <= 1
    print("PASS trade rules")


def test_end_to_end_report():
    tmp_dir = "out_test"
    # mock 掉网络：合成 60 根上行日K（昨日+今日双涨停结构）
    def fake_daily(code, end_date):
        n = 20
        close = np.full(n, 10.0)
        close[-2], close[-1] = 11.0, 12.1
        return pd.DataFrame({
            "date": [end_date - dt.timedelta(days=int(n - 1 - i)) for i in range(n)],
            "open": np.r_[np.full(n - 2, 9.95), 10.4, 11.55], "close": close,
            "high": close + 0.05, "low": close - 0.05,
            "volume": 1000.0,
        })

    import bars as bars_mod
    orig_fetch = bars_mod.fetch_daily
    bars_mod.fetch_daily = fake_daily   # 补丁真实消费方（bars.acquire_bars 的模块全局）

    spot = pd.DataFrame([
        dict(code="600000", name="测试甲", close=11.00, high=11.00, low=10.10,
             prev_close=10.0, pct=10.0, amount=1e8, turnover=5.0),
        dict(code="600003", name="测试乙", close=9.40, high=9.80, low=9.00,
             prev_close=10.0, pct=-6.0, amount=1e8, turnover=5.0),
    ])
    cands = scr.build_candidates(spot)
    try:
        results, skipped = scr.analyze_all(cands, dt.date(2025, 6, 10),
                                           {"600000": {"lianban": 2, "fund": 5e7}},
                                           workers=2)
    finally:
        bars_mod.fetch_daily = orig_fetch
    assert len(results) == 2 and not skipped
    by = {r["code"]: r for r in results}
    assert by["600003"]["ok"] and not by["600003"]["board_pass"]   # 翘板股零日K
    assert by["600000"]["board_pass"] or by["600000"]["board_score"] > 0
    assert by["600000"]["seal_ratio"] == 0.5                       # 5e7/1e8

    txt, csv, _ = rpt.write_report(results, skipped, cands, dt.date(2025, 6, 10),
                                tmp_dir, signal_only=False)
    body = open(txt, encoding="utf-8").read()
    assert "市场情绪速览" in body and "曾涨停" in body and "生成" in body
    assert "附、全部候选（--all）" in body and "600000" in body
    cdf = pd.read_csv(csv, dtype={"code": str})
    assert set(cdf["code"]) == {"600000", "600003"}
    assert set(cdf["trade_date"]) == {"2025-06-10"}
    shutil.rmtree(tmp_dir, ignore_errors=True)            # 含 archive 子目录一并清理
    print("PASS end-to-end report")


def test_em_spot_units():
    """东财快照单位契约：turnover 百分数→小数（C维小数阈值口径），volume 手，pct 百分数。"""
    from datasources.spot import _em_rows_to_frame
    rows = [{"f12": "600000", "f14": "浦发", "f2": 10.0, "f15": 10.5, "f16": 9.9,
             "f17": 10.1, "f18": 9.8, "f3": 2.04, "f5": 123456.0, "f6": 1.2e8,
             "f8": 2.53}]
    df = _em_rows_to_frame(rows)
    r = df.iloc[0]
    assert abs(float(r["turnover"]) - 0.0253) < 1e-9      # 2.53% → 0.0253
    assert float(r["volume"]) == 123456.0                 # 手，不换算
    assert abs(float(r["pct"]) - 2.04) < 1e-9             # 百分数保持
    assert str(r["code"]) == "600000"
    print("PASS em spot units")


def test_spot_fallback_chain():
    """快照两级降级链每级都可独立验证（2026-12-01 修复）。

    新浪这一级此前借道 akshare 私有模块 `akshare.utils.demjson`——该模块在
    akshare 1.20.16 已被移除 → 实测抛「新浪快照依赖不可用: cannot import name
    'demjson' from 'akshare.utils'」，两级降级链实际只剩东财一级；东财不可达时
    fetch_spot 返回 None → pipeline 抛「快照获取失败」，整日复盘中止。

    本测试：① 新浪级端点/参数本地自带（不再依赖 akshare 私有 API）；
    ② 假响应驱动新浪级，验证列与单位口径；③ 东财级抛错时降级链自动走到新浪。
    """
    from pathlib import Path

    import requests

    import datasources.spot as SP

    # ① 模块里没有任何 akshare 导入语句（端点/参数本地自带）
    src = Path(SP.__file__).read_text(encoding="utf-8")
    import re as _re
    assert not _re.search(r"^\s*(?:from|import)\s+akshare", src, _re.M), \
        "新浪级仍在依赖 akshare（私有 API 在 1.20.16 已移除）"

    rows_data = [{"symbol": f"sh60{i:04d}", "name": f"票{i}",
                  "trade": "10.00", "settlement": "9.90", "open": "9.95",
                  "high": "10.10", "low": "9.80", "changepercent": "1.01",
                  "amount": "12345", "volume": "100000",
                  "turnoverratio": "2.53"} for i in range(120)]
    calls: list = []

    class _Resp:
        def __init__(self, text):
            self.text = text

    def _fake_get(url, params=None, headers=None, timeout=None):
        calls.append((url, params))
        if "getHQNodeStockCount" in url:
            return _Resp(str(len(rows_data)))
        page = int((params or {}).get("page", "1"))
        num = int((params or {}).get("num", "80"))
        chunk = rows_data[(page - 1) * num:(page - 1) * num + num]
        return _Resp(json.dumps(chunk))

    import datasources.http as HTTP
    real_get = requests.get
    real_em = SP._spot_em_direct
    real_guard = HTTP.assert_public_url
    try:
        # ② 新浪级自足：假响应即可跑通（若仍依赖 demjson，这里会直接炸）
        requests.get = _fake_get
        # 出站守卫打桩：本用例不联网，不该触发 DNS 解析
        HTTP.assert_public_url = lambda url: None
        df = SP._spot_sina()
        assert len(df) == 120
        assert set(df["code"]) == {f"60{i:04d}" for i in range(120)}
        # 单位契约：volume 股→手、turnoverratio 百分数→小数、pct 百分数
        assert abs(float(df.iloc[0]["volume"]) - 1000.0) < 1e-9
        assert abs(float(df.iloc[0]["turnover"]) - 0.0253) < 1e-12
        assert abs(float(df.iloc[0]["pct"]) - 1.01) < 1e-9
        assert calls[0][0] == SP.SINA_COUNT_URL

        # ③ 东财级抛错 → 降级链自动走到新浪级（不再整链失败）
        def _em_boom():
            raise ConnectionError("东财各主机均不可达")

        SP._spot_em_direct = _em_boom
        got = SP.fetch_spot(trade_date=None, cache_dir=None, live=True)
        assert got is not None and len(got) == 120, got
    finally:
        requests.get = real_get
        SP._spot_em_direct = real_em
        HTTP.assert_public_url = real_guard
    print("PASS spot fallback chain")


def test_watch_tier():
    """明日清单可执行期望分档：一字剔除、实体0.5~0.8与高开≤0.3为★★★、按档位排序。"""
    def mk(code, name, open_, prev, close, vr):
        return {"code": code, "name": name, "pools": ["涨停"], "zt_status": "封板",
                "dt_status": "", "open": open_, "prev_close": prev, "close": close,
                "pct": 10.0, "amp": 8.0, "amount": 1e8, "turnover": 0.08,
                "ok": True, "skip_reason": "", "lianban": 1, "zhaban_times": 0,
                "industry": "", "fbt": "", "fund": float("nan"),
                "seal_ratio": float("nan"), "ltsz": float("nan"),
                "board_pass": False, "board_score": 0, "board_note": "",
                "vol_ratio": vr}
    # 实体0.65(★★★粮仓) / 高开0.25(★★★稀有) / 高开0.60(★★☆) / 实体0.40(★☆☆) / 一字(剔除)
    results = [
        mk("600001", "实体粮仓", 10.1, 10.0, 11.0, 0.65),
        mk("600002", "高开金矿", 10.5, 10.0, 11.0, 0.25),
        mk("600003", "高开次优", 10.5, 10.0, 11.0, 0.60),
        mk("600004", "实体末位", 10.1, 10.0, 11.0, 0.40),
        mk("600005", "一字剔除", 11.0, 10.0, 11.0, 0.30),
    ]
    tmp = "out_watch_test"
    txt, _, _ = rpt.write_report(results, [], results, dt.date(2025, 6, 10), tmp,
                              signal_only=True, ctx={})
    body = open(txt, encoding="utf-8").read()
    assert "附录·早盘+5%备选" not in body               # 附录已删，排序断言随之移除
    assert "一字剔除" in body.split("今日一字/准一字")[1]    # 只出现在备注行
    shutil.rmtree(tmp, ignore_errors=True)
    print("PASS watch tier")


def test_open_pool():
    """开盘买入池主区块：档位排序、一字/缩量/高位放量排除、期望与风险标注。"""
    def mk(code, name, open_, prev, close, vr, lb=1):
        return {"code": code, "name": name, "pools": ["涨停"], "zt_status": "封板",
                "dt_status": "", "open": open_, "prev_close": prev, "close": close,
                "pct": 10.0, "amp": 8.0, "amount": 1e8, "turnover": 0.08,
                "ok": True, "skip_reason": "", "lianban": lb, "zhaban_times": 0,
                "industry": "", "fbt": "", "fund": float("nan"),
                "seal_ratio": float("nan"), "ltsz": float("nan"),
                "board_pass": False, "board_score": 0, "board_note": "",
                "vol_ratio": vr}
    results = [
        mk("600001", "三板温和", 10.1, 10.0, 11.0, 1.2, lb=3),   # ★★★ +1.5%/62%
        mk("600002", "二板实体", 10.1, 10.0, 11.0, 1.0, lb=2),   # ★★★ +0.6%/51%
        mk("600003", "首板备选", 10.1, 10.0, 11.0, 1.0),         # ★☆☆ 观察名单
        mk("600004", "缩量票", 10.1, 10.0, 11.0, 0.6),           # 排除→附录
        mk("600005", "一字票", 11.0, 10.0, 11.0, 1.2),           # 排除(一字)
        mk("600006", "高位放量", 10.1, 10.0, 11.0, 2.0, lb=3),   # 排除(3板vr>1.5)
    ]
    tmp = "out_open_pool_test"
    txt, _, _ = rpt.write_report(results, [], results, dt.date(2025, 6, 10), tmp,
                              signal_only=True, ctx={"cycle_stage": "发酵"})
    body = open(txt, encoding="utf-8").read()
    assert "封板温和量观察" in body                   # 已降级为观察名单
    assert "历史开→开+1.5%/62%" in body and "历史开→开+0.6%/51%" in body
    assert "不推荐买入" in body
    assert body.index("三板温和") < body.index("二板实体")
    assert "数学终审" in body                          # t=-0.19 声明行
    assert "首板备选" in body                          # 数据行保留
    assert "缩量票 1 只不入池" in body
    assert "今日一字/准一字 1 只未列" in body and "：一字票" in body
    assert "高位放量（3板+·vr>1.5）1 只排除" in body
    assert "t=-0.19" in body                           # 数学终审声明
    assert "附录·早盘+5%备选" not in body               # 附录已按需求删除
    # 空仓警示路径：无 tier0 时
    txt2, _, _ = rpt.write_report(results[2:], [], results[2:], dt.date(2025, 6, 10),
                               tmp, signal_only=True, ctx={})
    body2 = open(txt2, encoding="utf-8").read()
    assert "封板温和量观察" in body2
    shutil.rmtree(tmp, ignore_errors=True)
    print("PASS open pool")


def test_slam_ledger():
    """打板画像台账（2026-09-15 起接成交模型，README 待办#5）：
    D1 登记涨停价 → D2 按 T+1 行情判定成交（一字排队不成交/触板回封成交）
    → D3 开盘卖出核收益；pnl_net 扣双边成本。"""
    def mk(code, name, open_, prev, close, vr, lb=1):
        return {"code": code, "name": name, "pools": ["涨停"], "zt_status": "封板",
                "dt_status": "", "open": open_, "prev_close": prev, "close": close,
                "pct": 10.0, "amp": 8.0, "amount": 1e8, "turnover": 0.08,
                "ok": True, "skip_reason": "", "lianban": lb, "zhaban_times": 0,
                "industry": "", "fbt": "", "fund": float("nan"),
                "seal_ratio": float("nan"), "ltsz": float("nan"),
                "board_pass": False, "board_score": 0, "board_note": "",
                "vol_ratio": vr}
    from config import COST_ROUND_TRIP
    results_d1 = [mk("600010", "打板票A", 10.1, 10.0, 11.0, 0.65),   # 画像内
                  mk("600011", "深缩排除", 10.1, 10.0, 11.0, 0.3),    # vr≤0.5 排除
                  mk("600012", "秒板排除", 10.6, 10.0, 11.0, 0.65)]   # 开盘>3% 排除
    tmp = "out_slam_test"
    spot1 = pd.DataFrame([{"code": "600010", "pct": 4.5, "open": 11.2,
                           "high": 11.6, "low": 11.0, "close": 11.5,
                           "prev_close": 11.0}])
    txt, _, _ = rpt.write_report(results_d1, [], results_d1, dt.date(2025, 6, 10),
                              tmp, signal_only=True, ctx={}, spot=spot1)
    body = open(txt, encoding="utf-8").read()
    assert "打板台账核账" in body                        # 区块已删，台账照常核账
    assert "打板价(涨停)=11.00" not in body              # 渲染区块确认已删
    assert "今日画像·登记" in body and "打11.0" in body   # 登记中：明晚才判定成交
    led0 = pd.read_csv(os.path.join(tmp, "archive", "slam_ledger.csv"), dtype={"code": str})
    a0 = led0[led0["code"] == "600010"].iloc[0]          # 画像票已登记
    assert abs(float(a0["buy_price"]) - 11.0) < 1e-9      # slam台账买价=涨停价登记
    assert pd.isna(a0["fill"])                            # 登记晚 T+1 不存在，待判定
    assert led0[led0["code"] == "600011"].empty          # 深缩量排除
    assert led0[led0["code"] == "600012"].empty          # 秒板排除
    # D2：600010 非一字开盘 11.55、盘中回封触板 12.10 → 以涨停价成交（fill=1）；
    #     600013 新画像票登记，次日再判
    results_d2 = [mk("600013", "新票B", 5.05, 5.0, 5.5, 0.7)]
    spot2 = pd.DataFrame([{"code": "600010", "pct": 9.1, "open": 11.55,
                           "high": 12.10, "low": 11.4, "close": 12.0,
                           "prev_close": 11.0},
                          {"code": "600013", "pct": 10.0, "open": 5.05,
                           "high": 5.5, "low": 5.0, "close": 5.5,
                           "prev_close": 5.0}])
    txt2, _, _ = rpt.write_report(results_d2, [], results_d2, dt.date(2025, 6, 11),
                               tmp, signal_only=True, ctx={}, spot=spot2)
    body2 = open(txt2, encoding="utf-8").read()
    assert "今晨判定" in body2 and "成交 1 只" in body2
    led2 = pd.read_csv(os.path.join(tmp, "archive", "slam_ledger.csv"),
                       dtype={"code": str})
    a2 = led2[led2["code"] == "600010"].iloc[0]
    assert int(a2["fill"]) == 1 and a2["fill_date"] == "2025-06-11"
    assert pd.isna(a2["sell_open"])                       # 成交后 T+2 开盘才卖
    # D3：600010 开盘 12.71 卖出 → +15.55%；600013 一字开盘 6.05 → 排队不成交
    spot3 = pd.DataFrame([{"code": "600010", "pct": -2.0, "open": 12.71,
                           "high": 12.8, "low": 12.4, "close": 12.5,
                           "prev_close": 12.0},
                          {"code": "600013", "pct": 10.0, "open": 6.05,
                           "high": 6.05, "low": 6.05, "close": 6.05,
                           "prev_close": 5.5}])
    txt3, _, _ = rpt.write_report([], [], [], dt.date(2025, 6, 12),
                               tmp, signal_only=True, ctx={}, spot=spot3)
    body3 = open(txt3, encoding="utf-8").read()
    assert "已打板·卖出" in body3 and "打11.0→卖12.71" in body3 and "+15.6%" in body3
    assert "未成交 1 只" in body3                          # 600013 一字：fill=0 终态
    assert "打板画像 1笔/1日" in body3, body3
    assert "均值+15.55%" in body3 and "中位+15.55%" in body3
    assert "净值+15.55%" in body3 and "复合" not in body3
    led3 = pd.read_csv(os.path.join(tmp, "archive", "slam_ledger.csv"),
                       dtype={"code": str})
    a3 = led3[led3["code"] == "600010"].iloc[0]
    assert abs(float(a3["pnl"]) - round(12.71 / 11.0 - 1, 4)) < 1e-9
    assert abs(float(a3["pnl_net"])
               - round(round(12.71 / 11.0 - 1, 4) - COST_ROUND_TRIP, 4)) < 1e-9
    b3 = led3[led3["code"] == "600013"].iloc[0]
    assert int(b3["fill"]) == 0 and pd.isna(b3["pnl"])    # 未成交不计损益
    shutil.rmtree(tmp, ignore_errors=True)
    print("PASS slam ledger")


def test_open_pool_tracking():
    """开盘买入池台账核账：D1登记买入 → D2开盘卖出闭环 + 累计统计 + 新买入。"""
    tmp = "out_open_track_test"
    os.makedirs(os.path.join(tmp, "archive"), exist_ok=True)
    base_row = {"zt_status": "封板"}
    pd.DataFrame([{**base_row, "trade_date": "2025-06-09", "code": "600010",
                   "name": "池票A", "vol_ratio": 1.0, "open": 10.1,
                   "prev_close": 10.0, "close": 11.0, "lianban": 2},
                  {**base_row, "trade_date": "2025-06-09", "code": "600012",
                   "name": "观察C", "vol_ratio": 1.0, "open": 10.1,
                   "prev_close": 10.0, "close": 10.5, "lianban": 1}]).to_csv(
        os.path.join(tmp, "archive", "signals_20250609.csv"),
        index=False, encoding="utf-8-sig")
    dummy = [{"code": "600999", "name": "占位", "pools": ["涨停"], "zt_status": "",
              "dt_status": "", "close": 5.0, "open": 5.0, "prev_close": 5.0,
              "pct": 0.0, "amp": 1.0, "amount": 1e8, "turnover": 0.01,
              "ok": True, "skip_reason": "", "lianban": 0, "zhaban_times": 0,
              "industry": "", "fbt": "", "fund": float("nan"),
              "seal_ratio": float("nan"), "ltsz": float("nan"),
              "board_pass": False, "board_score": 0, "board_note": ""}]
    # D1（06-10）：A 开盘买入 @11.2
    spot1 = pd.DataFrame([{"code": "600010", "pct": 4.5, "open": 11.2,
                           "high": 11.6, "low": 11.0, "close": 11.5,
                           "prev_close": 11.0},
                          {"code": "600012", "pct": 1.0, "open": 10.6,
                           "high": 10.7, "low": 10.5, "close": 10.6,
                           "prev_close": 10.5}])
    txt, _, _ = rpt.write_report(dummy, [], dummy, dt.date(2025, 6, 10), tmp,
                              signal_only=True, ctx={}, spot=spot1)
    body = open(txt, encoding="utf-8").read()
    assert "开盘买入池核账" in body and "今晨开盘买入" in body and "买11.2" in body
    # 观察登记已折叠为 1 行计数：逐笔买价不再印在报告里（该策略五R 已判死，
    # 逐笔列 24 只会把核心输出挤成配角），但必须留下 CSV 台账出处，折叠≠丢审计
    assert "观察登记" in body and "仅记账验证 1 只" in body
    assert "买10.6" not in body, "观察登记应折叠为计数，不再逐笔列买价"
    assert "open_pool_ledger.csv" in body
    # D2（06-11）：A 开盘卖出 @11.8（+5.36%），B（06-10 归档池票）开盘买入 @10.3
    pd.DataFrame([{**base_row, "trade_date": "2025-06-10", "code": "600011",
                   "name": "池票B", "vol_ratio": 1.0, "open": 10.1,
                   "prev_close": 10.0, "close": 10.0, "lianban": 2}]).to_csv(
        os.path.join(tmp, "archive", "signals_20250610.csv"),
        index=False, encoding="utf-8-sig")
    spot2 = pd.DataFrame([
        {"code": "600010", "pct": 2.7, "open": 11.8, "high": 11.9,
         "low": 11.6, "close": 11.8, "prev_close": 11.5},
        {"code": "600011", "pct": 3.0, "open": 10.3, "high": 10.4,
         "low": 10.1, "close": 10.3, "prev_close": 10.0},
        {"code": "600012", "pct": -1.0, "open": 10.4, "high": 10.5,
         "low": 10.3, "close": 10.4, "prev_close": 10.6}])
    txt, _, _ = rpt.write_report(dummy, [], dummy, dt.date(2025, 6, 11), tmp,
                              signal_only=True, ctx={}, spot=spot2)
    body = open(txt, encoding="utf-8").read()
    assert "今晨开盘卖出（轮动完成 2 只）" in body   # A(买)+C(观察) 都完成轮动
    assert "买11.2→卖11.8" in body and "+5.4%" in body
    assert "买10.3" in body                          # B 新买入
    # _stats_line 新口径：标签缩写以便单行放得下，带交易日数、中位数与净值，
    # 且**不得**再出现「复合」——旧版把同日并发仓当串行全仓连乘，
    # 103 笔得出「复合-80.21%」这种无意义又刺眼的数字
    assert "★★★档 1笔/1日" in body, body
    assert "均值+5.36%" in body and "中位+5.36%" in body
    assert "净值+5.36%" in body and "回撤0.0%" in body
    assert "复合" not in body, "同日并发仓不得按复利连乘"
    assert "观察档 1笔/1日" in body   # C(观察)分账统计
    led_df = pd.read_csv(os.path.join(tmp, "archive", "open_pool_ledger.csv"),
                         dtype={"code": str})
    a = led_df[led_df["code"] == "600010"].iloc[0]
    assert a["status"] == "bought" and str(a["tier"]) == "0"
    assert abs(float(a["pnl"]) - (11.8 / 11.2 - 1)) < 1e-4   # 台账存4位小数
    c = led_df[led_df["code"] == "600012"].iloc[0]
    assert c["status"] == "watch" and str(c["tier"]) == "2"
    assert abs(float(c["pnl"]) - (10.4 / 10.6 - 1)) < 1e-4
    shutil.rmtree(tmp, ignore_errors=True)
    print("PASS open pool tracking")


def test_cycle_series():
    """周期序列归档：追加/同日覆盖幂等，stage 只属于复盘日。"""
    tmp = "out_cycle_test"
    s1 = [{"date": "2025-06-09", "height": 3, "zt_count": 30, "promo": 0.2,
           "break_rate": 0.3, "money": None},
          {"date": "2025-06-10", "height": 5, "zt_count": 40, "promo": 0.3,
           "break_rate": 0.25, "money": 2.5}]
    pipeline.archive_cycle_series(tmp, s1, "发酵")
    path = os.path.join(tmp, "archive", "cycle_series.csv")
    df1 = pd.read_csv(path)
    assert list(df1["date"]) == ["2025-06-09", "2025-06-10"]
    assert df1.iloc[-1]["stage"] == "发酵" and pd.isna(df1.iloc[0]["stage"])
    # 同日重跑：覆盖该日行（指标刷新+stage更新），前日不动
    s2 = [{"date": "2025-06-10", "height": 5, "zt_count": 41, "promo": 0.3,
           "break_rate": 0.25, "money": 3.1}]
    pipeline.archive_cycle_series(tmp, s2, "高潮")
    df2 = pd.read_csv(path)
    assert list(df2["date"]) == ["2025-06-09", "2025-06-10"]
    assert df2.iloc[-1]["stage"] == "高潮"
    assert int(df2.iloc[-1]["zt_count"]) == 41
    assert abs(float(df2.iloc[-1]["money"]) - 3.1) < 1e-9
    assert int(df2.iloc[0]["zt_count"]) == 30      # 前日未被覆盖
    shutil.rmtree(tmp, ignore_errors=True)
    print("PASS cycle series")


def test_doctor():
    """数据体检：量纲回归/数量级漂移/K线口径/量比分布四类告警 + 健康样本零告警。"""
    d = dt.date(2025, 6, 10)
    n = 300
    # 封板判定改走 trade_rules.limit_price（交易所式四舍五入到分）逐只判，
    # 需要昨收：真实快照恒有 prev_close（东财 f18 / 新浪 settlement），此前
    # 夹具缺该列，只能用 pct 近似 → 字面量 pct>=9.9 会漏掉低价位真封板股
    spot = pd.DataFrame({"code": ["600000"] * n, "pct": [1.0] * n,
                         "close": [10.0] * n, "turnover": [0.02] * n,
                         "name": ["测试股"] * n,
                         "prev_close": [10.0 / 1.01] * n})
    spot.loc[spot.index[:40], "pct"] = 10.0        # 40 只主板封板
    # 封板：昨收 10/1.1 → 交易所涨停价 10.00 == 收盘价
    spot.loc[spot.index[:40], "prev_close"] = 10.0 / 1.1
    results = ([{"code": "600000", "lianban": 2, "vol_ratio": 1.0}] * 40
               + [{"code": "600001", "lianban": 0, "vol_ratio": 0.6}] * 60)
    bars = {"600000": pd.DataFrame(
        {"date": [dt.date(2025, 6, 9), d], "close": [9.0, 10.0]})}
    assert pipeline.doctor_check(spot, results, bars, d) == []
    # 昨日播种的旧 bars（末根早于复盘日，非封板股未分析）不参与口径对比
    stale = {"600009": pd.DataFrame(
        {"date": [dt.date(2025, 6, 6), dt.date(2025, 6, 9)], "close": [9.0, 12.0]})}
    assert pipeline.doctor_check(spot, results, stale, d) == []
    assert any("换手率" in w for w in
               pipeline.doctor_check(spot.assign(turnover=2.5), results, bars, d))
    # 全员不封板：昨收同步下调（收盘不再等于涨停价）
    flat = spot.assign(pct=1.0, prev_close=spot["close"] / 1.01)
    assert any("封板" in w for w in
               pipeline.doctor_check(flat, results, bars, d))
    assert any("不一致" in w for w in pipeline.doctor_check(
        spot, results, {"600000": pd.DataFrame(
            {"date": [dt.date(2025, 6, 9), d], "close": [9.0, 12.0]})}, d))
    assert any("量比" in w for w in pipeline.doctor_check(
        spot, [{"code": "600000", "lianban": 1, "vol_ratio": 30.0}] * 20, bars, d))
    print("PASS doctor")


def test_limit_price_matches_exchange():
    """涨跌停价取整单一语义：标量路径 ≡ 候选池向量化路径（全价位网格）。

    2026-09-15 修正的 bug：旧 round(v*100+0.5)/100 双重舍入，v*100 小数落在
    (0,0.5) 时高估一分（4.62→5.09，交易所口径 5.08）。
    2026-11-24 修正的 bug：候选池向量化那一行是无容差的 `floor(v*100+0.5)/100`，
    与标量路径**并不同源**——0.01~300 元网格上 190 个价位低一分（涨停 33 /
    跌停 157，全是昨收尾数 5 分的价位）。跌停价偏低会让真正触及跌停的票不被
    识别（一字跌停振幅为 0，连候选池都进不了）。此测试强制两条路径在涨跌停
    两侧全部恒等。
    """
    import trade_rules as tr
    from candidates import limit_prices, limit_prices_vec
    # bug 区已知值（旧实现分别给 5.09 / 3.67 / 6.09）
    assert tr.limit_price(4.62) == 5.08
    assert tr.limit_price(3.33) == 3.66
    assert tr.limit_price(5.535) == 6.09
    # 向量化旧实现的已知错值：一律低一分
    assert limit_prices_vec(np.array([17.15]), np.array([0.10]))[0][0] == 18.87
    assert limit_prices_vec(np.array([2.65]), np.array([0.10]))[1][0] == 2.39
    assert tr.limit_down_price(17.15) == 15.44 and tr.limit_down_price(2.65) == 2.39
    # 网格恒等（0.01 步长扫 0.01~300 元，覆盖主板全部价位）× 普通/ST 两档
    cents = np.arange(1, 30001)
    pc = cents / 100.0
    for ratio in (0.10, 0.05):
        up, dn = limit_prices_vec(pc, np.full(len(pc), ratio))
        assert (up == np.array([tr.limit_price(p, ratio) for p in pc])).all()
        assert (dn == np.array([tr.limit_down_price(p, ratio) for p in pc])).all()
    name = "普通股"
    assert all(limit_prices(p, name) == (tr.limit_price(p), tr.limit_down_price(p))
               for p in (10.0, 17.15, 2.65, 33.05, 64.85))
    print("PASS limit price matches exchange")


def test_ziyang_limit_price_matches_trade_rules():
    """紫阳执行口径的涨停价/触发价必须走 trade_rules 的唯一实现（2026-12-01 修复）。

    ziyang/ledger.py 此前在 _fill_exec 里自算 round(prev*1.10, 2) 与
    round(prev*1.05, 2)：浮点直算 + Python round 的银行家舍入，在**昨收尾数
    5 分**的价位上与交易所口径分叉——0.01~999.99 元网格上 1231 个涨停价
    （1.231%）、1253 个触发价（1.253%）不符，且**全部偏低一分**
    （如 2.05 → 交易所 2.26，旧口径算 2.25）。

    后果（EXEC 主指标）：一字判定用 limit-0.001，真实可成交的「准一字」开盘
    （开在 2.25 而真涨停价是 2.26）被误判为「一字买不进」→ exec_oo 置空 →
    系统性少计可成交交易，污染 exec_oo / exec_brk5。

    本测试在**整张价位网格**上强制两口径逐点恒等（一次性钉死该类回归），
    并对每一个受影响的价位做端到端行为断言（真涨停价判一字、真涨停价下方
    一分必须判可成交）。
    """
    import trade_rules as tr
    import ziyang.ledger as ZL

    # ── 1) 网格恒等：0.01~999.99 元（主板全部价位）× 涨停 / +5% 触发两档 ──
    for c in range(1, 100000):
        prev = c / 100.0
        assert ZL._limit_price_up(prev) == tr.limit_price(prev), prev
        assert ZL._trigger_price_up5(prev) == tr.limit_price(prev, 0.05), prev

    # ── 2) 旧实现的偏差规模（回归哨兵）：全部低一分，且集中在尾数 5 分 ──
    old_bad_up = [c / 100.0 for c in range(1, 100000)
                  if round(c / 100.0 * 1.10, 2) != tr.limit_price(c / 100.0)]
    old_bad_trig = [c / 100.0 for c in range(1, 100000)
                    if round(c / 100.0 * 1.05, 2) != tr.limit_price(c / 100.0, 0.05)]
    assert len(old_bad_up) == 1231 and len(old_bad_trig) == 1253, (
        len(old_bad_up), len(old_bad_trig))
    assert all(abs(tr.limit_price(p) - (round(p * 1.10, 2) + 0.01)) < 1e-9
               for p in old_bad_up)
    assert all(abs(tr.limit_price(p, 0.05) - (round(p * 1.05, 2) + 0.01)) < 1e-9
               for p in old_bad_trig)
    assert tr.limit_price(2.05) == 2.26 and round(2.05 * 1.10, 2) == 2.25

    # ── 3) _fill_exec 真的走统一口径（打桩验证调用发生，防止有人再内联自算）──
    seen = []
    real_lp = ZL.limit_price
    ZL.limit_price = lambda p, ratio=0.10: (
        seen.append((p, ratio)), real_lp(p, ratio))[1]
    try:
        bars = pd.DataFrame({"date": ["2026-11-23", "2026-11-24", "2026-11-25"],
                             "open": [2.05, 2.20, 2.30],
                             "high": [2.05, 2.26, 2.30],
                             "close": [2.05, 2.20, 2.30]})
        ZL._fill_exec({"verify_date": "2026-11-24"}, bars)
    finally:
        ZL.limit_price = real_lp
    assert seen == [(2.05, 0.10), (2.05, 0.05)], seen

    # ── 4) 端到端行为：对每个受影响价位，真涨停价判一字、下一分必须判可成交 ──
    def _run(prev, open_px):
        r = {"verify_date": "2026-11-24"}
        b = pd.DataFrame({"date": ["2026-11-23", "2026-11-24", "2026-11-25"],
                          "open": [prev, open_px, open_px],
                          "high": [prev, open_px, open_px],
                          "close": [prev, open_px, open_px]})
        ZL._fill_exec(r, b)
        return r

    for prev in old_bad_up:
        limit = tr.limit_price(prev)
        # 真涨停价开盘 → 一字，买不进
        r = _run(prev, limit)
        assert r["exec_flag"].split("|")[0] == "一字", (prev, limit, r)
        assert r["exec_oo"] == "", (prev, limit, r)
        # 低一分开盘 → 真可成交，绝不能被判成「一字买不进」（旧口径在此误判）
        r = _run(prev, round(prev * 1.10, 2))
        assert r["exec_flag"].split("|")[0] != "一字", (prev, limit, r)
        assert r["exec_oo"] != "", (prev, limit, r)

    # ── 5) 同类分叉的其余三处（2026-12-01 一并修）必须同口径 ──
    #   ① ziyang/poolmodel.py 的「一字剔除」（训练样本筛选）
    #   ② ziyang/scorer.py 的 `_yizi` 一字掩码（训练样本对称化）
    #   ③ report.py 的「冲5%≈X / 冲+5%≈X」展示（与判定口径必须一致）
    import report as rpt
    import ziyang.poolmodel as ZPM
    import ziyang.scorer as ZS
    for c in range(1, 100000):
        prev = c / 100.0
        assert rpt._up5_price(prev) == tr.limit_price(prev, 0.05), prev
        # 池模型一字剔除：真涨停价 → 一字
        assert ZPM._is_one_word_open(prev, tr.limit_price(prev)) is True, prev
    # 受影响价位上：低一分开盘（真可成交）绝不能被判成「一字剔除」
    for prev in old_bad_up:
        assert ZPM._is_one_word_open(prev, round(prev * 1.10, 2)) is False, prev
    # 展示口径：受影响价位上「冲+5%」必须等于判定口径（旧口径低一分）
    p5 = old_bad_trig[0]
    assert abs(rpt._up5_price(p5) - (round(p5 * 1.05, 2) + 0.01)) < 1e-9, p5
    # scorer 的一字掩码同样走 limit_price（不内联自算）
    assert ZS.limit_price is tr.limit_price

    # ── 6) 全仓守卫：生产代码里不得再出现「裸比例算价」（ast 扫，忽略注释/docstring）──
    hits = _bare_price_multipliers()
    assert not hits, hits
    print("PASS ziyang limit price matches trade rules")


def _bare_price_multipliers() -> list[str]:
    """生产代码里「用裸比例算价」的位置（ast 扫，忽略注释与 docstring）。

    涨跌停/触发价必须走 trade_rules.limit_price（整数分四舍五入的唯一实现）；
    裸算 close*1.10 / *1.05 在昨收尾数 5 分的价位上低一分，判定与展示口径
    与交易所在差一分（2026-12-01 修复了 4 处）。

    已核对的非价格用途：ziyang/scorer.py 的 squad20 情绪系数（1.10 × 因子）。
    """
    import ast
    import pathlib

    root = pathlib.Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    hits: list[str] = []
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root).as_posix()
        # .venv：第三方源码不在本仓口径内（复审#16：误报 + 拖慢自检）
        if rel.startswith(("tests/", "out/", ".git/", ".venv/", "venv/")):
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        lines = text.splitlines()
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult)):
                continue
            for side in (node.left, node.right):
                if not (isinstance(side, ast.Constant)
                        and isinstance(side.value, float)
                        and round(side.value, 2) in (1.05, 1.1, 0.9, 0.95)):
                    continue
                ctx = lines[node.lineno - 1] if node.lineno <= len(lines) else ""
                if "squad20" in ctx:        # 情绪系数，非价格（已核对）
                    continue
                hits.append(f"{rel}:{node.lineno}: {ctx.strip()}")
    return hits


def test_calib_facade():
    """calib 包门面契约：calibrate.py 重导出拆分前的全部事实公共 API。

    calibrate.cluster_mean 等被 tests 与 out/research/prereg/* 研究脚本导入
    （含 _two_sided_p 私有名）；tests 还在 calibrate.data_source 上打补丁——
    门面必须保持这些访问点可用，拆分才能对调用方零成本。
    """
    import calibrate
    import calib
    for name in ("cluster_mean", "cluster_diff", "two_sided_p", "_two_sided_p",
                 "bh_fdr", "fmt_t", "fmt_mean", "build_features", "analyze_dims",
                 "COLLINEAR_GROUPS", "load_signals", "fetch_forward",
                 "load_forward_cache", "FWD_KEYS", "MAIN_METRIC", "MIN_INFER_DAYS",
                 "BUCKETS", "bucket_stats", "_table", "_contrast_line", "summarize",
                 "oos_section", "source_section", "ledger_section",
                 "LEDGER_EXPECT", "main"):
        assert hasattr(calibrate, name), f"calibrate 门面缺 {name}"
        assert hasattr(calib, name), f"calib 包缺 {name}"
    assert calibrate.MAIN_METRIC == calib.forward.MAIN_METRIC == "net_ret"
    assert calibrate.MIN_INFER_DAYS == calib.forward.MIN_INFER_DAYS == 8
    # 补丁点：patch calibrate.data_source.X 必须被 calib.forward 看到（同一模块对象）
    assert calibrate.data_source is calib.forward.data_source
    print("PASS calib facade")


def test_forward_safe_write():
    """_forward.csv 防覆写：失败旧行回写保底 + 行数骤减拒写。

    旧口径是 to_csv 全量覆写——旧行既是 stale 又重拉失败时该历史样本永久
    消失（_forward.csv 只有 ~200 行 / 23 个交易日，丢不起）。"""
    import calib.cli

    tmp = "out_fwd_safe_test"
    os.makedirs(tmp, exist_ok=True)
    path = os.path.join(tmp, "_forward.csv")
    old = pd.DataFrame([
        {"code": "600001", "date": "2026-08-10", "next_open_pct": 1.0,
         "net_ret": 0.5, "promoted": 1, "one_word": 0, "fillable": 1,
         "tradable_ret": 0.65, "next_close_pct": 2.0, "max3_pct": 3.0},
        {"code": "600002", "date": "2026-08-11", "next_open_pct": 2.0,
         "net_ret": 1.5, "promoted": 0, "one_word": 0, "fillable": 1,
         "tradable_ret": 1.65, "next_close_pct": 3.0, "max3_pct": 4.0},
    ])
    old.to_csv(path, index=False, encoding="utf-8-sig")
    new_rows = [{"code": "600001", "date": "2026-08-10", "net_ret": 0.5}]
    # (1) 600002 重拉失败（在 failed_keys）→ 旧行必须回写，不得消失
    assert calib.cli._safe_write_forward(
        path, new_rows, old, {("600002", "2026-08-11")})
    got = pd.read_csv(path, dtype={"code": str})
    assert set(zip(got["code"], got["date"])) == {("600001", "2026-08-10"),
                                                  ("600002", "2026-08-11")}
    # (2) 行数骤减（<旧表一半且旧表>20 行）→ 拒写，旧文件原样保留
    big_old = pd.concat([old] * 11, ignore_index=True)
    big_old.to_csv(path, index=False, encoding="utf-8-sig")
    assert not calib.cli._safe_write_forward(path, new_rows, big_old, set())
    got2 = pd.read_csv(path, dtype={"code": str})
    assert len(got2) == len(big_old), "拒写时旧文件必须原样保留"
    shutil.rmtree(tmp, ignore_errors=True)
    print("PASS forward safe write")


def test_calib_nodata_row_kept():
    """calib：nodata 行不得被静默删除（2026-12-01 修复）。

    某行被判定 stale → 触发重拉 → 若重拉时该信号日尚未产生后续交易日，
    fetch_forward 返回 "nodata" → cli 只 pending += 1，**不写回 rows 也不进
    failed_keys** → _safe_write_forward 的 out = rows + carry 中该行彻底消失。
    _forward.csv 是 calib 全部下游统计的唯一输入；「旧行保底回写」护栏
    （自称防最高风险的数据丢失路径）恰好漏掉这一类。
    """
    import tempfile

    import calib.cli

    tmp = tempfile.mkdtemp()
    try:
        arc = os.path.join(tmp, "archive")
        os.makedirs(arc, exist_ok=True)
        fwd_path = os.path.join(arc, "_forward.csv")
        pd.DataFrame([
            {"code": "600001", "name": "甲", "trade_date": "2026-08-10",
             "board_score": 72, "close": 10.0, "weekday": "周一"},
            {"code": "600002", "name": "乙", "trade_date": "2026-08-11",
             "board_score": 55, "close": 20.0, "weekday": "周二"},
        ]).to_csv(os.path.join(arc, "signals_20260810.csv"), index=False,
                  encoding="utf-8-sig")
        # 旧 _forward.csv：600001 的行键齐全（走缓存）；600002 的行缺 max3_pct
        # （stale → 本次重拉 → nodata）
        old = pd.DataFrame([
            {"code": "600001", "date": "2026-08-10", "board_score": 72,
             "close": 10.0, "next_open_pct": 1.0, "next_close_pct": 2.0,
             "max3_pct": 3.0, "promoted": 1, "one_word": 0, "fillable": 1,
             "tradable_ret": 0.65, "net_ret": 0.5},
            {"code": "600002", "date": "2026-08-11", "board_score": 55,
             "close": 20.0, "next_open_pct": 2.0, "next_close_pct": 3.0,
             "promoted": 0, "one_word": 0, "fillable": 1,
             "tradable_ret": 1.65, "net_ret": 1.5},
        ])
        old.to_csv(fwd_path, index=False, encoding="utf-8-sig")

        m = {"next_open_pct": 1.0, "next_close_pct": 2.0, "max3_pct": 3.0,
             "promoted": 1, "one_word": 0, "fillable": 1,
             "tradable_ret": 0.65, "net_ret": 0.5}
        real_fetch = calib.cli.fetch_forward

        def _fake_fetch(code, signal_date, base_close, cache):
            if code == "600002":
                return "nodata", None      # 信号日刚过、次日还没到
            return "ok", dict(m)

        calib.cli.fetch_forward = _fake_fetch
        argv = sys.argv
        sys.argv = ["calib", "--out", tmp]
        try:
            calib.cli.main()
        finally:
            sys.argv = argv
            calib.cli.fetch_forward = real_fetch

        got = pd.read_csv(fwd_path, dtype={"code": str})
        keys = set(zip(got["code"], got["date"]))
        assert ("600002", "2026-08-11") in keys, \
            f"nodata 行被静默删除：{keys}"
        assert ("600001", "2026-08-10") in keys, keys

        # 单测层：carry_keys 里的旧行必须原样回写（与 failed_keys 同权）
        carry_path = os.path.join(tmp, "_forward_carry.csv")
        old.to_csv(carry_path, index=False, encoding="utf-8-sig")
        assert calib.cli._safe_write_forward(
            carry_path, [{"code": "600001", "date": "2026-08-10"}], old,
            set(), {("600002", "2026-08-11")})
        got2 = pd.read_csv(carry_path, dtype={"code": str})
        assert set(zip(got2["code"], got2["date"])) == {
            ("600001", "2026-08-10"), ("600002", "2026-08-11")}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS calib nodata row kept")


def test_research_scan_window_and_lianban():
    """research_scan：连板数/量比/事件日缺口新列 + 窗口冻结锚点（待办#6）。"""

    import research_scan as rs

    tmp = "out_rscan_test"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    meta = os.path.join(tmp, "window.json")
    orig_meta, rs.WINDOW_META = rs.WINDOW_META, meta
    orig_events, rs.EVENTS = rs.EVENTS, os.path.join(tmp, "events.csv")
    try:
        # (1) 窗口冻结：首次计算落锚 → 之后传再大的 months 也返回锚点
        d0 = dt.date(2025, 9, 5)
        a1 = rs.window_start(1)
        assert a1 == dt.date.today() - dt.timedelta(days=31)
        a2 = rs.window_start(12)
        assert a2 == a1, "锚点已冻结，months 再大也不得滑动"
        assert json.load(open(meta, encoding="utf-8"))["start"] == f"{a1:%Y-%m-%d}"
        # (2) 显式重锚
        a3 = rs.window_start(12, refreeze=True)
        assert a3 == dt.date.today() - dt.timedelta(days=372)

        # (3) scan_events 新列：构造 3 连板序列（第 5~7 日连续 +10% 涨停，
        #     事件日 = 第 7 日；扫描循环从 i>=6 起，事件必须落在其后）
        def row(d, o, c, v):
            return {"date": d, "open": o, "close": c, "volume": v}
        days = [d0 + dt.timedelta(days=i) for i in range(12)]
        px = 10.0
        rows = []
        for i, d in enumerate(days):
            if 5 <= i <= 7:                     # 三连板
                o, c, v = round(px * 1.02, 3), round(px * 1.10, 3), 5.0e6
            else:
                o, c, v = px, round(px * 0.99, 3), 1.0e7
            rows.append(row(d, o, c, v))
            px = c
        df = pd.DataFrame(rows)
        evs = rs.scan_events(df, d0)
        ev = [e for e in evs if e["date"] == days[7]]
        assert ev, "第7日应为事件日（第3个涨停）"
        e = ev[0]
        assert e["lianban"] == 3, "三连板事件 lianban 必须为 3"
        assert e["gap_event"] == round(float(rows[7]["open"] / rows[6]["close"] - 1), 4)
        base = df["volume"].iloc[2:7].mean()    # 前5日均量（i=7 的窗口 [2,7)）
        assert e["vr"] == round(float(df["volume"].iloc[7] / base), 2)
        # 事件检测未变：gap_next/one_word_next 语义保持
        assert e["one_word_next"] is False or e["gap_next"] >= 0.09
    finally:
        rs.WINDOW_META, rs.EVENTS = orig_meta, orig_events
    shutil.rmtree(tmp, ignore_errors=True)
    print("PASS research scan window & lianban")


def test_ledger_backfill_settlement():
    """台账跳日结算（待办#5）：按预期 T+1 日开盘价结算，而非下次运行日开盘。

    场景：周二 06-10 登记买入；周三 06-11 未运行（spot 由缓存补）；
    周四 06-12 运行 → 必须以**周三**开盘价结算（sell_date=06-11），并在报告
    标注「补结」。旧实现会拿周四开盘价悄悄记成 T+1 卖。"""
    tmp = "out_settle_test"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "archive"), exist_ok=True)
    base_row = {"zt_status": "封板"}
    pd.DataFrame([{**base_row, "trade_date": "2025-06-09", "code": "600010",
                   "name": "池票A", "vol_ratio": 1.0, "open": 10.1,
                   "prev_close": 10.0, "close": 11.0, "lianban": 2}]).to_csv(
        os.path.join(tmp, "archive", "signals_20250609.csv"),
        index=False, encoding="utf-8-sig")
    dummy = [{"code": "600999", "name": "占位", "pools": ["涨停"], "zt_status": "",
              "dt_status": "", "close": 5.0, "open": 5.0, "prev_close": 5.0,
              "pct": 0.0, "amp": 1.0, "amount": 1e8, "turnover": 0.01,
              "ok": True, "skip_reason": "", "lianban": 0, "zhaban_times": 0,
              "industry": "", "fbt": "", "fund": float("nan"),
              "seal_ratio": float("nan"), "ltsz": float("nan"),
              "board_pass": False, "board_score": 0, "board_note": ""}]
    from config import COST_ROUND_TRIP
    # 周二（06-10）：登记买入 @11.2
    spot_tue = pd.DataFrame([{"code": "600010", "pct": 4.5, "open": 11.2,
                              "high": 11.6, "low": 11.0, "close": 11.5,
                              "prev_close": 11.0}])
    rpt.write_report(dummy, [], dummy, dt.date(2025, 6, 10), tmp,
                     signal_only=True, ctx={}, spot=spot_tue)
    led0 = pd.read_csv(os.path.join(tmp, "archive", "open_pool_ledger.csv"),
                       dtype={"code": str})
    a0 = led0[led0["code"] == "600010"].iloc[0]
    assert abs(float(a0["buy_open"]) - 11.2) < 1e-9
    # 周三（06-11）未运行：把周三 spot 存进滚动缓存（结算数据源）
    cache_store.save_spot(tmp, dt.date(2025, 6, 11), pd.DataFrame(
        [{"code": "600010", "pct": -1.0, "open": 11.34, "high": 11.4,
          "low": 11.1, "close": 11.3, "prev_close": 11.5}]))
    # 周四（06-12）运行：必须以周三开盘 11.34 结算（T+1），不是周四开盘
    spot_thu = pd.DataFrame([{"code": "600010", "pct": -3.0, "open": 11.0,
                              "high": 11.1, "low": 10.9, "close": 11.0,
                              "prev_close": 11.3}])
    txt, _, _ = rpt.write_report(dummy, [], dummy, dt.date(2025, 6, 12), tmp,
                                 signal_only=True, ctx={}, spot=spot_thu)
    body = open(txt, encoding="utf-8").read()
    assert "补结 1 笔" in body, body[-2000:]
    led = pd.read_csv(os.path.join(tmp, "archive", "open_pool_ledger.csv"),
                      dtype={"code": str})
    a = led[led["code"] == "600010"].iloc[0]
    assert a["sell_date"] == "2025-06-11", "结算日必须是预期 T+1（周三），非运行日"
    assert abs(float(a["sell_open"]) - 11.34) < 1e-9
    assert abs(float(a["pnl"]) - round(11.34 / 11.2 - 1, 4)) < 1e-9
    assert abs(float(a["pnl_net"])
               - round(round(11.34 / 11.2 - 1, 4) - COST_ROUND_TRIP, 4)) < 1e-9
    shutil.rmtree(tmp, ignore_errors=True)
    print("PASS ledger backfill settlement")


def test_watchlist_block():
    """明日关注清单：三模式合并去重、评分降序、硬性 ≤5 只、置于决策摘要之后。

    用户诉求：不要「这个模式一种、那个模式一种」散在各区块——同一张名单
    按评分排序，最多 5 只。开盘池（五R 判死）不得混入。"""
    def mk(code, name, open_, prev, close, vr, lb, score, note=""):
        return {"code": code, "name": name, "pools": ["涨停"], "zt_status": "封板",
                "dt_status": "", "open": open_, "prev_close": prev,
                "close": close, "pct": 10.0, "amp": 8.0, "amount": 1e8,
                "turnover": 0.08, "ok": True, "skip_reason": "",
                "lianban": lb, "zhaban_times": 0, "industry": "", "fbt": "",
                "fund": float("nan"), "seal_ratio": float("nan"),
                "ltsz": float("nan"),
                "board_pass": score >= 70, "board_score": score,
                "board_note": note or "题材:X │ 首板:实体 │ 二板:高开+2.6%",
                "vol_ratio": vr}
    tmp = "out_watchlist_test"
    shutil.rmtree(tmp, ignore_errors=True)
    results = [
        mk("600001", "龙头甲", 10.2, 10.0, 11.0, 0.65, 2, 82),   # 龙头+打板(vr0.65·开+2%)
        mk("600002", "龙头乙", 10.5, 10.0, 11.0, 1.50, 2, 76),   # 仅龙头(量比超画像与盯盘)
        mk("600003", "龙头丙", 10.8, 10.0, 11.0, 0.30, 2, 71),   # 龙头+5%盯盘(vr0.3非打板)
        mk("600004", "三板丁", 10.1, 10.0, 11.0, 0.70, 3, 0),    # 仅打板(3板无评分)
        mk("600005", "首板戊", 10.2, 10.0, 11.0, 0.50, 1, 0),    # 仅+5%盯盘(首板缩量)
    ]
    spot = pd.DataFrame([{"code": f"60000{i}", "pct": 1.0, "open": 11.0,
                          "high": 11.2, "low": 10.9, "close": 11.0,
                          "prev_close": 11.0} for i in range(1, 6)])
    txt, _, _ = rpt.write_report(results, [], results, dt.date(2025, 6, 10),
                                 tmp, signal_only=True, ctx={}, spot=spot)
    body = open(txt, encoding="utf-8").read()
    # 区块存在且紧跟决策摘要、在情绪速览之前
    i_sum = body.find("明日决策摘要")
    i_watch = body.find("明日关注清单")
    i_mood = body.find("市场情绪速览")
    assert 0 < i_sum < i_watch < i_mood, (i_sum, i_watch, i_mood)
    # 恰好 5 只、按评分降序、无分票按连板数排在有分票后
    import re as _re
    rows = _re.findall(r"^  (\d)\. ", body[body.find("明日关注清单"):
                                           body.find("▎市场情绪速览")], _re.M)
    assert len(rows) == 5, rows
    order = [(body.find("82分"), body.find("76分"), body.find("71分"))
             for _ in [0]][0]
    assert order[0] < order[1] < order[2]
    # 去重与标签叠加：龙头甲同时是打板画像票 → 一行两个标签
    assert "龙头·打板" in body and "龙头·+5%盯盘" in body
    # 打板票不重复叠 +5%盯盘 标签
    assert "打板·+5%盯盘" not in body
    # 排板价提示（无评分打板票）
    assert "排板≈" in body
    # 截断：7 只过线 → 只列 5 只并注明
    results2 = [mk(f"60001{i}", f"票{i}", 10.2, 10.0, 11.0, 1.5, 2, 85 - i)
                for i in range(7)]
    spot2 = pd.DataFrame([{"code": f"60001{i}", "pct": 1.0, "open": 11.0,
                           "high": 11.2, "low": 10.9, "close": 11.0,
                           "prev_close": 11.0} for i in range(7)])
    txt2, _, _ = rpt.write_report(results2, [], results2, dt.date(2025, 6, 11),
                                  tmp, signal_only=True, ctx={}, spot=spot2)
    body2 = open(txt2, encoding="utf-8").read()
    seg2 = body2[body2.find("明日关注清单"):body2.find("▎市场情绪速览")]
    rows2 = _re.findall(r"^  (\d)\. ", seg2, _re.M)
    assert len(rows2) == 5 and "另有 2 只" in seg2, seg2
    shutil.rmtree(tmp, ignore_errors=True)
    print("PASS watchlist block")


def test_watchlist_unified_score():
    """统一关注分：三模式一张榜、档位锚点、共振加分、排序=看好度。

    用户要求：全部模式的票用统一评分体系打分取前五，分数越高越看好。
    档位锚点见 report._WATCH_MODE_BASE 注释（每个数字对应项目自己的
    实测/判定状态）。N字/十字星已全量移除（五U终止/五N打板子集）。"""
    def mk(code, name, score=0, vr=None, lb=1, close=11.0, note=""):
        return {"code": code, "name": name, "zt_status": "封板",
                "board_pass": score >= 70, "board_score": score,
                "board_note": note or "题材:X │ 首板:实体 │ 二板:高开+2.6%",
                "vol_ratio": vr, "lianban": lb, "close": close, "open": 10.5,
                "prev_close": 10.0}
    board = [mk("600100", "龙头A", 86, vr=0.65, lb=2)]          # 86×0.7+30 = 90
    slam = [mk("600200", "打板B", vr=0.70, lb=3)]               # 56+26 = 82
    watch = [mk("600300", "盯盘C", vr=0.50, lb=1)]              # 52+24 = 76
    lines = rpt._watchlist_lines(board, slam, watch)
    body = "\n".join(lines)
    # 三个模式各有一行，排序 = 统一关注分降序 = 看好度
    pos = [body.find(c) for c in ("600100", "600200", "600300")]
    assert all(p > 0 for p in pos) and pos == sorted(pos), pos
    assert "90分" in body and "82分" in body and "76分" in body
    # 断言比对**去 ANSI 后的正文**：termstyle 的开关取自 sys.stdout.isatty()，
    # Git Bash 的 /dev/null 对原生 Windows Python 报 isatty()=True → 渲染文本带
    # ANSI 码，"[龙头]" 这样的字面量不再是子串（脚本入口曾因此退出 1）。
    # 只增强不放宽：断言的语义仍是「三个模式标签都渲染出来了」。
    import termstyle as _ts
    body_plain = _ts.strip_ansi(body)
    for tag in ("[龙头]", "[打板]", "[+5%盯盘]"):
        assert tag in body_plain, tag
    # 难成交龙头可买性降档：84分龙头准一字 → 84×0.7+12 = 71，排在打板票之后
    board2 = [mk("600110", "难丁", 84, vr=0.65, lb=2,
                 note="题材:X │ 首板:实体 │ 二板:准一字")]
    body2 = "\n".join(rpt._watchlist_lines(board2, slam, watch))
    assert "71分" in body2
    assert body2.find("600200") < body2.find("600110"), "可执行的打板票应排在买不到的龙头前"
    # 共振加分：龙头同时命中打板画像 → max(86×0.7, 56)+4+30 = 94
    lines3 = rpt._watchlist_lines(board, [dict(slam[0], code="600100", vr=0.65)],
                                  [])
    body3 = "\n".join(lines3)
    assert "94分" in body3 and "龙头·打板" in body3
    print("PASS watchlist unified score")


def test_ziyang_xgb_missing_falls_back_to_logistic():
    """xgboost 不可用时紫阳必须回落 logistic（2026-12-01 修复）。

    此前 _fit_xgb 内 `import xgboost` 无保护，MODEL_KIND=xgb 下 train() 直接抛
    ModuleNotFoundError → ensure_model 抛 RuntimeError「模型不可用」→ 整条紫阳
    预判链失效（实测）。vane/model.py 有同款 try/except 兜底回落 logreg，紫阳没有。
    """
    from ziyang import scorer as ZS

    X = np.random.default_rng(7).normal(size=(40, len(ZS.LOGIT_FEATS)))
    y = (np.arange(40) % 4 == 0).astype(float)
    meta = {"trained_at": "2026-12-01 00:00:00"}
    real_fit_xgb = ZS._fit_xgb

    def _no_xgb(_X, _y):
        raise ModuleNotFoundError("No module named 'xgboost'")

    ZS._fit_xgb = _no_xgb
    try:
        out = ZS._fit_model(X, y, meta)
    finally:
        ZS._fit_xgb = real_fit_xgb
    assert meta.get("ok"), meta
    assert meta.get("kind") != "xgb", meta
    assert meta.get("coef") and meta.get("intercept") is not None, meta
    assert "ModuleNotFoundError" in (meta.get("xgb_error") or ""), meta
    assert out["booster"] is None and out["iso"] is None
    print("PASS ziyang xgb missing falls back to logistic")


def test_vane_booster_cache_invalidated_on_replace():
    """重训后读 prev 不得返回旧缓存（2026-12-01 修复）。

    _BOOTER_CACHE 此前只按 path 键；model_xgb.prev.json 会被 train() 的
    os.replace 覆盖（重训时把现役 booster 归档成 prev）→ 缓存里留着上一代
    booster → 同一进程内「先读 prev、再重训」时，新旧对照用的就是过期 booster
    打分。修复：缓存键带文件指纹（mtime_ns + size + inode），文件被替换即失效；
    归档/读取处另加显式 pop。

    （2026-12-02 复审 B-15：本 docstring 原写「mtime_ns + size」，与实现不符
    ——vane/model._artifact_fingerprint 取的是 (st_mtime_ns, st_size, st_ino)
    三元组，多一个 inode 是为了区分「同大小、同 mtime 的替换」。）

    用假 xgboost 模块驱动（不打真实依赖）：被缓存的「booster」= 文件内容。
    """
    import tempfile
    import types

    import vane.model as VM

    class _FakeBooster:
        def __init__(self):
            self.tag = None

        def load_model(self, path):
            with open(path, encoding="utf-8") as f:
                self.tag = f.read()

    fake = types.ModuleType("xgboost")
    fake.Booster = _FakeBooster
    saved_mod = sys.modules.get("xgboost")
    sys.modules["xgboost"] = fake
    tmp = tempfile.mkdtemp()
    try:
        path = os.path.join(tmp, "model_xgb.json")
        prev = os.path.join(tmp, "model_xgb.prev.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write("gen1")
        with open(prev, "w", encoding="utf-8") as f:
            f.write("gen0")
        VM._BOOTER_CACHE.clear()
        b0 = VM._load_booster(prev)
        assert b0.tag == "gen0"
        assert VM._load_booster(prev) is b0            # 未变 → 命中缓存
        # 重训：现役件被归档覆盖 prev 路径（train() 的 os.replace）
        with open(path, "w", encoding="utf-8") as f:
            f.write("gen1")
        os.replace(path, prev)
        b1 = VM._load_booster(prev)
        assert b1 is not b0, "归档件被覆盖后仍返回旧 booster（缓存未失效）"
        assert b1.tag == "gen1", b1.tag
        # 现役路径同样：内容换了必须重新加载
        with open(path, "w", encoding="utf-8") as f:
            f.write("gen2")
        b2 = VM._load_booster(path)
        assert b2.tag == "gen2" and b2 is not b1
    finally:
        VM._BOOTER_CACHE.clear()
        if saved_mod is None:
            sys.modules.pop("xgboost", None)
        else:
            sys.modules["xgboost"] = saved_mod
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS vane booster cache invalidated on replace")


def test_ziyang_progress():
    """紫阳模块进度条：百分比两位小数、空任务零输出、非 tty 每 25 步一行。

    背景：2026-09-17 用户被「[画像] 日K 150/168 假死」卡住后设立——所有
    慢循环必须全程可见，末行定格 100.00% + 用时。
    """
    import io as _io

    import ziyang.progress as zp

    # 两位小数（四舍五入方向随 Python round-half-even 由格式化决定，此处锁行为）
    pg = zp.Progress("测试", 168)
    pg._tty = False
    assert pg._line(150).split()[-1] == "89.29%", pg._line(150)
    assert pg._line(1).split()[-1] == "0.60%", pg._line(1)
    assert pg._line(168).split()[-1] == "100.00%", pg._line(168)
    pg7 = zp.Progress("七分之一", 7)
    pg7._tty = False
    assert pg7._line(1).split()[-1] == "14.29%", pg7._line(1)
    assert pg7._line(3).split()[-1] == "42.86%", pg7._line(3)

    class _Cap:                                   # 捕获 stdout 的假非 tty 流
        def __init__(self):
            self.buf = _io.StringIO()
        def isatty(self):
            return False
        def write(self, s):
            return self.buf.write(s)
        def flush(self):
            pass

    real, cap = sys.stdout, _Cap()
    sys.stdout = cap
    try:
        # 空任务零输出
        p0 = zp.Progress("空", 0)
        for i in range(3):
            p0.update(i)
        assert p0.done() >= 0
        assert cap.buf.getvalue() == "", cap.buf.getvalue()
        # 非 tty：50 步只打 25/50 中间行 + done 收尾行（末步不重复打）
        p1 = zp.Progress("批", 50)
        for i in range(1, 51):
            p1.update(i, extra="600000")
        p1.done()
        lines = [l for l in cap.buf.getvalue().splitlines() if l.strip()]
    finally:
        sys.stdout = real
    assert len(lines) == 2, lines
    assert "25/50" in lines[0] and "50.00%" in lines[0], lines
    assert "100.00%" in lines[1] and "（" in lines[1], lines
    print("PASS ziyang progress bar")


def test_ziyang_bars_batch():
    """紫阳日K批量并发拉取：空批零输出；缓存命中时线程池路径零网络、不改数据。

    性能改造（2026-09-17）的回归守卫：批量段只做网络加速，逐只口径与
    get_bars 串行版一致（增量拼接+复权锚校验在 get_bars 内部不变）。
    """
    import io as _io

    import pandas as pd

    import ziyang.seatdata as zs

    def _bars(n=40):
        days = [dt.date(2026, 8, 1) + dt.timedelta(days=i) for i in range(n)]
        return pd.DataFrame({
            "date": [d.isoformat() for d in days],
            "open": [10.0] * n, "close": [10.0] * n, "high": [10.0] * n,
            "low": [10.0] * n, "volume": [100.0] * n, "amount": [1e6] * n,
            "pct": [0.0] * n, "turnover": [1.0] * n})

    class _Cap:
        def __init__(self):
            self.buf = _io.StringIO()
        def isatty(self):
            return False
        def write(self, s):
            return self.buf.write(s)
        def flush(self):
            pass

    real, cap = sys.stdout, _Cap()
    sys.stdout = cap
    try:
        zs.fetch_bars_batch({}, {}, tag="空批")          # 空批：零输出零线程
        cache = {"600000": _bars()}
        before = cache["600000"].copy()
        # end=末根日期 → get_bars 走缓存快速路径（trim），线程池全程零网络
        zs.fetch_bars_batch(cache, {"600000": dt.date(2026, 9, 9)}, tag="批")
        out = cap.buf.getvalue()
    finally:
        sys.stdout = real
    assert "空批" not in out, out                        # 空批零输出
    lines = [l for l in out.splitlines() if l.strip()]
    assert lines and "100.00%" in lines[-1], lines       # 批次完成有定格行
    assert len(cache["600000"]) == len(before)           # 命中缓存不改数据
    # 记忆化：返回拷贝，调用方改返回值不污染记忆
    m1 = zs.archive_industry_map()
    n1 = len(m1)
    m1["000000"] = "被污染"
    m2 = zs.archive_industry_map()
    assert "000000" not in m2 and len(m2) == n1
    zs._IND_MAP_MEMO = None                             # 复位，不泄漏给后续测试
    print("PASS ziyang bars batch")


def test_ziyang_bars_batch_retry():
    """批量拉取失败救回（2026-09-17 二轮迭代）：空手而归的码批末串行重试一轮，
    瞬时失败救回、持续失败记账可见（「失败 N（重试救回 M）」）。零网络。"""
    import io as _io

    import ziyang.seatdata as zs

    calls, cache = {}, {}
    real_get = zs.get_bars
    real_ready = zs._bs_ready

    def fake_get(c, code, end, min_bars=30, sleep=None):
        calls[code] = calls.get(code, 0) + 1
        if code == "600003" or (code == "600002" and calls[code] == 1):
            return None                        # 600003 持续失败；600002 首次瞬时失败
        c[code] = "OK"
        return c[code]

    class _Cap:
        def __init__(self):
            self.buf = _io.StringIO()
        def isatty(self):
            return False
        def write(self, s):
            return self.buf.write(s)
        def flush(self):
            pass

    real_out, cap = sys.stdout, _Cap()
    zs.get_bars = fake_get
    zs._bs_ready = lambda end, now=None: False     # 钉死线程池路径（重试语义所在）
    sys.stdout = cap
    try:
        end = dt.date(2026, 9, 17)
        zs.fetch_bars_batch(cache, {"600001": end, "600002": end, "600003": end},
                            tag="批", workers=2)
        out = cap.buf.getvalue()
    finally:
        sys.stdout = real_out
        zs.get_bars = real_get
        zs._bs_ready = real_ready
    assert calls["600002"] == 2, calls          # 瞬时失败被重试
    assert calls["600003"] == 2, calls          # 持续失败也重试过一轮
    assert cache.get("600002") == "OK"          # 救回
    assert cache.get("600003") is None          # 仍空手 → 走中性桶
    assert "救回 1" in out and "失败 1 只" in out, out
    print("PASS ziyang bars batch retry")


def test_ziyang_snapshot_fresh():
    """新鲜度探测 v2（比涨幅，2026-09-17）：复权基准无关 + 跨零点保护不回退。

    回归背景：v1 比绝对收盘价，快照(未复权) vs 日K(前复权)在除权股上必假阴性，
    且随缓存最后写入源翻转（实测同晚间宇宙 477↔610 抖动）。
    """
    import pandas as pd

    import ziyang.screen as zscr

    day = dt.date(2026, 9, 17)

    def bars(closes):
        n = len(closes)
        base = day - dt.timedelta(days=n - 1)
        return pd.DataFrame({"date": [(base + dt.timedelta(days=i)).isoformat()
                                      for i in range(n)],
                             "close": closes})

    closes = [10.0] * 30
    closes[-1] = 10.5                                  # 昨收10 → 今日 +5.0%
    cache = {c: bars(list(closes)) for c in ("000001", "600519", "601318")}

    def snap(pcts, closes_=(10.5,) * 3):
        return pd.DataFrame({"code": ["000001", "600519", "601318"],
                             "close": list(closes_), "pct": list(pcts)})

    # 1) 涨幅一致 → 新鲜
    assert zscr.snapshot_is_fresh(snap((5.0, 5.0, 5.0)), cache, day) is True
    # 2) 跨零点：快照滚动为次日盘前（涨幅归零）→ 不新鲜（保护不回退）
    assert zscr.snapshot_is_fresh(snap((0.0, 0.0, 0.0)), cache, day) is False
    # 3) 除权回归例：快照未复权价比日K前复权高 20%，但涨幅一致 → 仍新鲜
    #    （v1 口径此例判 False，导致强势通道被误关）
    assert zscr.snapshot_is_fresh(snap((5.0, 5.0, 5.0), (12.6, 12.6, 12.6)),
                                  cache, day) is True
    # 4) 容差边界：|差|≤0.5 个百分点算一致；3 只中 2 只一致才判新鲜
    assert zscr.snapshot_is_fresh(snap((5.2, 5.4, 5.4)), cache, day) is True
    assert zscr.snapshot_is_fresh(snap((5.2, 5.6, 0.0)), cache, day) is False
    print("PASS ziyang snapshot fresh")


def test_ziyang_baostock_layer():
    """baostock 盘后主力源（2026-09-18）：入库时间门槛 + 行转换量纲契约。"""
    import pandas as pd

    import ziyang.seatdata as zs

    # 入库门槛：end 日 17:35 起视为可用；此前 baostock 无当日K，不得入链
    assert zs._bs_ready("20260917", dt.datetime(2026, 9, 17, 17, 35)) is True
    assert zs._bs_ready("20260917", dt.datetime(2026, 9, 17, 17, 34)) is False
    assert zs._bs_ready("20260917", dt.datetime(2026, 9, 18, 9, 0)) is True   # 次日亦可用
    assert zs._bs_ready("20260918", dt.datetime(2026, 9, 18, 9, 0)) is False  # 当日未入库

    # 行转换：volume 股→手；停牌 turn 空串→None；close 缺失行丢弃
    rows = [
        ["2026-09-17", "10.0", "10.5", "9.9", "10.4", "1755380", "2217338282.75", "0.71"],
        ["2026-09-10", "10.0", "10.0", "10.0", "10.0", "0", "", ""],          # 停牌日
        ["2026-09-09", "", "", "", "", "", "", ""],                            # 无效行
    ]
    df = zs._bs_rows_to_df(rows)
    assert len(df) == 2, df
    r = df.iloc[0]
    assert r["date"] == "2026-09-17" and abs(r["volume"] - 17553.80) < 0.01   # 股→手
    assert r["turnover"] == 0.71 and r["pct"] is None
    susp = df.iloc[1]
    assert pd.isna(susp["turnover"]) and susp["volume"] == 0.0
    print("PASS ziyang baostock layer")


def test_ziyang_judgement_baseline_recall():
    """预注册判读：基线（T日主板封板股·席位次日净买率）与召回的机械计算。

    只建裁判席不碰打分口径（config 台账纪律段预注册的指标）。合成数据零网络。
    """
    import tempfile

    import ziyang.config as zc
    import ziyang.ledger as zl

    day, vday = dt.date(2026, 9, 16), dt.date(2026, 9, 17)
    tmp = tempfile.mkdtemp()
    old = {k: getattr(zc, k) for k in
           ("LEDGER_CSV", "SEAT_TRADES_CSV", "ARCHIVE_DIR")}
    try:
        zc.LEDGER_CSV = os.path.join(tmp, "ledger.csv")
        zc.SEAT_TRADES_CSV = os.path.join(tmp, "seat.csv")
        # 归档：T 日主板封板 600100/000100，炸板 600200（不计），创业板封板 300999（不计）
        # 2026-12-02 复审 B-4：归档路径改为 ziyang.config.ARCHIVE_DIR（随 --out 走），
        # 不再是 <ROOT>/out/archive 的硬编码拼接 → 隔离点同步改到 ARCHIVE_DIR。
        arc = os.path.join(tmp, "out", "archive")
        zc.ARCHIVE_DIR = arc
        os.makedirs(arc, exist_ok=True)
        pd.DataFrame({"code": ["600100", "000100", "600200", "300999"],
                      "zt_status": ["封板", "封板", "炸板", "封板"]}).to_csv(
            os.path.join(arc, "signals_20260916.csv"), index=False, encoding="utf-8-sig")
        # 席位次日：买 600100（基线命中+召回命中）与 600300（非封板，仅召回分母）
        pd.DataFrame({"交易日期": [vday] * 2, "股票代码": ["600100", "600300"],
                      "股票名称": ["甲", "乙"], "涨跌幅": [10.0, 3.0],
                      "买入金额": [1e8, 1e8], "卖出金额": [0.0, 0.0],
                      "上榜原因": ["x", "x"]}).to_csv(
            zc.SEAT_TRADES_CSV, index=False, encoding="utf-8-sig")
        # 台账：T 日已核验两条，600100 在册
        with open(zc.LEDGER_CSV, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=zl.LEDGER_COLS)
            w.writeheader()
            w.writerow({"predict_date": day.isoformat(), "code": "600100", "name": "甲",
                        "status": "verified", "verify_date": vday.isoformat(),
                        "seat_bought": "Y", "outcome": "ignited", "rank": "1"})
            w.writerow({"predict_date": day.isoformat(), "code": "600900", "name": "丙",
                        "status": "verified", "verify_date": vday.isoformat(),
                        "seat_bought": "N", "outcome": "miss", "rank": "2"})
        jr = zl.baseline_and_recall()
        assert jr["n_days"] == 1, jr
        assert jr["baseline"]["n"] == 2 and jr["baseline"]["hit"] == 1, jr
        assert jr["baseline"]["pct"] == 50.0
        assert jr["recall"]["n"] == 2 and jr["recall"]["caught"] == 1, jr
        assert jr["recall"]["pct"] == 50.0
        assert jr["by_day"][0]["sealed_n"] == 2 and jr["by_day"][0]["ignited"] == 1
        # 席位明细缺文件 → None（报告层跳过，不触网）
        os.remove(zc.SEAT_TRADES_CSV)
        assert zl.baseline_and_recall() is None
    finally:
        for k, v in old.items():
            setattr(zc, k, v)
    print("PASS ziyang judgement baseline/recall")


def test_ziyang_snap_reuse_and_calendar():
    """快照当日复用窗口 + 交易日历口径（纯函数真值表，零网络）。"""
    import ziyang.seatdata as zs

    anchor = dt.date(2026, 9, 17)
    mk = dt.datetime
    # 复用：当日 22:00 拉取、23:00 重跑（同晚间）；00:30 跨零点重跑仍在窗口
    assert zs._snap_reusable(mk(2026, 9, 17, 22, 0), mk(2026, 9, 17, 23, 0), anchor) is True
    assert zs._snap_reusable(mk(2026, 9, 17, 22, 0), mk(2026, 9, 18, 0, 30), anchor) is True
    # 不复用：盘前 14:00 拉的（盘中数据）；次晨 09:15 后（开盘/已滚动）；跨锚日
    assert zs._snap_reusable(mk(2026, 9, 17, 14, 0), mk(2026, 9, 17, 22, 0), anchor) is False
    assert zs._snap_reusable(mk(2026, 9, 17, 22, 0), mk(2026, 9, 18, 10, 0), anchor) is False
    assert zs._snap_reusable(mk(2026, 9, 18, 22, 0), mk(2026, 9, 18, 23, 0), anchor) is False

    # 日历：周五盘后=周五；周六/周日→周五；周五盘中→周四；长假连跨
    cal = {d.isoformat(): d.weekday() < 5
           for d in [dt.date(2026, 9, i) for i in range(7, 20)]}
    cal[dt.date(2026, 9, 10).isoformat()] = False          # 中秋休市日
    fri, sat, sun, thu = (dt.date(2026, 9, d) for d in (11, 12, 13, 10))
    assert zs._last_trade_from_cal(cal, fri, dt.time(16, 0)) == fri
    assert zs._last_trade_from_cal(cal, sat, dt.time(10, 0)) == fri
    assert zs._last_trade_from_cal(cal, sun, dt.time(10, 0)) == fri
    assert zs._last_trade_from_cal(cal, fri, dt.time(10, 0)) == dt.date(2026, 9, 9)  # 周五盘中越过休市周四
    assert zs._last_trade_from_cal(cal, dt.date(2026, 9, 11), dt.time(10, 0)).isoformat() == "2026-09-09"
    print("PASS ziyang snapshot reuse & calendar")


def test_vane_streak():
    """风向标：本轮板数回溯口径（连板/断板/久远断档重置/MAX_GAP 边界）。"""
    import vane.engine as VE
    # 10 个连续交易日坐标（周一 11-02 起，跳过周末）
    cal = [d.isoformat() for d in
           [dt.date(2026, 11, x) for x in range(2, 7)]          # 11-02 ~ 11-06
           + [dt.date(2026, 11, x) for x in range(9, 14)]]      # 11-09 ~ 11-13
    t = cal[-1]                                                  # 复盘日 11-13
    G = 3                                                        # MAX_GAP 口径
    # 4 连板：D7~D10
    st = VE.streak([cal[6], cal[7], cal[8], cal[9]], t, cal, G)
    assert (st["B"], st["span"], st["breaks"]) == (4, 4, 0)
    # 5天4板断1：D6,D7,D8 + D10（D8→D10 隔1个交易日）
    st = VE.streak([cal[5], cal[6], cal[7], cal[9]], t, cal, G)
    assert (st["B"], st["span"], st["breaks"]) == (4, 5, 1)
    # 断 3 个交易日仍是同一轮（MAX_GAP=3 边界）：D6 + D10
    st = VE.streak([cal[5], cal[9]], t, cal, G)
    assert (st["B"], st["span"], st["breaks"]) == (2, 5, 1)
    # 久远断档重置：D1,D2 与今日隔 7 个交易日 → 本轮只有今日 1 板
    st = VE.streak([cal[0], cal[1], cal[9]], t, cal, G)
    assert (st["B"], st["span"], st["breaks"]) == (1, 1, 0)
    # 断而不散：隔日板 D1,3,5,7,9,10 → 10天6板断4
    st = VE.streak([cal[i] for i in (0, 2, 4, 6, 8, 9)], t, cal, G)
    assert (st["B"], st["span"], st["breaks"]) == (6, 10, 4)
    # 今日未封板无从谈晋级
    assert VE.streak([cal[8]], t, cal, G) is None
    # 标签口径
    assert VE.label({"span": 5, "B": 4, "breaks": 1}) == "5天4板断1"
    assert VE.label({"span": 4, "B": 4, "breaks": 0}) == "4天4板"
    print("PASS vane streak")


def test_vane_ranking():
    """风向标排序：板高 > 断板少 > 跨度紧凑 > 封成比；B∉{4,5} 不入围。"""
    import vane.engine as VE
    rows = [
        {"code": "600002", "B": 4, "span": 4, "breaks": 0, "seal_ratio": 2.0, "fbt": "0930"},   # 4连板
        {"code": "600003", "B": 5, "span": 6, "breaks": 1, "seal_ratio": 1.5, "fbt": "1000"},   # 6天5板断1
        {"code": "600004", "B": 5, "span": 5, "breaks": 0, "seal_ratio": 0.5, "fbt": "1400"},   # 5连板（封成比最差）
        {"code": "600005", "B": 4, "span": 8, "breaks": 2, "seal_ratio": 3.0, "fbt": "0925"},   # 8天4板断2
        {"code": "600006", "B": 6, "span": 6, "breaks": 0, "seal_ratio": 9.0, "fbt": "0930"},   # 6板：不占名额
        {"code": "600007", "B": 3, "span": 3, "breaks": 0, "seal_ratio": 9.0, "fbt": "0930"},   # 3板：不入围
        {"code": "600008", "B": 4, "span": 5, "breaks": 0, "seal_ratio": 0.1, "fbt": "1455"},   # 同板同断比 span 的对照
        {"code": "600009", "B": 5, "span": 6, "breaks": 1, "seal_ratio": None, "fbt": "1000"},  # 封成比缺失 → 垫底
    ]
    picks, bench = VE.select(rows, top_n=3, board_range=(4, 5))
    # 期望序：5连板 > 6天5板断1(有封成比) > 6天5板断1(封成比None垫底) > 4连板 > …
    assert [r["code"] for r in picks] == ["600004", "600003", "600009"]
    assert [r["code"] for r in bench] == ["600002", "600008", "600005"]
    # 6板与3板既不占名额也不进落选
    assert {r["code"] for r in picks + bench} == {"600002", "600003", "600004",
                                                  "600005", "600008", "600009"}
    picks2, _ = VE.select(rows, top_n=2, board_range=(4, 5))
    assert [r["code"] for r in picks2] == ["600004", "600003"]
    print("PASS vane ranking")


@_network
@_tmp_turnover_dir
def test_vane_scan_pipeline():
    """风向标编排：池数据 → 筛选（主板/ST 过滤、名额、梯队、不足3只场景）。
    在真实消费模块 vane.screen 上打补丁，池行用东财 dict 原始格式喂真 parse_pool。

    注意：断板日的换手率要经 vane.turnover.daily_turnover 向在线两源补取，
    所以这条用例实际会打东财/新浪——WSD_OFFLINE=1 时跳过（见 tests/conftest.py）。
    """
    import vane.screen as VS
    dates = ([dt.date(2026, 11, x) for x in range(2, 7)]        # 11-02 ~ 11-06
             + [dt.date(2026, 11, x) for x in range(9, 14)])    # 11-09 ~ 11-13
    iso = [d.isoformat() for d in dates]                        # 10 个交易日

    def raw(code, name, lb=1):
        return {"c": code, "n": name, "p": 12340, "zdp": 9.97, "amount": 8e7,
                "hs": 500.0, "lbc": lb, "fbt": 93100, "fund": 1.6e8,
                "hybk": "测试业", "ltsz": 5e9}

    # 板链设计（按 iso 索引）：
    #   甲一 [4,5,6,8,9]  → B5 span6 breaks1「6天5板断1」（晋6组第1）
    #   乙二 [6,7,8,9]    → B4 span4 breaks0「4天4板」（晋5组第1）
    #   丁四 [0,2,4,6,8,9]→ B6 span10 breaks4（更高标：不占名额，只进梯队）
    #   庚七 [0,1,2,3]    → 今日断板 → 无从谈晋级，整体跳过
    #   ST戊/己创(300开头)→ 主板与 ST 口径剔除
    pools = {
        iso[0]: [raw("600004", "丁四"), raw("600007", "庚七")],
        iso[1]: [raw("600007", "庚七", 2)],
        iso[2]: [raw("600004", "丁四", 2), raw("600007", "庚七", 3)],
        iso[3]: [raw("600007", "庚七", 4)],
        iso[4]: [raw("600001", "甲一"), raw("600003", "丙三"), raw("600004", "丁四", 3)],
        iso[5]: [raw("600001", "甲一", 2), raw("600003", "丙三", 2)],
        iso[6]: [raw("600001", "甲一", 3), raw("600002", "乙二"),
                 raw("600003", "丙三", 3), raw("600004", "丁四", 4)],
        iso[7]: [raw("600002", "乙二", 2)],
        iso[8]: [raw("600001", "甲一", 4), raw("600002", "乙二", 3),
                 raw("600004", "丁四", 6)],
        iso[9]: [raw("600001", "甲一", 2), raw("600002", "乙二", 4),
                 raw("600004", "丁四", 2), raw("600005", "ST戊"),
                 raw("300006", "己创", 4)],
    }
    orig = (VS.pool_raw, VS.trade_calendar)
    pools_ymd = {k.replace("-", ""): v for k, v in pools.items()}   # 键转 YYYYMMDD
    VS.trade_calendar = lambda: dates
    VS.pool_raw = lambda kind, d: (pools_ymd.get(d) if kind == "zt" else [])
    try:
        res = VS.scan(dt.date(2026, 11, 13))
        assert "error" not in res, res.get("error")
        picks = res["picks"]
        # 甲一5板组第1、乙二4板组第2；丁四B=6不占名额、庚七今日断板 → 名额不足3如实少列
        assert [p["code"] for p in picks] == ["600001", "600002"]
        assert picks[0]["group"] == "5to6" and picks[0]["label"] == "6天5板断1"
        assert picks[1]["group"] == "4to5" and picks[1]["label"] == "4天4板"
        assert picks[0]["rank"] == 1 and picks[1]["rank"] == 2
        assert res["bench"] == []
        assert res["ladder"] == {6: 1, 5: 1, 4: 1}
        assert res["miss_days"] == []                # 全窗口池数据齐备
        assert res["window"] == 10                   # 日历只有 10 日 → 全量用上
        assert res["n_today_mb_zt"] == 3             # 甲一/乙二/丁四（戊/己被剔）
        assert picks[0]["seal_ratio"] == 2.0         # 池 fund/amount 正常换算
    finally:
        VS.pool_raw, VS.trade_calendar = orig
    print("PASS vane scan pipeline")


def test_vane_report_guard():
    """风向标报告守卫：error 结果只返回文本不落盘（保住上次好报告）；
    缺失字段（seal_ratio/ltsz/fbt=None）安全渲染为 —。"""
    import tempfile
    from pathlib import Path as _P
    import vane.config as VC
    from vane import report as VR
    tmp = tempfile.mkdtemp()
    orig = (VC.DATA_DIR, VC.REPORT_TXT, VC.LEDGER_CSV)
    VC.DATA_DIR = tmp
    VC.REPORT_TXT = str(_P(tmp) / "report_latest.txt")
    VC.LEDGER_CSV = str(_P(tmp) / "ledger.csv")     # 不存在 → summary n=0（无台账节）
    try:
        good = {"trade_date": "2026-11-18",
                "picks": [{"rank": 1, "code": "600001", "name": "甲一",
                           "B": 5, "span": 6, "breaks": 1, "label": "6天5板断1",
                           "round_dates": ["2026-11-11", "2026-11-13"],
                           "seal_ratio": None, "fbt": "", "ltsz": None}],
                "bench": [], "ladder": {5: 1}, "miss_days": []}
        txt = VR.render(good)
        assert _P(VC.REPORT_TXT).exists()
        assert "封成比— · —封" in txt and "11-11→11-13" in txt
        # error 结果不覆盖已落盘的好报告
        before = _P(VC.REPORT_TXT).read_text(encoding="utf-8")
        assert "boom" in VR.render({"error": "boom"})
        assert _P(VC.REPORT_TXT).read_text(encoding="utf-8") == before
    finally:
        VC.DATA_DIR, VC.REPORT_TXT, VC.LEDGER_CSV = orig
    print("PASS vane report guard")


def test_vane_section():
    """风向标主报告开头区块（用户约定：单独列出、放报告开头、显眼展示）：
    有票/无候选/未跑三态 + 星级/板链/模型行 + 缺失字段安全渲染 + 版面守卫。"""
    from unittest import mock

    import termstyle as _ts
    import vane
    import vane.ledger as LG
    D = dt.date(2026, 11, 18)
    rows = [
        {"rank": "1", "code": "002148", "name": "北纬科技", "label": "6天5板断1",
         "B": "5", "seal_ratio": "0.04", "fbt": "0930", "industry": "通信服务",
         "score100": "80.0", "model_score": "-1.2", "shadow_rank": "2",
         "round_dates": "2026-11-11|2026-11-13"},
        {"rank": "2", "code": "002685", "name": "华东重机", "label": "4天4板",
         "B": "4", "seal_ratio": "", "fbt": "", "industry": "",
         "score100": "", "model_score": "", "shadow_rank": "1",
         "round_dates": ""},
    ]
    with mock.patch.object(LG, "rows_for", return_value=rows), \
         mock.patch.object(LG, "summary", return_value={"n": 5, "promoted": 2}):
        block = vane.section_lines(D)
    joined = _ts.strip_ansi("\n".join(block))
    # 去 ANSI 后比对：termstyle 的开关取自 sys.stdout.isatty()，Git Bash 的
    # /dev/null 对原生 Windows Python 报 isatty()=True → 区块标题带 ANSI 码，
    # 字面量比对会假失败（脚本入口曾因此退出 1）。断言语义不变。
    assert (_ts.strip_ansi(block[0]).startswith("▎情绪风向标")
            and _ts.strip_ansi(block[-1]) == "")
    assert "★★★" in joined and "#1 002148" in joined          # 星级=score100 分档
    assert "6天5板断1(晋6)" in joined and "模型分-1.20" in joined
    assert "封成比0.04 · 09:30封" in joined and "通信服务" in joined
    assert "板链 11-11→11-13" in joined                        # 竖线链还原箭头链
    assert "封成比— · —封" in joined                           # 缺失安全渲染
    assert "影子#1" in joined
    assert "台账:晋级 2/5" in joined and "python -m vane report" in joined
    with mock.patch.object(LG, "rows_for", return_value=[]), \
         mock.patch.object(LG, "summary", return_value={"n": 0}), \
         mock.patch.object(LG, "scanned_on",
                           return_value={"date": D.isoformat()}):
        empty_block = _ts.strip_ansi("\n".join(vane.section_lines(D)))
    assert "如实空缺" in empty_block
    with mock.patch.object(LG, "rows_for", return_value=[]), \
         mock.patch.object(LG, "scanned_on", return_value=None):
        assert vane.section_lines(D) == []                     # 未跑整节省略
    wide = [l for l in empty_block.splitlines()
            if _ts.disp_width(l) > 100]
    assert not wide, wide                                      # 版面守卫
    # 集成：主报告中 vane 区块位于报告开头（表头框之后、决策摘要之前）
    with mock.patch.object(LG, "rows_for", return_value=rows), \
         mock.patch.object(LG, "summary",
                           return_value={"n": 5, "promoted": 2,
                                         "promote_rate": 40.0}), \
         mock.patch.object(LG, "scanned_on",
                           return_value={"date": D.isoformat()}):
        tmp = "out_vane_section_test"
        txt, _, _ = rpt.write_report([], [], [], D, tmp, signal_only=True,
                                     ctx={"cycle_stage": "发酵"})
        body = _ts.strip_ansi(open(txt, encoding="utf-8").read())
        import shutil as _sh
        _sh.rmtree(tmp, ignore_errors=True)
    i_vane = body.index("▎情绪风向标")
    i_sum = body.index("▎明日决策摘要")
    i_watch = body.index("▎明日关注清单")
    i_speed = body.index("▎市场情绪速览")
    assert body.rindex("╚") < i_vane < i_sum < i_watch < i_speed  # 开头+顺序
    wide = [l for l in body.splitlines() if _ts.disp_width(l) > 100]
    assert not wide, wide                                      # 整份版面守卫
    print("PASS vane section")


def _vane_model_env(monkey):
    """模型测试公共夹具：合成池窗口 + config 路径重定向 tmp。

    返回 (VM, VC, tmp, dates, orig, saved)。池设计：
      甲一 600001 板链 idx[4,5,6,8,9] → 6天5板断1
      乙二 600002 板链 idx[6,7,8,9]   → 4连板
      丁四 600004 板链 idx[0,2,4,6,8] → 9天5板断4（隔日板）
      庚七 600007 板链 idx[0,1,2]     → 3连板后消失
    """
    import tempfile
    import vane.config as VC
    import vane.model as VM
    import vane.screen as VS
    tmp = tempfile.mkdtemp()
    dates = ([dt.date(2026, 11, x) for x in range(2, 7)]
             + [dt.date(2026, 11, x) for x in range(9, 14)])   # 10 个交易日
    iso = [d.isoformat() for d in dates]

    def raw(code, name, lb=1, amt=8e7):
        return {"c": code, "n": name, "p": 12340, "zdp": 9.97, "amount": amt,
                "hs": 500.0, "lbc": lb, "fbt": 93100, "fund": 1.6e8,
                "hybk": "测试业", "ltsz": 5e9}

    pools = {
        iso[0]: [raw("600004", "丁四"), raw("600007", "庚七")],
        iso[1]: [raw("600007", "庚七", 2)],
        iso[2]: [raw("600004", "丁四", 2), raw("600007", "庚七", 3)],
        iso[3]: [raw("600008", "辛八")],                 # 孤立首板（B=1 被滤）
        iso[4]: [raw("600001", "甲一"), raw("600004", "丁四", 3)],
        iso[5]: [raw("600001", "甲一", 2), raw("600002", "乙二")],
        iso[6]: [raw("600001", "甲一", 3), raw("600002", "乙二", 2),
                 raw("600004", "丁四", 4)],
        iso[7]: [raw("600002", "乙二", 3)],
        iso[8]: [raw("600001", "甲一", 4), raw("600002", "乙二", 4),
                 raw("600004", "丁四", 5)],
        iso[9]: [raw("600001", "甲一", 2), raw("600002", "乙二", 5)],
    }
    orig = (VM.pool_raw, VM.parse_pool, VM._window_days,
            VS.pool_raw, VS.parse_pool, VS.trade_calendar)
    pools_ymd = {k.replace("-", ""): v for k, v in pools.items()}
    VM.pool_raw = lambda kind, d: (pools_ymd.get(d) if kind == "zt" else [])
    VM.parse_pool = data_source.parse_pool
    VM._window_days = lambda td, w=VC.WINDOW: (dates, True)
    VS.pool_raw = VM.pool_raw
    VS.parse_pool = VM.parse_pool
    VS.trade_calendar = lambda: dates
    saved = {k: getattr(VC, k) for k in
             ("DATA_DIR", "MODEL_DIR", "MODEL_JSON", "MODEL_LGR_JSON",
              "MODEL_XGB_JSON", "MODEL_PREV_JSON", "ISO_JSON",
              "RETRAIN_DIFF_JSON", "LEDGER_CSV", "SAMPLES_MIN_ROWS")}
    VC.DATA_DIR = tmp
    VC.MODEL_DIR = tmp
    VC.SAMPLES_MIN_ROWS = 8                      # 合成宇宙 12 行过样本门
    for k in ("MODEL_JSON", "MODEL_LGR_JSON", "MODEL_XGB_JSON",
              "MODEL_PREV_JSON", "ISO_JSON", "RETRAIN_DIFF_JSON",
              "LEDGER_CSV"):
        setattr(VC, k, os.path.join(tmp, k))
    return VM, VC, tmp, dates, orig, saved


def _vane_model_restore(VM, VC, orig, saved, tmp):
    import shutil
    import vane.screen as VS
    (VM.pool_raw, VM.parse_pool, VM._window_days,
     VS.pool_raw, VS.parse_pool, VS.trade_calendar) = orig
    for k, v in saved.items():
        setattr(VC, k, v)
    shutil.rmtree(tmp, ignore_errors=True)


def test_vane_model_samples():
    """三日模型样本构建：宇宙=B≥2 全体、标签=次日在池、双日纪律零泄漏。"""
    VM, VC, tmp, dates, orig, saved = _vane_model_env({})
    try:
        samples, days, miss = VM.build_samples(dt.date(2026, 11, 13))
        assert len(days) == 10 and miss == []
        assert all(s["y"] in (0, 1) for s in samples)
        assert all(s["date"] != "2026-11-13" for s in samples)  # 末日无标签
        m = {(s["code"], s["date"]): s["y"] for s in samples}
        assert m[("600001", "2026-11-10")] == 0        # 次日(11-11)断板
        assert m[("600001", "2026-11-09")] == 1        # 次日(11-10)晋级
        assert m[("600002", "2026-11-10")] == 1        # 乙二次日晋级
        bmap = {(s["code"], s["date"]): s["B"] for s in samples}
        assert bmap[("600001", "2026-11-12")] == 4     # 甲一 4板断1
        assert bmap[("600004", "2026-11-12")] == 5     # 丁四 5板断4
        assert ("600007", "2026-11-03") in m           # B=2 亦入宇宙
        assert ("600008", "2026-11-05") not in m       # 孤立首板 B=1 被滤
        rep = VM.samples_report(dt.date(2026, 11, 13))
        assert "样本" in rep and "基率" in rep
    finally:
        _vane_model_restore(VM, VC, orig, saved, tmp)
    print("PASS vane model samples")


def test_vane_model_train_score():
    """三日模型训练与评分：meta 字段/logreg 工件/主排与影子/缺模型回落。"""
    VM, VC, tmp, dates, orig, saved = _vane_model_env({})
    try:
        import vane.screen as VS
        # 断板日换手补取走在线源（东财/新浪日K）——本用例不联网：
        # 此前未标 @_network，pytest 下会真发请求（CI 的 WSD_OFFLINE=1 也不
        # 跳过它），并把取到的数写进换手库。池数据已被 _vane_model_env 打桩，
        # 这里只需把换手补取也打桩即可完全离线。
        _orig_turn = VS.daily_turnover
        VS.daily_turnover = lambda *a, **k: {}
        T_DAY = dt.date(2026, 11, 13)
        meta = VM.train(T_DAY)
        assert meta["ok"] and meta["kind"] == "logreg"
        assert meta["calibration"] == "platt" and meta["best_C"] == 0.5
        for k in ("version", "cutoff", "n_rows", "n_pos", "features",
                  "trained_at", "base_rate"):
            assert k in meta, k
        assert os.path.exists(VC.MODEL_JSON)
        assert os.path.exists(VC.MODEL_LGR_JSON)
        assert meta["cutoff"] == "2026-11-12"           # 窗口倒数第二日
        raw_p = np.array([0.1, 0.5, 0.9])
        platt = VM._iso_apply(raw_p, {"type": "platt", "coef": 1.2, "intercept": -0.3})
        assert np.all(np.diff(platt) > 0) and len(np.unique(platt)) == 3
        legacy_iso = VM._iso_apply(raw_p, {"x": [0.0, 1.0], "y": [0.2, 0.8]})
        assert np.allclose(legacy_iso, [0.26, 0.5, 0.74])  # 旧校准工件向后兼容
        meta2, note2 = VM.ensure_model(T_DAY)
        assert meta2["ok"] and "复用" in note2           # 三日门：当日训练复用
        built = VS.build_rows(T_DAY)
        rows = VM.apply_ranking(built["rows"], T_DAY, meta2)
        assert all(r.get("shadow_rank") for r in rows
                   if int(r["B"]) in VC.BOARD_RANGE)
        scored = [r for r in rows if r.get("model_score") is not None]
        assert scored, "模型分缺失"
        assert len({round(r["model_score"], 8) for r in scored}) > 1  # Platt 不再饱和同分
        order_key = VM.model_rank_key()
        picks, _ = VS.select(rows, top_n=VC.TOP_N,
                             board_range=VC.BOARD_RANGE, key=order_key)
        ss = [p["model_score"] for p in picks if p["model_score"] is not None]
        assert ss == sorted(ss, reverse=True)           # 主排确定性
        rows0 = VM.apply_ranking(built["rows"], T_DAY, None)
        assert all(r.get("model_score") is None for r in rows0)
        assert all(r.get("shadow_rank") for r in rows0
                   if int(r["B"]) in VC.BOARD_RANGE)    # 缺模型影子照登
    finally:
        VS.daily_turnover = _orig_turn
        _vane_model_restore(VM, VC, orig, saved, tmp)
    print("PASS vane model train/score")


def test_vane_model_ensure():
    """三日门判定：过期重训 / 坏件隔离自愈 / 重训失败同口径回退护栏。"""
    from pathlib import Path as _P
    VM, VC, tmp, dates, orig, saved = _vane_model_env({})
    try:
        T_DAY = dt.date(2026, 11, 13)
        meta = VM.train(T_DAY)
        # ① 过期：trained_at 改回窗口首日 → 距今 9 个交易日 ≥3 → 重训
        stale = dict(meta, trained_at="2026-11-02 10:00:00")
        _P(VC.MODEL_JSON).write_text(json.dumps(stale, ensure_ascii=False))
        meta2, note2 = VM.ensure_model(T_DAY)
        assert meta2["ok"] and "重训" in note2
        # ② 坏件自愈：伪造成 xgb+坏 booster → 可导入环境隔离 .corrupt 重训；
        #   xgboost 缺失环境（如本测试默认解释器）按设计跳过隔离，直接重训回落
        bad = dict(meta2, kind="xgb", trained_at="2026-11-13 09:00:00")
        _P(VC.MODEL_XGB_JSON).write_bytes(b"{L\x00\x00bad")
        _P(VC.MODEL_JSON).write_text(json.dumps(bad, ensure_ascii=False))
        meta3, note3 = VM.ensure_model(T_DAY)
        if VM._xgb_ready():
            assert os.path.exists(VC.MODEL_XGB_JSON + ".corrupt")
        assert meta3["kind"] == "logreg"
        # ③ 回退护栏：置过期 + 重训失败（样本门不过）→ 沿用同口径旧模型
        stale3 = dict(meta3, trained_at="2026-11-02 10:00:00")
        _P(VC.MODEL_JSON).write_text(json.dumps(stale3, ensure_ascii=False))
        orig_bs = VM.build_samples
        VM.build_samples = lambda *a, **k: ([], dates, [])
        try:
            meta4, note4 = VM.ensure_model(T_DAY)
            assert meta4["ok"] and "沿用旧模型" in note4
        finally:
            VM.build_samples = orig_bs
        # ④ 无模型且训练失败 → None（daily_sync 回落启发式）
        os.remove(VC.MODEL_JSON)
        VM.build_samples = lambda *a, **k: ([], dates, [])
        try:
            meta5, note5 = VM.ensure_model(T_DAY)
            assert meta5 is None and "启发式" in note5
        finally:
            VM.build_samples = orig_bs
    finally:
        _vane_model_restore(VM, VC, orig, saved, tmp)
    print("PASS vane model ensure")


def test_vane_zspace_guards_artifact_drift():
    """_zspace 必须对「工件口径不符」显式报错（2026-12-01 修复）。

    此前 meta["mu"] 缺失时 np.array(None, dtype=float) → 静默 nan（推理出 nan
    分数、排序全废且零留痕）；维度不符时靠广播凑出乱七八糟的形状。日志里
    分不清「缺依赖」与「口径漂移」，排查无从下手。
    """
    import vane.model as VM

    X = np.zeros((3, 4))
    ok_meta = {"mu": [0.0] * 4, "sd": [1.0] * 4}
    assert VM._zspace(X, ok_meta).shape == (3, 4)

    def _expect_drift(meta, X_=X):
        try:
            VM._zspace(X_, meta)
        except ValueError as e:
            assert "工件口径不符" in str(e), str(e)
            return
        raise AssertionError(f"工件口径不符未报错：{meta}")

    _expect_drift({"sd": [1.0] * 4})                  # 缺 mu
    _expect_drift({"mu": [0.0] * 4})                  # 缺 sd
    _expect_drift({"mu": None, "sd": [1.0] * 4})      # mu 为 None
    _expect_drift({"mu": [0.0] * 3, "sd": [1.0] * 4})  # mu/sd 长度不一致
    _expect_drift({"mu": [0.0] * 4, "sd": [1.0] * 5})
    _expect_drift(ok_meta, np.zeros((3, 5)))          # 特征维度与训练维度不符
    print("PASS vane zspace guards artifact drift")


def test_vane_refit_preserves_trained_at():
    """每日微调不得改写 trained_at（2026-12-01 修复）——否则三日门形同虚设。

    refit_today 的 docstring 承诺「refit 更新 refit_at 与工件，**不动
    trained_at**——三日重训节奏不被每日微调吞掉」。但 logreg 分支直接调
    train(today)，train() 把 trained_at 写成今天，再合并回旧 meta →
    三日门（_usable 按 trained_at 判「距上次重训几天」）每天都被推到今天
    → **三日重训永不触发**（实测：refit 前 2026-11-10，refit 后 2026-11-13；
    8 个连续交易日滑动窗口模拟确认从第 2 天起每天返回「三日门通过，复用现有
    模型」）。而 logreg 恰是 MODEL_KIND 的当前值。

    注：xgb 分支（warm-start）本就不动 trained_at，故只测 logreg 分支。
    """
    VM, VC, tmp, dates, orig, saved = _vane_model_env({})
    try:
        import vane.screen as VS
        # 微调要求「近窗样本 ≥10 行」：合成宇宙的近窗只有 9 行 → 补一只票
        base_pool = VM.pool_raw

        def _pool_more(kind, d):
            rows = list(base_pool(kind, d) or [])
            if kind == "zt" and d in ("20261109", "20261110", "20261111",
                                      "20261112", "20261113"):
                rows.append({"c": "600009", "n": "壬九", "p": 12340, "zdp": 9.97,
                             "amount": 8e7, "hs": 500.0, "lbc": 1, "fbt": 93100,
                             "fund": 1.6e8, "hybk": "测试业", "ltsz": 5e9})
            return rows

        VM.pool_raw = _pool_more
        VS.pool_raw = _pool_more

        T0 = dt.date(2026, 11, 10)
        meta = VM.train(T0)
        assert meta["ok"] and meta["kind"] == "logreg", meta
        trained_at = meta["trained_at"]
        assert trained_at.startswith("2026-11-10"), trained_at

        # ── 连续多日微调：trained_at 必须一路不变 ──
        for d in (dt.date(2026, 11, 11), dt.date(2026, 11, 12),
                  dt.date(2026, 11, 13)):
            msg = VM.refit_today(d)
            assert "微调完成" in msg, (d, msg)
            cur = VM._meta_load()
            assert cur["trained_at"] == trained_at, (d, cur["trained_at"])
            assert cur.get("refit_at", "").startswith(f"{d:%Y-%m-%d}"), cur

        # ── 三日门必须照常到期 ──
        win12 = [d for d in dates if d <= dt.date(2026, 11, 12)]
        assert VM._usable(cur, win12)          # 窗口末日 11-12 → 距 2 日，仍新鲜
        assert not VM._usable(cur, dates)      # 窗口末日 11-13 → 距 3 日 → 到期
        # 滑动窗口模拟：连续 8 个交易日推进，三日门必须到期
        # （修复前 trained_at 每天被推到今天 → 每天「新鲜」→ 三日重训永不触发）
        sim_days = [dt.date(2026, 11, x) for x in (11, 12, 13, 16, 17, 18, 19, 20)]
        expired = sum(1 for d in sim_days
                      if not VM._usable(cur, [x for x in dates if x <= d]))
        assert expired >= 6, expired
    finally:
        _vane_model_restore(VM, VC, orig, saved, tmp)
    print("PASS vane refit preserves trained_at")


def test_auction_guard_and_parse():
    """竞价采集底座：出站 URL 守卫（只放行公网 http/https）+ 腾讯分时解析（离线）。"""
    import socket

    from datasources import auction as DS_A
    from datasources.auction import parse_minute_days
    from datasources.http import assert_public_url

    assert data_source.fetch_minute_days is DS_A.fetch_minute_days     # 门面导出即实现
    # 字面量内网/环回/非 http(s)：数值 IP 不触发 DNS，离线可测
    for bad in ("ftp://web.ifzq.gtimg.cn/x", "http://localhost/x",
                "http://a.local/x", "http://127.0.0.1:8000/x",
                "http://10.0.0.5/x", "http://192.168.1.1/x"):
        try:
            assert_public_url(bad)
        except ValueError:
            continue
        raise AssertionError(f"守卫未拦截: {bad}")
    real = socket.getaddrinfo
    try:
        socket.getaddrinfo = lambda host, *a, **k: [
            (None, None, None, "", ("220.181.38.148", 0))]
        assert_public_url("https://web.ifzq.gtimg.cn/appstock/app/day/query?code=sh600000")
        socket.getaddrinfo = lambda host, *a, **k: [
            (None, None, None, "", ("10.1.2.3", 0))]
        try:
            assert_public_url("https://evil.example.com/x")
        except ValueError:
            pass
        else:
            raise AssertionError("公网域名解析到内网地址未被拦截（重绑定）")

        def _boom(host, *a, **k):
            raise socket.gaierror(8, "nodename nor servname")
        socket.getaddrinfo = _boom
        try:
            assert_public_url("https://nowhere.example.com/x")
        except ValueError:
            pass
        else:
            raise AssertionError("无法解析的主机未被拒绝")
    finally:
        socket.getaddrinfo = real

    node = {"data": [
        {"date": "20261123", "data": ["0930 4.46 1753 781838.00",
                                      "0931 4.47 8869 3978361.00", "bad",
                                      "1530 4.76 202705 93771080.07"]},
        {"date": "20261120", "data": []},
        {"date": "20261119", "data": ["0930 4.85 404 195940.00",
                                      "1530 4.80 243157 118235196.00"]},
    ]}
    days = parse_minute_days(node)
    assert [d["date"] for d in days] == ["20261123", "20261119"]   # 空日剔除、新→旧保持
    assert days[0]["points"][0] == ("0930", 4.46, 1753.0, 781838.0)
    assert days[0]["points"][-1] == ("1530", 4.76, 202705.0, 93771080.07)
    assert len(days[0]["points"]) == 3                            # 坏行跳过
    assert parse_minute_days({}) == []
    assert days[0]["complete"] is False                           # 3 点不算完整交易日
    labels = ([f"09{m:02d}" for m in range(30, 60)]
              + [f"{h:02d}{m:02d}" for h in (10, 11) for m in range(60)]
              + [f"13{m:02d}" for m in range(1, 31)]
              + [f"{h:02d}{m:02d}" for h in (14, 15) for m in range(60)])   # 300 点
    full = parse_minute_days({
        "data": [{"date": "20261123", "data": [
            f"{lab} {4.5 + i * 1e-4} {1000 * (i + 1)} {450000 * (i + 1)}"
            for i, lab in enumerate(labels)]}]})
    assert len(full[0]["points"]) == len(labels) and full[0]["complete"] is True
    bad = parse_minute_days({"data": [{"date": "20261120", "data": [
        "0930 0 100 1000", "0931 -1.5 200 3000", "0932 4.4 -3 4000",
        "0933 4.4 300 -1", "0934 4.4 400 4400"]}]})
    assert [p[0] for p in bad[0]["points"]] == ["0934"]        # 价≤0 / 量额为负 的点剔除
    # 上游无该代码数据（EmptyDataError）→ [] 而不是抛错；瞬时网络失败照抛（交给重试/改日再采）
    from datasources.http import EmptyDataError
    guard, get_json = DS_A.assert_public_url, DS_A._http_get_json
    DS_A.assert_public_url = lambda url: None                   # 离线：跳过 DNS 解析

    def _no_data(*a, **k):
        raise EmptyDataError("响应无 data 字段")

    def _conn_err(*a, **k):
        raise ConnectionError("boom")
    try:
        DS_A._http_get_json = _no_data
        assert DS_A.fetch_minute_days("600000") == []
        DS_A._http_get_json = lambda *a, **k: {"sh600000": node}
        assert [d["date"] for d in DS_A.fetch_minute_days("600000")] == ["20261123", "20261119"]
        DS_A._http_get_json = _conn_err
        try:
            DS_A.fetch_minute_days("600000")
        except ConnectionError:
            pass
        else:
            raise AssertionError("瞬时网络失败被吞掉了")
    finally:
        DS_A.assert_public_url, DS_A._http_get_json = guard, get_json
    print("PASS auction guard and parse")


def test_auction_collect_offline():
    """竞价采集：注入假分时（不联网）→ 台账口径 + 幂等补采 + 守卫跳过 + 读数不判读。"""
    import tempfile

    import auction
    from auction import config as AC

    tmp = tempfile.mkdtemp()
    orig = (AC.DATA_DIR, AC.LEDGER_DIR, AC.MINUTE_DIR, AC.ARCHIVE_DIR)
    AC.DATA_DIR, AC.ARCHIVE_DIR = tmp, os.path.join(tmp, "archive")
    AC.LEDGER_DIR = os.path.join(tmp, "ledger")
    AC.MINUTE_DIR = os.path.join(tmp, "minute")
    AC._ensure_in_data_dir(AC.LEDGER_DIR, AC.MINUTE_DIR)      # 路径守卫对新路径仍成立
    os.makedirs(AC.ARCHIVE_DIR)
    orig_fetch = data_source.fetch_minute_days

    # 时间线：11-19/11-20 两个信号日（归档），执行日 11-20 / 11-23
    d18, t1, t2, x2 = (dt.date(2026, 11, 18), dt.date(2026, 11, 19),
                       dt.date(2026, 11, 20), dt.date(2026, 11, 23))
    cal = [d18, t1, t2, x2]
    arc = pd.DataFrame([
        dict(code="600001", name="甲股", zt_status="封板", close=10.00, prev_close=9.09,
             lianban=1, vol_ratio=0.7, board_score=72),
        dict(code="000002", name="乙股", zt_status="封板", close=20.00, prev_close=18.18,
             lianban=2, vol_ratio=1.6, board_score=55),
        dict(code="000003", name="丙股", zt_status="炸板", close=5.00, prev_close=4.80,
             lianban=0, vol_ratio=2.0, board_score=0),
        dict(code="000004", name="丁股", zt_status="封板", close=8.80, prev_close=8.00,
             lianban=1, vol_ratio=0.6, board_score=0),
        dict(code="000005", name="戊股", zt_status=np.nan, close=7.00, prev_close=6.60,
             lianban=0, vol_ratio=1.0, board_score=0),
    ])
    for t in (t1, t2):
        arc.to_csv(os.path.join(AC.ARCHIVE_DIR, f"signals_{t:%Y%m%d}.csv"),
                   index=False, encoding="utf-8-sig")
    # (竞价价, 竞价量, 竞价额, 盘中价, 收盘, 当日总量, 当日总额)；信号日总量恒 100000 手
    spec = {
        "600001": (10.40, 3500.0, 3.64e7, 11.00, 11.00, 150000.0, 1.55e9),  # +4.0% · 3.5% · 0945 封死
        "000002": (19.60, 2000.0, 3.92e7, 19.40, 19.00, 90000.0, 1.80e9),   # -2.0% · 2.0% · 未触板
        "000003": (5.20, 1000.0, 5.2e6, 5.25, 5.10, 50000.0, 2.5e8),        # 炸板组 · 开盘/涨停价 98.5%
    }
    close_t = {"600001": 10.00, "000002": 20.00, "000003": 5.00}

    def _day(d, pts):
        return {"date": d, "points": pts}

    labels = ([f"09{m:02d}" for m in range(30, 60)]
              + [f"{h:02d}{m:02d}" for h in (10, 11) for m in range(60)]
              + [f"13{m:02d}" for m in range(1, 31)]
              + [f"{h:02d}{m:02d}" for h in (14, 15) for m in range(60)])   # 300 点 ≥ 240

    def _series(o, av, aa, mid, cx, tv, ta):
        """完整日分时：0930 竞价点 → 0945 起为触板价 mid → 末点收盘 cx；量额线性累计。"""
        pts = []
        for i, lab in enumerate(labels):
            px = o if i < 15 else (mid if i < len(labels) - 1 else cx)
            frac = i / (len(labels) - 1)
            pts.append((lab, px, av + (tv - av) * frac, aa + (ta - aa) * frac))
        return pts

    def fake(code):
        if code == "000004":            # 两个执行日均停牌：只有更早的日子 → 不入账
            return [dict(_day("20261118", [("0930", 8.2, 100.0, 8.2e5)]), complete=False)]
        o, av, aa, mid, cx, tv, ta = spec[code]
        ct = close_t[code]
        return [dict(_day("20261123", _series(o, av, aa, mid, cx, tv, ta)), complete=True),
                dict(_day("20261120", _series(ct, 500.0, 5e6, ct, ct, 100000.0, 9.5e8)),
                     complete=True)]

    day23 = os.path.join(AC.LEDGER_DIR, "2026-11-23.csv")
    data_source.fetch_minute_days = fake
    try:
        res = auction.collect(x2, t2)
        assert res["rows"] == 3 and res["codes"] == 4 and res["skipped"] == 1, res
        led = pd.read_csv(day23, dtype={"code": str, "first_limit_time": str})
        assert list(led.columns) == list(AC.COLS)
        assert set(led["code"]) == {"600001", "000002", "000003"}     # 振幅股与停牌股不入账
        a = led[led["code"] == "600001"].iloc[0]
        b = led[led["code"] == "000002"].iloc[0]
        c = led[led["code"] == "000003"].iloc[0]
        assert abs(a["auction_vol_ratio"] - 0.035) < 1e-12            # 竞价量/信号日总量
        assert abs(a["gap"] - 0.04) < 1e-12 and abs(a["ret_oc"] - (11.0 / 10.4 - 1)) < 1e-12
        assert bool(a["touch_limit"]) and bool(a["sealed"]) and a["first_limit_time"] == "09:45"
        assert a["lianban"] == 1 and a["group"] == "封板" and a["exec_date"] == "2026-11-23"
        assert abs(a["limit_t"] - 10.00) < 1e-9                       # 涨停价走 trade_rules
        assert abs(b["auction_vol_ratio"] - 0.02) < 1e-12 and abs(b["gap"] + 0.02) < 1e-12
        assert not bool(b["touch_limit"]) and not bool(b["sealed"])
        assert b["first_limit_time"] != b["first_limit_time"]         # 未触板：时间为空
        assert c["group"] == "炸板" and abs(c["limit_t"] - 5.28) < 1e-9
        assert abs(c["gap_vs_limit"] - (5.2 / 5.28 - 1)) < 1e-12
        assert os.path.exists(os.path.join(AC.MINUTE_DIR, "20261123.pkl"))
        auction.collect(x2, t2)                                        # 重跑 = 整日分片替换
        assert len(pd.read_csv(day23)) == 3
        assert os.listdir(AC.LEDGER_DIR) == ["2026-11-23.csv"]         # 按日分片，无总表

        # 整天成功才落盘：分时截断 / 请求失败 → 不写盘，已落盘分片原样保留
        data_source.fetch_minute_days = lambda code: (
            [dict(fake(code)[0], points=fake(code)[0]["points"][:100], complete=False)]
            if code == "600001" else fake(code))
        res_bad = auction.collect(x2, t2)
        assert res_bad.get("error") and res_bad["truncated"] == 1, res_bad
        assert len(pd.read_csv(day23)) == 3

        def _flaky(code):
            if code == "000002":
                raise ConnectionError("boom")                          # 瞬时网络失败
            return fake(code)
        data_source.fetch_minute_days = _flaky
        res_bad = auction.collect(x2, t2)
        assert res_bad.get("error") and res_bad["failed"] == 1, res_bad
        assert len(pd.read_csv(day23)) == 3
        data_source.fetch_minute_days = fake

        # 守卫（vane 同款）：历史日 / 盘中 / 无日历 → 跳过且台账不变
        assert "非最新" in auction.daily_sync(t2, calendar=cal,
                                              now=dt.datetime(2026, 11, 23, 16, 0))
        assert "盘中" in auction.daily_sync(x2, calendar=cal,
                                            now=dt.datetime(2026, 11, 23, 10, 0))
        assert "交易日历不可用" in auction.daily_sync(x2, calendar=[])
        assert len(auction._load()) == 3
        # 保留期内漏跑的执行日自动补采（11-20 的信号日 11-19 有归档）
        msg = auction.daily_sync(x2, calendar=cal, now=dt.datetime(2026, 11, 23, 16, 0))
        assert "11-20 3行" in msg and "11-23" not in msg, msg
        led = pd.DataFrame(auction._load())
        assert len(led) == 6 and set(led["exec_date"]) == {"2026-11-20", "2026-11-23"}
        # 补采日 11-20 的信号日 11-19 已无分时（保留窗外）→ 占比留空，其余照记
        assert led.loc[led["exec_date"] == "2026-11-20", "auction_vol_ratio"].isna().all()
        assert led.loc[led["exec_date"] == "2026-11-23", "auction_vol_ratio"].notna().all()
        msg2 = auction.daily_sync(x2, calendar=cal, now=dt.datetime(2026, 11, 23, 16, 0))
        assert "无待采" in msg2 and len(auction._load()) == 6
        # 读数（零网络）：样本不足只计数，不判读
        txt = auction.report()
        assert txt.count("样本积累中") == 3, txt
        assert "A3 弱转强(炸板组 开盘/涨停价98~109%): 样本积累中（组内 1 / 组外 1" in txt, txt
        assert all(f"｜{v}" not in txt for v in ("过线", "追踪", "否决")), txt
        # 昨收缺失的炸板行（历史池补录日）无信号日涨停价 → 整行排除出 A3 宇宙，不进对照组
        uni = auction._tests([dict(group="炸板", gap_vs_limit=np.nan, ret_oc=0.01),
                              dict(group="炸板", gap_vs_limit=0.05, ret_oc=0.02)])[2][1]
        assert len(uni) == 1 and uni[0]["gap_vs_limit"] == 0.05
        # 采集失败的日子：daily_sync 告警留痕、不写盘；恢复后下次运行自动补上
        os.remove(day23)
        data_source.fetch_minute_days = _flaky
        msg3 = auction.daily_sync(x2, calendar=cal, now=dt.datetime(2026, 11, 23, 16, 0))
        assert "不落盘" in msg3 and "⚠" in msg3 and not os.path.exists(day23), msg3
        data_source.fetch_minute_days = fake
        msg4 = auction.daily_sync(x2, calendar=cal, now=dt.datetime(2026, 11, 23, 16, 0))
        assert "11-23 3行" in msg4 and len(pd.read_csv(day23)) == 3, msg4
    finally:
        data_source.fetch_minute_days = orig_fetch
        AC.DATA_DIR, AC.LEDGER_DIR, AC.MINUTE_DIR, AC.ARCHIVE_DIR = orig
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS auction collect offline")


def test_auction_all_skipped_not_collected():
    """全票跳过 = 未采集：不落空分片、该执行日不被标记为已采集（2026-12-01 修复）。

    fetch_minute_days 对某代码返回空列表（上游无数据：停牌/退市/窗口外）时，
    collect 的 failed 与 truncated 都是 0 → 此前会 write_csv 落一个**只有表头
    的空分片** → _collected_days 只看文件名是否存在 → 该执行日被判「已采集」
    → 腾讯分时窗口滑过该日后 daily_sync（key in done → continue）直接跳过
    → **该执行日分时原料永久丢失**（与模块 docstring 承诺的「整天成功才落盘…
    保留期内下次运行自动重试」相悖）。
    """
    import tempfile

    import auction
    import fstore
    from auction import config as AC

    tmp = tempfile.mkdtemp()
    orig = (AC.DATA_DIR, AC.LEDGER_DIR, AC.MINUTE_DIR, AC.ARCHIVE_DIR)
    AC.DATA_DIR, AC.ARCHIVE_DIR = tmp, os.path.join(tmp, "archive")
    AC.LEDGER_DIR = os.path.join(tmp, "ledger")
    AC.MINUTE_DIR = os.path.join(tmp, "minute")
    AC._ensure_in_data_dir(AC.LEDGER_DIR, AC.MINUTE_DIR)
    os.makedirs(AC.ARCHIVE_DIR)
    orig_fetch = data_source.fetch_minute_days
    t2, x2 = dt.date(2026, 11, 20), dt.date(2026, 11, 23)
    arc = pd.DataFrame([dict(code="600001", name="甲股", zt_status="封板",
                              close=10.00, prev_close=9.09, lianban=1,
                              vol_ratio=0.7, board_score=72)])
    arc.to_csv(os.path.join(AC.ARCHIVE_DIR, f"signals_{t2:%Y%m%d}.csv"),
               index=False, encoding="utf-8-sig")
    data_source.fetch_minute_days = lambda code: []       # 上游无该代码数据
    try:
        res = auction.collect(x2, t2)
        assert res.get("error"), res
        assert res["rows"] == 0, res
        # 连只有表头的空分片都不落
        assert not os.path.isdir(AC.LEDGER_DIR) or os.listdir(AC.LEDGER_DIR) == [], \
            os.listdir(AC.LEDGER_DIR)
        # 该执行日不被标记为已采集
        assert f"{x2:%Y-%m-%d}" not in auction._collected_days()
        assert auction._load() == []

        # 保留期内下次运行自动重试（数据回来后正常落盘）
        pts = [("0930", 10.40, 100.0, 1e6), ("0945", 11.00, 200.0, 2e6),
               ("1500", 11.00, 300.0, 3e6)]
        data_source.fetch_minute_days = lambda code: [
            dict(date="20261123", complete=True, points=pts),
            dict(date="20261120", complete=True, points=pts)]
        res2 = auction.collect(x2, t2)
        assert not res2.get("error") and res2["rows"] == 1, res2
        assert f"{x2:%Y-%m-%d}" in auction._collected_days()
        assert len(auction._load()) == 1

        # 历史上遗留的空分片（只有表头）同样不算已采集 → 该日可被重新采集
        os.remove(os.path.join(AC.LEDGER_DIR, f"{x2:%Y-%m-%d}.csv"))
        fstore.write_csv(os.path.join(AC.LEDGER_DIR, f"{x2:%Y-%m-%d}.csv"),
                         list(AC.COLS), [])
        assert f"{x2:%Y-%m-%d}" not in auction._collected_days()
    finally:
        data_source.fetch_minute_days = orig_fetch
        AC.DATA_DIR, AC.LEDGER_DIR, AC.MINUTE_DIR, AC.ARCHIVE_DIR = orig
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS auction all skipped not collected")


def test_fstore_text_contract():
    """文件仓写入契约（2026-11-24）：每行恰好一个行终止符；DataFrame CSV 带 BOM。

    根因：文本模式写入把 csv / to_csv 自带的 "\\r\\n" 再翻译一次 → "\\r\\r\\n"，
    全部台账与归档 CSV 每行多一个冗余字节；另有 to_csv 返回字符串时 encoding
    是空操作，`write_text(path, df.to_csv(encoding="utf-8-sig"))` 写出的是无 BOM 文件。
    """
    from pathlib import Path
    import tempfile

    import fstore

    tmp = Path(tempfile.mkdtemp())
    try:
        p = tmp / "a.csv"
        fstore.write_csv(str(p), ["a", "b"], [{"a": "x", "b": "y"},
                                              {"a": "南 京 港", "b": "1"}])
        raw = p.read_bytes()
        assert b"\r\r\n" not in raw and raw.count(b"\r\n") == 3, raw   # 表头 + 2 行
        assert raw.startswith(b"\xef\xbb\xbf")                        # utf-8-sig
        df = pd.read_csv(p, encoding="utf-8-sig")
        assert list(df.columns) == ["a", "b"] and len(df) == 2 and df.loc[1, "a"] == "南 京 港"

        q = tmp / "df.csv"
        fstore.write_dataframe_csv(str(q), pd.DataFrame({"x": [1, 2], "y": ["甲", "乙"]}))
        rq = q.read_bytes()
        assert rq.startswith(b"\xef\xbb\xbf") and b"\r\r\n" not in rq
        assert rq.count(b"\r\n") == 3 and len(pd.read_csv(q)) == 2

        t = tmp / "t.txt"
        fstore.write_text(str(t), "a\nb\n")             # 纯 LF 文本：字节行为不变
        assert t.read_bytes() == (b"a\r\nb\r\n" if os.linesep == "\r\n" else b"a\nb\n")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS fstore text contract")


def test_mood_missing_pool_day():
    """池取数失败日不参与周期判定（缺失 ≠ 0 高度）；今日失败 → 如实报未知。

    旧实现把失败日的空指标 `or 0` 读成高度 0：一次池接口失败足以触发
    「高度 N→0 断板 → 退潮期 → 空仓」（2026-11-24 修复）。
    """
    import mood

    def d(h):
        return {"height": h, "promo": 0.3, "break_rate": 0.3, "money": 1.0}

    stage, why = mood.classify_stage([d(7), {"date": "x"}, d(7)])
    assert stage != "退潮", (stage, why)                     # 7→(失败)→7 不是断板
    assert mood.classify_stage([{"date": "x"}, {"date": "y"}]) == \
        ("未知", "序列不足（池数据缺失）")
    assert mood.classify_stage([d(7), d(0)])[0] == "退潮"      # 真实的 0 高度仍算断板

    def row(code, lb):
        return {"code": code, "name": "x", "lianban": lb, "zhaban": 0,
                "fbt": "0930", "industry": "", "fund": float("nan"),
                "ltsz": float("nan"), "turnover": float("nan"), "amount": 1.0}
    pools = {("zt", "20261119"): [row("600001", 6), row("600002", 1)],
             ("zt", "20261120"): [row("600003", 6), row("600004", 1)]}
    dates = [dt.date(2026, 11, 17), dt.date(2026, 11, 18),
             dt.date(2026, 11, 19), dt.date(2026, 11, 20)]
    orig = (mood.data_source.pool_raw, mood.data_source.parse_pool)

    def _ok(kind, ymd):
        return pools.get((kind, ymd), [])                # 取数成功的空池 = 高度 0
    mood.data_source.pool_raw, mood.data_source.parse_pool = _ok, lambda kind, raw: raw or []
    try:
        s, w, series = mood.stage_for_today(dt.date(2026, 11, 20), dates, {})
        assert [x.get("height") for x in series] == [0, 0, 6, 6] and s == "高潮", (s, w)

        def _today_fails(kind, ymd):                    # 今日池取数失败 → None
            return None if ymd == "20261120" else pools.get((kind, ymd), [])
        mood.data_source.pool_raw = _today_fails
        s, w, series = mood.stage_for_today(dt.date(2026, 11, 20), dates, {})
        assert s == "未知" and "取数失败" in w and "height" not in series[-1], (s, w)
    finally:
        mood.data_source.pool_raw, mood.data_source.parse_pool = orig
    print("PASS mood missing pool day")


def test_history_pool_source_label():
    """历史池补录的候选自带 source=backfill 并原样落进归档；未标注的仍是 live。

    calibrate 按 backfill/live 分层（两者口径差 2~4 分），此前补录路径缺这一项
    → report 兜底记成 live，补录日（无昨收/振幅）混进了实跑层（2026-11-24 修复）。
    """
    from pathlib import Path
    zt = [["600000", 0, "测试甲", 11000, 10.0, 1e8, 0, 0, 5.0, 2,
           93000, 93000, 5e7, 0, "行业", {"days": 1, "ct": 1}]]
    cands, _ = data_source.build_candidates_from_pools(zt, [])
    assert cands and all(c["source"] == "backfill" and c["fill"] for c in cands)

    def mk(code, **extra):
        row = {"code": code, "name": "测试", "pools": ["涨停"], "zt_status": "封板",
               "dt_status": "", "open": 10.1, "prev_close": 10.0, "close": 11.0,
               "pct": 10.0, "amp": 8.0, "amount": 1e8, "turnover": 0.08, "ok": True,
               "skip_reason": "", "lianban": 1, "zhaban_times": 0, "industry": "",
               "fbt": "0931", "fund": 1e8, "seal_ratio": 0.5, "ltsz": 4e9,
               "board_pass": False, "board_score": 0, "board_note": "", "vol_ratio": 1.0}
        row.update(extra)
        return row
    rows = [mk("600001", source="backfill"), mk("600002")]
    tmp = Path("out_source_test")
    try:
        rpt.write_report(rows, [], rows, dt.date(2025, 11, 19), str(tmp),
                         signal_only=True, ctx={})
        df = pd.read_csv(tmp / "archive" / "signals_20251119.csv", dtype={"code": str})
        assert df["source"].tolist() == ["backfill", "live"], df["source"].tolist()
        assert list(df.columns) == rpt.CSV_COLUMNS
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS history pool source label")


def test_ledger_tracking_protection():
    """台账核账区（2026-11-24）：读失败不清空历史；锁被占跳过；单本账异常不拖垮其余。

    旧实现 _load 对任何异常返回 []，随后「追加当日行→整体写回」把空账写回——
    一次读故障清空全部历史；且更新排在报告落盘之前、无锁无兜底。
    """
    from pathlib import Path
    import tempfile

    import fstore
    import termstyle as T

    tmp = Path(tempfile.mkdtemp())
    orig = (ledger._load, ledger.open_pool_tracking, ledger.slam_ledger,
            fstore.time.sleep)
    fstore.time.sleep = lambda s: None                 # 锁冲突重试不真等
    empty = pd.DataFrame({"code": ["600001"], "open": [10.0], "close": [10.0],
                          "prev_close": [9.0]})
    try:
        (tmp / "archive").mkdir()
        p = tmp / "archive" / "open_pool_ledger.csv"
        p.write_text("signal_date,code,name\n2026-11-19,600001,甲\n", encoding="utf-8-sig")

        def _denied(path, cols):
            raise PermissionError(13, "used by another process")
        ledger._load = _denied
        out = ledger.tracking_sections(str(tmp), dt.date(2026, 11, 20), empty, [])
        assert any("核账失败" in x for x in out), out
        assert "甲" in p.read_text(encoding="utf-8-sig")        # 历史一行未丢
        ledger._load = orig[0]

        (tmp / "cache").mkdir(exist_ok=True)             # run_lock 已建好锁目录
        lock = tmp / "cache" / ".run.lock"
        lock.touch()                                     # 另一复盘进程持锁
        out = ledger.tracking_sections(str(tmp), dt.date(2026, 11, 20), empty, [])
        assert len(out) == 1 and "跳过" in T.strip_ansi(out[0]), out
        lock.unlink()

        def _slam_boom(*a, **k):
            raise RuntimeError("boom")
        ledger.open_pool_tracking = lambda *a, **k: ["OPEN"]
        ledger.slam_ledger = _slam_boom
        out = ledger.tracking_sections(str(tmp), dt.date(2026, 11, 20), empty, [])
        assert out[0] == "OPEN" and any("打板" in x for x in out), out
    finally:
        (ledger._load, ledger.open_pool_tracking, ledger.slam_ledger,
         fstore.time.sleep) = orig
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS ledger tracking protection")


# ================================================================ 第三轮质量（2026-11-24 全项目审查）
# 每个函数对应一组审查发现；断言旁注明修的是什么，回归时按此定位。

def test_round3_fstore_calendar_prune():
    """fstore 读侧/序列化助手；交易日历 memo + 本地副本兜底；prune 不删锚点之后的缓存。"""
    from pathlib import Path
    import tempfile

    import fstore
    from datasources import calendar as CAL

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "a" / "b.json"
        fstore.write_json(p, {"x": 1, "名": "中文"}, indent=2)
        assert fstore.read_json(p) == {"x": 1, "名": "中文"}
        assert fstore.read_json(Path(td) / "nope.json") is None
        assert fstore.read_json(Path(td) / "nope.json", default=[]) == []
        bad = Path(td) / "bad.json"
        bad.write_text("{broken", encoding="utf-8")
        assert fstore.read_json(bad, default={"d": 1}) == {"d": 1}
        q = Path(td) / "x.csv"
        fstore.write_via(q, lambda tmp: Path(tmp).write_text("k,v\n1,2\n", encoding="utf-8"))
        assert q.read_text(encoding="utf-8") == "k,v\n1,2\n"
        assert not [x for x in Path(td).rglob("*") if ".tmp" in x.name]   # 无临时文件残留
        fstore.write_with_bak(q, lambda tmp: Path(tmp).write_text("new", encoding="utf-8"))
        assert (Path(td) / "x.csv.bak").read_text(encoding="utf-8") == "k,v\n1,2\n"
        assert q.read_text(encoding="utf-8") == "new"

    # 交易日历：同进程只拉一次；拉取失败回退本地副本；都没有 = 显式的 []
    cal = [dt.date(2026, 1, 5), dt.date(2026, 11, 20)]
    calls = []
    saved = (CAL._fetch, CAL._MEMO, CAL._MEMO_DAY, CAL.CALENDAR_FILE)
    try:
        with tempfile.TemporaryDirectory() as td:
            CAL.CALENDAR_FILE = os.path.join(td, "trade_calendar.txt")
            CAL._fetch = lambda: (calls.append(1), list(cal))[1]
            CAL._MEMO = None
            assert CAL.trade_calendar() == cal and CAL.trade_calendar() == cal
            assert len(calls) == 1                        # 进程内 memo
            assert Path(CAL.CALENDAR_FILE).exists()       # 成功即落副本
            CAL._MEMO = None                              # 新进程 + 网络失败
            CAL._fetch = lambda: []
            assert CAL.trade_calendar() == cal            # 回退本地副本
            CAL._MEMO = None
            Path(CAL.CALENDAR_FILE).unlink()
            assert CAL.trade_calendar() == []
    finally:
        (CAL._fetch, CAL._MEMO, CAL._MEMO_DAY, CAL.CALENDAR_FILE) = saved

    # prune：日历陈旧（回退到过期副本）时锚点落后于现有缓存，锚点之后的文件不删
    with tempfile.TemporaryDirectory() as td:
        days = [dt.date(2026, 11, 18), dt.date(2026, 11, 19), dt.date(2026, 11, 20)]
        for d in days:
            cache_store.save_result(td, d, [{"code": "600000"}], [], [{"code": "600000"}])
        cache_store.prune(td, [days[0]], days[0], keep=3)
        assert sorted(os.listdir(os.path.join(td, "cache"))) == \
            [f"{d:%Y%m%d}.pkl" for d in days]
        cache_store.prune(td, days, days[-1], keep=1)     # 正常路径照常清窗口外
        assert os.listdir(os.path.join(td, "cache")) == ["20261120.pkl"]
    print("PASS round3 fstore/calendar/prune")


def test_round3_cache_and_bars_guards():
    """save_spot 作废旧结果 / 盘中末根丢弃 / 盘中缓存不播种 / 残缺快照不落缓存。"""
    import tempfile

    import bars as B
    import fstore
    from datasources import spot as S

    day, prev, day2 = (dt.date(2026, 11, 20), dt.date(2026, 11, 19),
                       dt.date(2026, 11, 18))
    hist = pd.DataFrame({"date": pd.bdate_range("2026-11-02", periods=15).date,
                         "close": 1.0, "open": 1.0, "high": 1.0, "low": 1.0,
                         "volume": 1.0})
    with tempfile.TemporaryDirectory() as td:
        cache_store.save_result(td, day, [{"code": "600000"}], [], [{"code": "600000"}])
        assert cache_store.load(td, day).get("results")
        cache_store.save_spot(td, day, pd.DataFrame({"code": ["600000"]}))
        c = cache_store.load(td, day)
        assert c.get("spot") is not None
        # 新快照落地即作废旧结果：此前 ts 刷新而 results 留着，分析阶段一崩，
        # 下次就把「新时间戳 + 旧（可能盘中的）结果」当完整结果复用
        assert not any(k in c for k in ("results", "skipped", "cands", "ctx"))

        cache = {"a": hist, "b": hist.iloc[:-1]}
        assert B.drop_intraday_last(cache, day) == 1
        assert len(cache["a"]) == 14 and cache["a"]["date"].iloc[-1] < day
        assert len(cache["b"]) == 14                        # 本就没有复盘日那根

        # 上一交易日的缓存写于盘中 → 不播种其日K（末根是盘中拼的）
        cache_store.save_result(td, prev, [{"code": "600000"}], [], [{"code": "600000"}],
                                bars={"600000": hist})
        forged = cache_store.load(td, prev)             # 走模块自己的读路径
        # ts 按**北京时间**构造（is_intraday_cache 用北京时间换算 epoch：
        # 此前用宿主机本地时区，非 CST 机器上判定整体平移 8 小时）
        import clock as _clock
        _tz = _clock.cn_tz()
        forged["ts"] = dt.datetime.combine(
            prev, dt.time(14, 0), _tz).timestamp() if _tz else             dt.datetime.combine(prev, dt.time(14, 0)).timestamp()
        fstore.write_pkl(cache_store.file_path(td, prev), forged)
        assert cache_store.is_intraday_cache(cache_store.load(td, prev), prev)
        assert pipeline.seed_bars_from_prev(td, day, [prev, day], {}) == {}

        # 残缺快照：本次可用但不落缓存；完整快照才落
        fake = pd.DataFrame({"code": [f"6000{i:02d}" for i in range(200)],
                             "name": ["测"] * 200, "close": 1.0, "high": 1.0,
                             "low": 1.0, "prev_close": 1.0})
        fake.attrs["partial"] = True
        keep = (S._spot_em_direct, S._spot_sina)
        try:
            S._spot_em_direct = lambda: fake
            S._spot_sina = lambda: (_ for _ in ()).throw(ValueError("不该走到新浪"))
            assert S.fetch_spot(day2, cache_dir=td, force=True) is not None
            assert cache_store.load(td, day2).get("spot") is None
            full = fake.copy()
            full.attrs["partial"] = False
            S._spot_em_direct = lambda: full
            S.fetch_spot(day2, cache_dir=td, force=True)
            assert cache_store.load(td, day2).get("spot") is not None
        finally:
            S._spot_em_direct, S._spot_sina = keep
    print("PASS round3 cache/bars guards")


def test_round3_kline_sources():
    """日K 降级链：无数据不计熔断 / 备用源记忆带 TTL / 新浪锁与请求限时。"""
    import time

    from datasources import kline as K
    from datasources.http import EmptyDataError

    def raises(fn, exc):
        try:
            fn()
        except exc:
            return True
        return False

    good = pd.DataFrame({"date": [dt.date(2026, 11, 19), dt.date(2026, 11, 20)],
                         "open": 1.0, "close": 1.0, "high": 1.0, "low": 1.0,
                         "volume": 1.0})
    names = ("_daily_em_direct", "_daily_tx_direct", "_daily_sina")
    state = ("_DAILY_OK_FN", "_DAILY_OK_SINCE", "_EM_DAILY_FAILS",
             "_TX_DAILY_FAILS", "_DAILY_FAIL_LOGGED", "_SINA_CALL_TIMEOUT")
    keep = {n: getattr(K, n) for n in names + state}

    def _empty(code, end):
        raise EmptyDataError("该股无数据")

    try:
        K._daily_em_direct = _empty
        K._daily_tx_direct = _empty
        K._daily_sina = lambda code, end: good
        K._EM_DAILY_FAILS = K._TX_DAILY_FAILS = 0
        K._DAILY_OK_FN = None
        K._DAILY_FAIL_LOGGED = set()
        assert K.fetch_daily("600000", dt.date(2026, 11, 20)) is good
        # 该股在前两源无数据 ≠ 源故障：不进熔断计数
        assert K._EM_DAILY_FAILS == 0 and K._TX_DAILY_FAILS == 0
        assert K._pick_daily_sources()[0] is K._daily_sina          # 记忆生效
        K._DAILY_OK_SINCE = time.time() - K._SOURCE_MEMORY_TTL - 1
        assert K._pick_daily_sources()[0] is K._daily_em_direct      # TTL 到期重探首选源
        K._DAILY_OK_FN = None
        assert raises(lambda: K._finalize_bars(pd.DataFrame()), EmptyDataError)
        assert K._SINA_LOCK.acquire(timeout=1)
        K._SINA_CALL_TIMEOUT = 0.5
        try:
            t0 = time.time()
            # 调原函数（上面的替身绕过了锁）
            assert raises(lambda: keep["_daily_sina"]("600000", dt.date(2026, 11, 20)),
                          TimeoutError)
            assert time.time() - t0 < 5                 # 锁被占时不无限等待
        finally:
            K._SINA_LOCK.release()
    finally:
        for n, v in keep.items():
            setattr(K, n, v)
    print("PASS round3 kline sources")


def test_round3_pools_backfill_research_stats():
    """补录涨停池失败即弃 / 回灌无日历拒跑 / 首板一字口径 / Student-t p 值。"""
    from math import erf, sqrt

    import backfill
    import research_scan as R
    from calib.stats import two_sided_p
    from datasources import pools as P

    day = dt.date(2026, 11, 20)
    keep = P.pool_raw
    try:
        P.pool_raw = lambda kind, d: (None if kind == "zt"
                                      else [{"c": "600001", "n": "乙", "p": 10000}])
        # 涨停池失败不再「部分成功也返回」零封板候选
        assert P.fetch_history_pool_candidates(day) == (None, None)
        P.pool_raw = lambda kind, d: (
            [{"c": "600001", "n": "甲", "p": 11000, "zdp": 10.0, "lbc": 1}]
            if kind == "zt" else None)
        cands, extras = P.fetch_history_pool_candidates(day)
        assert cands[0]["zt_status"] == "封板" and "zhaban_times" not in extras["600001"]
    finally:
        P.pool_raw = keep

    keep = data_source.trade_calendar
    data_source.trade_calendar = lambda: []
    try:
        assert backfill.collect_trade_days(day, 21) == []        # 无日历拒跑（防周末回声）
    finally:
        data_source.trade_calendar = keep

    # 首板一字 = 首板日开盘缺口（i-1）；事件日（i）缺口另列 event_word
    d = pd.bdate_range("2026-09-01", periods=12).date
    close = [10.0] * 12
    close[7], close[8], close[9] = 11.0, 12.1, 12.5
    open_ = list(close)
    open_[7], open_[8], open_[9] = 11.0, 11.5, 12.2
    ev = R.scan_events(pd.DataFrame({"date": d, "open": open_, "close": close,
                                     "volume": [100.0] * 12}), dt.date(2026, 8, 1))
    assert len(ev) == 1
    assert ev[0]["first_word"] is True and abs(ev[0]["gap_first"] - 0.10) < 1e-9
    assert ev[0]["event_word"] is False and abs(ev[0]["gap_event"] - 0.0455) < 1e-9

    # p 值：缺省口径逐位不变；给 df 走 Student t（小簇数更保守）
    assert abs(two_sided_p(2.0) - (1 - erf(2.0 / sqrt(2)))) < 1e-15
    assert two_sided_p(2.0, df=7) > two_sided_p(2.0)
    assert abs(two_sided_p(2.365, df=7) - 0.05) < 6e-4
    assert abs(two_sided_p(2.0, df=7) - 0.0857) < 2e-3
    assert two_sided_p(None, df=7) is None and two_sided_p(0.0, df=5) == 1.0
    assert two_sided_p(2.0, df=0) is None
    assert abs(two_sided_p(2.0, df=30) - two_sided_p(2.0)) < 1e-15
    print("PASS round3 pools/backfill/research/stats")


def test_pool_raw_stale_snapshot():
    """涨停/炸板池取数稳定性（2026-11-25 实测：东财历史池阵发性返回不完整的旧快照，
    同一晚两次运行算出的连板数不同）：行数不足自报总数 → 换新连接重取；本地存档
    只增不减、补全旧快照、在线不可用时兜底；互相矛盾的版本不合并；当天盘中不读不写存档。"""
    import shutil
    import tempfile

    import datasources.pools as P

    def row(c):
        return {"c": c, "n": "票" + c[-2:], "lbc": 1}

    tmp = tempfile.mkdtemp()
    keep = (P.POOL_ARCHIVE, P._http_get_json, P._is_intraday)
    P.POOL_ARCHIVE = os.path.join(tmp, "pools")
    P._is_intraday = lambda date: False
    script: list = []            # 每次请求的返回内容，按调用顺序弹出
    log: list = []               # 每次请求是否用了新连接

    def fake(url, params, referer, timeout=6, retries=None, fresh=False):
        log.append("fresh" if fresh else "reuse")
        item = script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    P._http_get_json = fake
    try:
        full = {"pool": [row("600001"), row("600002"), row("600003")], "tc": 3}
        cut = {"pool": [row("600001")], "tc": 3}      # 旧快照：漏了尾盘封板的两只
        # ① 某日首次落存档：行数不足 tc → 换新连接重取 → 取全 → 存档
        script[:] = [cut, full]
        P._POOL_MEMO.clear()
        got = P.pool_raw("zt", "20261119")
        assert [r["c"] for r in got] == ["600001", "600002", "600003"]
        assert log == ["reuse", "fresh"]
        assert len(P._load_pool_archive("zt", "20261119")) == 3
        # ② 存档在，在线又给了旧快照（连自报总数都跟着错）→ 按存档补全，不多发请求
        script[:] = [{"pool": [row("600001")], "tc": 1}]
        P._POOL_MEMO.clear()
        assert len(P.pool_raw("zt", "20261119")) == 3 and len(log) == 3
        # ③ 在线更全（数据补全）→ 存档增长
        script[:] = [{"pool": [row(c) for c in ("600001", "600002", "600003", "600004")],
                      "tc": 4}]
        P._POOL_MEMO.clear()
        assert len(P.pool_raw("zt", "20261119")) == 4
        # ④ 互相矛盾（各有对方没有的票）→ 用行数多的存档，存档不动
        script[:] = [{"pool": [row("600001"), row("600009")], "tc": 2}]
        P._POOL_MEMO.clear()
        assert len(P.pool_raw("zt", "20261119")) == 4
        assert len(P._load_pool_archive("zt", "20261119")) == 4
        # ⑤ 在线不可用（断连 / 超出保留期）→ 用存档；没有存档才是缺池（None）
        script[:] = [ConnectionError("boom")]
        P._POOL_MEMO.clear()
        assert len(P.pool_raw("zt", "20261119")) == 4
        script[:] = [P.EmptyDataError("no data")]
        P._POOL_MEMO.clear()
        assert P.pool_raw("zt", "20261030") is None
        # ⑥ 空池是合法结果（照常记忆，二次调用不再请求）
        script[:] = [{"pool": [], "tc": 0}, {"pool": [], "tc": 0}]
        P._POOL_MEMO.clear()
        assert P.pool_raw("zb", "20261119") == []
        n = len(log)
        assert P.pool_raw("zb", "20261119") == [] and len(log) == n
        # ⑦ 当天盘中：预览——不追完整、不读不写存档
        P._is_intraday = lambda date: True
        script[:] = [{"pool": [row("600001")], "tc": 3}]
        P._POOL_MEMO.clear()
        assert len(P.pool_raw("zt", "20261125")) == 1 and len(log) == n + 1
        assert not os.path.exists(os.path.join(P.POOL_ARCHIVE, "zt_20261125.json"))
    finally:
        P.POOL_ARCHIVE, P._http_get_json, P._is_intraday = keep
        P._POOL_MEMO.clear()
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS pool raw stale snapshot")


def test_round3_auction_report_gates():
    """竞价报告：缺失值不进对照组；配对日不足只报样本量、不落否决；m=3。"""
    import auction as A

    rows = ([{"group": "封板", "auction_vol_ratio": r, "gap": 0.02, "lianban": 1,
              "ret_oc": v, "exec_date": d}
             for d in ("2026-11-19", "2026-11-20")
             for r, v in [(0.05, 0.02)] * 15 + [(0.01, -0.02)] * 15]
            + [{"group": "封板", "auction_vol_ratio": None, "gap": None, "lianban": 1,
                "ret_oc": -0.5, "exec_date": "2026-11-19"}] * 5)
    uni = {name: u for name, u, _ in A._tests(rows)}
    assert all(r["auction_vol_ratio"] is not None for r in uni["A1 竞价量占比≥3%"])
    assert all(r["gap"] is not None for r in uni["A2 黄金分割高开3.82~6.18%"])
    assert uni["A3 弱转强(炸板组 开盘/涨停价98~109%)"] == []
    keep = A._load
    A._load = lambda: rows
    try:
        txt = A.report()
    finally:
        A._load = keep
    body = txt.splitlines()[:-1]                       # 末行是口径图例（含「过线须」字样）
    assert not any(v in ln for ln in body for v in ("否决", "过线", "追踪")), txt
    assert "配对日 2<8，不判读" in txt and txt.count("样本积累中") == 3, txt
    print("PASS round3 auction report gates")


def _skip_missing_dep(name: str) -> None:
    """缺依赖时按设计跳过，而不是硬失败。

    pytest 入口（python -m pytest）：走 pytest.skip → 用例记为 skipped。
    脚本入口（python tests/test_logic.py，README 记的自检命令）：pytest.skip 抛
    的 Skipped(BaseException) 会中断整个脚本——那里改成打印一行说明后正常返回，
    让其余用例照跑。

    入口靠 PYTEST_CURRENT_TEST 判（pytest 在执行用例期间自己设的环境变量），
    不能用 `"pytest" in sys.modules`：本模块顶层的 @_network 装饰器在导入期就会
    import pytest，脚本模式下 sys.modules 里一样有它。
    """
    if os.environ.get("PYTEST_CURRENT_TEST"):
        import pytest
        pytest.skip(f"{name} 未安装：跳过该用例（requirements.txt 已声明，"
                    f"缺依赖是环境问题，不是用例失败）")
    print(f"SKIP {name} 未安装：跳过该用例")


def test_round3_vane_model_space():
    """vane：推理必须走训练时的标准化空间；缺标准化参数的 meta 不可复用；
    日历不可用不登记；训练样本只取缺池日之后的连续覆盖尾段。"""
    # xgboost 是本用例的硬依赖：要比对 booster 的预测值，必须真训练一个。
    # requirements.txt 声明了它，但解释器可能没装全（兄弟用例
    # test_vane_model_ensure 也是这个前提）——缺依赖时按设计跳过，不硬失败。
    # 判据复用生产侧的 VM._xgb_ready()，与降级路径同口径。
    from vane import model as VM
    if not VM._xgb_ready():
        _skip_missing_dep("xgboost")
        return

    import xgboost as xgb
    from vane import screen as VS

    VM, VC, tmp, dates, orig, saved = _vane_model_env({})
    try:
        rng = np.random.default_rng(0)
        X = rng.normal(size=(300, 4))
        mu, sd = X.mean(axis=0), X.std(axis=0)
        y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=0.5, size=300) > 0).astype(int)
        ref = xgb.train({"max_depth": 2, "verbosity": 0},
                        xgb.DMatrix((X - mu) / sd, label=y), num_boost_round=20)
        art = os.path.join(tmp, "fake_xgb.json")
        ref.save_model(art)
        VM._BOOTER_CACHE.clear()
        meta = {"kind": "xgb", "mu": mu.tolist(), "sd": sd.tolist()}
        p = VM._predict_proba(meta, art, X)
        assert np.allclose(p, ref.predict(xgb.DMatrix((X - mu) / sd)), atol=1e-6)
        assert not np.allclose(p, ref.predict(xgb.DMatrix(X)))    # 旧喂法确实不同
        assert not VM._same_version({"ok": True, "version": VC.MODEL_VERSION,
                                     "features": list(VC.FEATURES)})

        VS.trade_calendar = lambda: []
        built = VS.build_rows(dt.date(2026, 11, 13))
        assert built.get("error") and "交易日历" in built["error"]
        VS.trade_calendar = lambda: dates

        base_raw = VM.pool_raw
        miss_key = f"{dates[7]:%Y%m%d}"
        VM.pool_raw = lambda kind, d: (None if d == miss_key else base_raw(kind, d))
        samples, sdays, miss = VM.build_samples(dt.date(2026, 11, 13))
        assert f"{dates[7]:%Y-%m-%d}" in miss
        assert sdays == dates[8:] and samples == []        # 尾段不足 3 日 → 无样本，不落伪负例
        VM.pool_raw = base_raw
    finally:
        _vane_model_restore(VM, VC, orig, saved, tmp)
    print("PASS round3 vane model space")


def test_round3_ziyang_guards():
    """ziyang：续训标签已发布水位；登记被拒不落榜单快照。"""
    import tempfile
    from pathlib import Path

    import ziyang.config as ZC
    import ziyang.ledger as ZL
    from ziyang import scorer as ZS

    with tempfile.TemporaryDirectory() as td:
        a, b = Path(td) / "seat.csv", Path(td) / "zcl.csv"
        a.write_text("交易日期,股票代码,买入金额,卖出金额\n2026-11-20,600000,1,0\n",
                     encoding="utf-8-sig")
        b.write_text("交易日期,股票代码,买入金额,卖出金额\n2026-11-18,600000,1,0\n",
                     encoding="utf-8-sig")
        keep = (ZC.SEAT_TRADES_CSV, ZS._zcl_csv)
        ZC.SEAT_TRADES_CSV = str(a)
        ZS._zcl_csv = lambda: str(b)     # 2026-12-02 复审 B-4：路径改为运行时函数
        try:
            assert ZS._labels_covered_through() == "2026-11-18"    # 两份里较早的那份
            b.write_text("broken", encoding="utf-8")
            assert ZS._labels_covered_through() == ""              # 一份读坏 = 标签不可信
        finally:
            ZC.SEAT_TRADES_CSV = keep[0]
            ZS._zcl_csv = keep[1]

        snaps = []
        keep = (ZL.persist_ranking, ZC.LEDGER_CSV, ZL.now_cn)
        ZL.persist_ranking = lambda d, ranked: snaps.append((d, len(ranked)))
        ZC.LEDGER_CSV = str(Path(td) / "ledger.csv")
        try:
            pred = {"code": "600001", "name": "甲", "score": 1.0}
            assert ZL.register(dt.date(2026, 11, 20), [pred],
                               ranked=[pred]).endswith("登记 1 条预判")
            assert len(snaps) == 1
            # 跨零点重跑：不是「当日」，登记被拒 → 台账与榜单都不动
            ZL.now_cn = lambda: dt.datetime(2026, 11, 21, 10, 0)
            msg = ZL.register(dt.date(2026, 11, 20), [dict(pred, code="600002")],
                              regen_same_day=True, ranked=[pred])
            assert "拒绝覆写" in msg and len(snaps) == 1
        finally:
            ZL.persist_ranking, ZC.LEDGER_CSV, ZL.now_cn = keep

    # 日K增量拼接：全空列不得触发 pandas 弃用警告（2026-11-24 一次运行刷 283 条，
    # 占日志 98%）。触发形态=新拉片段带同名的 object 型全空列，旧段同列是实值
    import warnings
    from ziyang import seatdata as ZSD
    from ziyang import scorer as ZS2
    have = pd.DataFrame({"date": ["2026-11-10", "2026-11-11"], "close": 1.0,
                         "amount": 2.0, "turnover": 3.0, "pct": np.nan})
    have["pct"] = have["pct"].astype(object)
    add = pd.DataFrame({"date": ["2026-11-11", "2026-11-12"], "close": 1.0,
                        "amount": None, "turnover": None})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        merged = ZSD._splice_bars(have, add)
    assert not caught, [str(w.message)[:60] for w in caught]
    assert list(merged.columns) == list(have.columns) and len(merged) == 4
    assert merged["amount"].dtype == np.float64 and merged["pct"].isna().all()
    # 上一代 booster 归档名保留 .json 扩展名（xgboost 按扩展名选加载格式）
    assert ZS2._prev_xgb_path().endswith(".prev.json")
    print("PASS round3 ziyang guards")


def test_round4_optimization_equivalences():
    """第四轮调优：所有热点重写与原口径逐值等价，且覆盖快速路径边界。"""
    # 风向标：共享窗口视图 vs 原逐行计算（B/span/市场高度/行业共振/高度趋势）。
    from vane import model as VM
    days = [dt.date(2026, 1, 5) + dt.timedelta(days=i) for i in range(7)]
    codes = ["600001", "600002", "600003", "600004"]
    pools = {}
    for i, day in enumerate(days):
        pools[day] = {}
        for j, code in enumerate(codes):
            if j == 0 or (i + j) % 2 == 0:
                pools[day][code] = {
                    "code": code, "name": f"票{j}", "amount": 8e7 + j,
                    "fund": 1.6e8 + j, "fbt": "0931", "ltsz": 5e9 + j,
                    "close": 12.34 + j, "industry": f"行业{j % 2}",
                    "lianban": 1 + (i + j) % 5,
                }
    view = VM._pool_view(days, pools)
    for i, day in enumerate(days):
        for code, prow in pools[day].items():
            legacy = VM._feature_row(code, prow, i, days, pools)
            optimized = VM._feature_row(code, prow, i, days, pools, view)
            assert optimized == legacy, (day, code, optimized, legacy)

    # 题材：Counter 增量滚动窗口 vs 原「整表过滤 + 标签并集」实现。
    from ziyang import themed as TH
    ev = pd.DataFrame([
        {"date": "2026-01-01", "code": "600001", "tags": ["A", "B"]},
        {"date": "2026-01-01", "code": "600002", "tags": ["B"]},
        {"date": "2026-01-15", "code": "600001", "tags": ["B", "C"]},
        {"date": "2026-03-01", "code": "600001", "tags": ["C"]},
        {"date": "2026-03-01", "code": "600002", "tags": []},
        {"date": "2026-05-01", "code": "600001", "tags": ["D"]},
    ])
    optimized = TH._rolling_tag_unions(ev)
    expected = {}
    for d, de in ev.groupby("date", sort=True):
        for win in TH._WINDOWS:
            lo = (dt.date.fromisoformat(d) - dt.timedelta(days=win)).isoformat()
            hist = ev[(ev["date"] >= lo) & (ev["date"] < d)]
            for code in de["code"]:
                tags = set()
                for old_tags in hist.loc[hist["code"] == code, "tags"]:
                    tags |= set(old_tags)
                expected[(d, code, win)] = tags
    assert optimized == expected

    # 日期二分：覆盖首个/中间/缺口/末尾之后，与原线性查找全量一致。
    from ziyang import poolmodel as PM
    stock = {"dates": ["2026-01-01", "2026-01-03", "2026-01-08", "2026-02-01"]}
    probes = ["2025-12-31", "2026-01-01", "2026-01-02", "2026-01-03",
              "2026-01-07", "2026-02-01", "2026-02-02"]
    for probe in probes:
        legacy = next((i for i, d in enumerate(stock["dates"]) if d > probe), None)
        assert PM._next_bar(stock, probe) == legacy

    # 日K定位：字符串/日期对象混合、最新日快速路径、历史日与缺失日均正确。
    from ziyang import seatdata as SD
    from ziyang.scorer import market_zt_touch_count
    bars = pd.DataFrame({
        "date": [dt.date(2026, 1, 1), "2026-01-02", "2026-01-05"],
        "close": [10.0, 10.0, 11.0], "high": [10.5, 10.8, 11.0]})
    assert SD.idx_on(bars, dt.date(2026, 1, 5)) == 2
    assert SD.idx_on(bars, dt.date(2026, 1, 2)) == 1
    assert SD.idx_on(bars, dt.date(2026, 1, 3)) is None
    assert market_zt_touch_count({"600001": bars}, dt.date(2026, 1, 5)) == 1.0
    assert market_zt_touch_count({"600001": bars}, dt.date(2026, 1, 2)) == 0.0
    print("PASS round4 optimization equivalences")


@_tmp_turnover_dir
def test_vane_turn_gate():
    """风向标换手门槛（2026-11-25 用户规则）：本轮（涨停日+断板日）至少 3 个交易日
    换手≥10% 才占名额，不设上限。断板日换手从日K补，只在判定取决于它时才取；
    取不到的日子记「缺」、不当成 0，也不因此放行。"""
    import shutil
    import tempfile

    import data_source as DS
    import vane
    import vane.config as VC
    import vane.engine as VE
    import vane.ledger as VL
    import vane.report as VR
    import vane.screen as VS
    import vane.turnover as VT
    from datasources import kline as K

    keep_mode = VC.TURN_GATE_MODE
    VC.TURN_GATE_MODE = "hard"                 # 本用例验证 2026-11-25 旧行为
    # ── 1) 纯函数层：门槛外的行永远不占名额，进落选观察 ──
    rows = [{"code": "600001", "B": 4, "span": 4, "breaks": 0, "seal_ratio": 9.0, "fbt": "0925"},
            {"code": "600002", "B": 5, "span": 5, "breaks": 0, "seal_ratio": 1.0, "fbt": "0930"}]
    picks, bench = VE.select([dict(rows[0], turn_ok=False), rows[1]], 3, (4, 5), gate="hard")
    assert [r["code"] for r in picks] == ["600002"]       # 启发式排第一的 4 连板被挡下
    assert [r["code"] for r in bench] == ["600001"]

    # ── 2) 编排层：四只 4 板票对照 ──
    dates = ([dt.date(2026, 11, x) for x in range(2, 7)]
             + [dt.date(2026, 11, x) for x in range(9, 14)])
    iso = [d.isoformat() for d in dates]

    def raw(code, name, hs, lb=1):
        return {"c": code, "n": name, "p": 12340, "zdp": 9.97, "amount": 8e7,
                "hs": hs, "lbc": lb, "fbt": 93100, "fund": 1.6e8,
                "hybk": "测试业", "ltsz": 5e9}

    #   甲一 [6,7,8,9] 换手全低（2%）  → 4天4板，高换手 0/4：门槛外
    #   乙二 [5,6,8,9] 换手 12/11/3/3  → 5天4板断1，已知 2 天，断板日(idx 7)取到 15% → 过线
    #   丙三 [5,6,8,9] 换手 12/11/3/3  → 同形态，断板日取不到 → 2/5（缺 1 天）：门槛外
    #   丁四 [6,7,8,9] 换手 20/30/12/5 → 4天4板，高换手 3/4：凭涨停日即过线，不取日K
    spec = {"600001": ([6, 7, 8, 9], [2.0] * 4, "甲一"),
            "600002": ([5, 6, 8, 9], [12.0, 11.0, 3.0, 3.0], "乙二"),
            "600003": ([5, 6, 8, 9], [12.0, 11.0, 3.0, 3.0], "丙三"),
            "600004": ([6, 7, 8, 9], [20.0, 30.0, 12.0, 5.0], "丁四")}
    pools: dict = {}
    for code, (idxs, hss, name) in spec.items():
        for k, (i, hs) in enumerate(zip(idxs, hss)):
            pools.setdefault(iso[i], []).append(raw(code, name, hs, k + 1))
    pools_ymd = {k.replace("-", ""): v for k, v in pools.items()}
    calls: list = []
    fake_need: list = []

    def fake_daily_turnover(code, start, end, need=None, defer_write=False):
        calls.append(code)
        fake_need.append(list(need or []))
        return {iso[7]: 15.0} if code == "600002" else {}

    keep = (VS.pool_raw, VS.trade_calendar, VS.daily_turnover)
    VS.trade_calendar = lambda: dates
    VS.pool_raw = lambda kind, d: (pools_ymd.get(d) if kind == "zt" else [])
    VS.daily_turnover = fake_daily_turnover
    try:
        res = VS.scan(dt.date(2026, 11, 13))
        assert "error" not in res, res.get("error")
        by = {r["code"]: r for r in res["rows"]}
        assert by["600001"]["turn_ok"] is False and by["600001"]["turn_hi"] == 0
        assert by["600004"]["turn_ok"] is True and by["600004"]["turn_hi"] == 3
        assert by["600004"]["turn_seq"] == "20.0|30.0|12.0|5.0"
        assert by["600004"]["turn_max"] == 30.0                 # 不设上限
        assert by["600002"]["turn_ok"] is True and by["600002"]["turn_hi"] == 3
        assert by["600002"]["turn_seq"] == "12.0|11.0|15.0|3.0|3.0"   # 断板日补在原位
        assert by["600003"]["turn_ok"] is False and by["600003"]["turn_miss"] == 1
        assert by["600003"]["turn_seq"] == "12.0|11.0|—|3.0|3.0"
        # 只为「有缺日的票」取数，且把缺的是哪几天告诉取数层
        assert sorted(calls) == ["600002", "600003"]            # 甲一/丁四无缺日，不取
        assert fake_need == [[iso[7]], [iso[7]]]
        assert [p["code"] for p in res["picks"]] == ["600004", "600002"]
        assert [r["code"] for r in res["bench"]] == ["600001", "600003"]
        assert all(r["turn_ok"] is False for r in res["bench"])
        # 涨停池各行换手率已写进本地换手库（零网络积累）
        assert VT._read_day(iso[9]).get("600004") == 5.0
    finally:
        VS.pool_raw, VS.trade_calendar, VS.daily_turnover = keep

    # ── 3) 断板日换手取数：在线两源互备、本地库优先、源不可用即熔断、紫阳缓存兜底 ──
    keep_k = (K._http_get_json, K.ak)
    K._http_get_json = lambda url, params, **kw: {
        "klines": ["2026-11-24,1,2,3,4,5,6,7,8,9,1.52", "2026-11-23,1,2,3,4,5,6,7,8,9,-"]}

    def _boom(*a, **k):
        raise ConnectionError("Remote end closed connection without response")

    class _FakeAK:
        @staticmethod
        def stock_zh_a_daily(symbol, start_date, end_date, adjust):
            return pd.DataFrame({"date": ["2026-11-20", "2026-11-23", "2026-11-24"],
                                 "turnover": [0.139449, float("nan"), 0.103789]})
    try:
        assert K.fetch_turnover("600001", dt.date(2026, 11, 20),
                                dt.date(2026, 11, 24)) == {"2026-11-24": 1.52}
        K._http_get_json, K.ak = _boom, _FakeAK             # 东财断连 → 新浪自带换手率
        got = K.fetch_turnover("603030", dt.date(2026, 11, 20), dt.date(2026, 11, 24))
        assert {d: round(v, 4) for d, v in got.items()} == {
            "2026-11-20": 13.9449, "2026-11-24": 10.3789}   # 缺失日不进结果
    finally:
        K._http_get_json, K.ak = keep_k

    tmp2 = tempfile.mkdtemp()
    keep = (DS.fetch_turnover, VT._baostock_turnover, VC.TURNOVER_DIR, VT._ZIYANG_BARS)
    VC.TURNOVER_DIR = os.path.join(tmp2, "turnover")
    VT._MEMO.clear()
    VT._DEAD.clear()
    net: list = []

    def fake_online(code, s, e):
        net.append(code)
        return {"2026-11-10": 12.0}
    DS.fetch_turnover = fake_online
    VT._baostock_turnover = lambda code, s, e: {}
    d10, d11, d12 = (dt.date(2026, 11, x) for x in (10, 11, 12))
    try:
        VT.record("2026-11-11", {"600009": 3.5, "600010": None})   # 非数值不写
        VT.record("2026-11-11", {"600009": 4.5})                    # 幂等合并
        assert VT._read_day("2026-11-11") == {"600009": 4.5}
        assert VT.daily_turnover("600009", d10, d12, ["2026-11-11"]) == {"2026-11-11": 4.5}
        assert net == []                                             # 本地有 → 不联网
        got = VT.daily_turnover("600009", d10, d12, ["2026-11-10", "2026-11-11"])
        assert got == {"2026-11-10": 12.0, "2026-11-11": 4.5} and net == ["600009"]
        assert VT._read_day("2026-11-10") == {"600009": 12.0}        # 取到即入库
        VT._MEMO.clear()
        VT.daily_turnover("600009", d10, d12, ["2026-11-10"])
        assert net == ["600009"]                                     # 第二次走本地
        DS.fetch_turnover = lambda code, s, e: {}                    # 在线源答了但该股无数据
        VT._ZIYANG_BARS = {"600777": pd.DataFrame({"date": ["2026-11-12"], "turnover": [7.25]})}
        VT._MEMO.clear()
        VT._DEAD.clear()
        for code in ("600888", "600999"):
            assert VT.daily_turnover(code, d12, d12, ["2026-11-12"]) == {}
        # 空结果但源正常应答 → 不计失败、不熔断（2026-12-01：一次空结果就熔断整源
        # 会让一只冷门票污染全市场的断板日换手取数）
        assert VT._DEAD == {}, VT._DEAD
        assert VT.daily_turnover("600777", d12, d12, ["2026-11-12"]) == {"2026-11-12": 7.25}
        for day in ("2026-11-01", "2026-11-02", "2026-11-03"):
            VT.record(day, {"600009": 1.0})
        VT.prune(keep=4)
        files = sorted(os.listdir(VC.TURNOVER_DIR))
        assert len(files) == 4 and files[0] == "2026-11-03.csv"
    finally:
        DS.fetch_turnover, VT._baostock_turnover, VC.TURNOVER_DIR, VT._ZIYANG_BARS = keep
        VT._MEMO.clear()
        VT._DEAD.clear()
        shutil.rmtree(tmp2, ignore_errors=True)

    # ── 4) 台账留痕 + 主报告区块 + 独立报告 ──
    tmp = tempfile.mkdtemp()
    keep = (VC.LEDGER_CSV, VC.LAST_SCAN_JSON, VC.REPORT_TXT)
    VC.LEDGER_CSV = os.path.join(tmp, "ledger.csv")
    VC.LAST_SCAN_JSON = os.path.join(tmp, "last_scan.json")
    VC.REPORT_TXT = os.path.join(tmp, "report.txt")
    try:
        day = dt.date(2026, 11, 13)
        picks = [dict(r, rank=i + 1, group="4to5") for i, r in enumerate(res["picks"])]
        assert "登记 2 条" in VL.register(day, picks, regen_same_day=False)
        got = {r["code"]: r for r in VL.rows_for(day)}
        assert got["600002"]["turn_hi"] == "3" and got["600002"]["turn_days"] == "5"
        assert got["600002"]["turn_seq"] == "12.0|11.0|15.0|3.0|3.0"
        VL.mark_scanned(day, 2, 0, gated=[{"code": "600003", "name": "丙三",
                                           "label": "5天4板断1", "B": 4,
                                           "turn_hi": 2, "turn_days": 5, "turn_miss": 1}])
        assert VL.scanned_on(day)["gated"][0]["code"] == "600003"
        lines = vane.section_lines(day)
        txt = "\n".join(lines)
        assert "高换手 3/4 天" in txt and "高换手 3/5 天" in txt
        assert "换手门槛外" in txt and "600003 丙三" in txt and "2/5 天" in txt
        assert not any("600001" in ln for ln in lines)     # 只列 last_scan 里登记的门槛外票
        out = VR.render(res)
        assert "换手门槛：本轮（涨停日+断板日）至少 3 个交易日换手" in out
        assert "▎换手门槛外" in out and "600001 甲一" in out
        assert "本轮换手% 20.0→30.0→12.0→5.0" in out
    finally:
        VC.LEDGER_CSV, VC.LAST_SCAN_JSON, VC.REPORT_TXT = keep
        VC.TURN_GATE_MODE = keep_mode
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS vane turn gate")


def test_vane_turn_gate_off_mode():
    """2026-12-02 起默认 off：换手未达标不占名额、不剔除，候选池保持非空。"""
    import vane.config as VC
    import vane.engine as VE

    keep = VC.TURN_GATE_MODE
    VC.TURN_GATE_MODE = "off"
    try:
        rows = [{"code": "600001", "B": 4, "span": 4, "breaks": 0,
                 "seal_ratio": 9.0, "fbt": "0925", "turn_ok": False},
                {"code": "600002", "B": 5, "span": 5, "breaks": 0,
                 "seal_ratio": 1.0, "fbt": "0930", "turn_ok": True}]
        picks, bench = VE.select(rows, 3, (4, 5), gate=VC.TURN_GATE_MODE)
        assert [r["code"] for r in picks] == ["600002", "600001"] and not bench
    finally:
        VC.TURN_GATE_MODE = keep
    print("PASS vane turn gate off mode")


def test_vane_turnover_breaker_granularity():
    """换手取数的熔断粒度（2026-12-01 修复）：一只冷门票不得污染全市场。

    旧行为：_online_turnover 吞异常返回 {}，daily_turnover 见空即把整源写进
    **进程级全局**的 _DEAD ——此后所有在线补取全部跳过。实测 3 只票（第 2 只
    当日无换手数据）：票1 正常、票2 空、**票3（正常）也被跳过**，在线源只被
    调用 2 次（应为 3）。后果：vane/screen._turn_stats 对每只候选补断板日换手
    时，后面的候选全取不到 → turn_ok 门槛（TURN_GATE_DAYS=3）按残缺数据判定
    → 候选被误挡。

    新行为：①「源正常应答但该股无数据」不算失败、更不熔断；②真正源故障连续
    失败 DEAD_STREAK_MAX 次才熔断。
    """
    import shutil
    import tempfile

    import data_source as DS
    import vane.config as VC
    import vane.turnover as VT

    tmp = tempfile.mkdtemp()
    keep = (DS.fetch_turnover, VT._baostock_turnover, VC.TURNOVER_DIR,
            VT._ZIYANG_BARS)
    VC.TURNOVER_DIR = os.path.join(tmp, "turnover")
    VT._ZIYANG_BARS = {}
    VT._MEMO.clear()
    VT._DEAD.clear()
    calls: list = []

    def fake_online(code, s, e):
        calls.append(code)
        if code == "600002":
            return {}                      # 冷门票：源正常应答但该股无数据
        return {"2026-11-10": 12.0}

    DS.fetch_turnover = fake_online
    VT._baostock_turnover = lambda code, s, e: {}
    d10, d12 = dt.date(2026, 11, 10), dt.date(2026, 11, 12)
    try:
        # ── 1) 3 只票，第 2 只无数据：第 3 只仍必须取到换手 ──
        assert VT.daily_turnover("600001", d10, d12, ["2026-11-10"]) == {"2026-11-10": 12.0}
        assert VT.daily_turnover("600002", d10, d12, ["2026-11-10"]) == {}
        assert VT.daily_turnover("600003", d10, d12, ["2026-11-10"]) == {"2026-11-10": 12.0}
        assert calls == ["600001", "600002", "600003"], calls
        assert VT._DEAD == {}, VT._DEAD    # 冷门票不熔断整源

        # ── 2) 真故障：连续 3 次才熔断，且熔断后不再白等 ──
        VT._MEMO.clear()
        VT._DEAD.clear()
        calls.clear()

        def _boom(code, s, e):
            calls.append(code)
            raise ConnectionError("源不可达")

        DS.fetch_turnover = _boom
        for i in range(5):
            VT._MEMO.clear()
            VT.daily_turnover(f"60010{i}", d12, d12, ["2026-11-12"])
        assert len(calls) == VT.DEAD_STREAK_MAX, calls     # 熔断后不再逐只白等
        assert VT._DEAD.get("online", 0) == VT.DEAD_STREAK_MAX, VT._DEAD

        # ── 3) 源恢复：连续失败计数清零，源重新可用 ──
        VT._MEMO.clear()
        VT._DEAD.clear()
        DS.fetch_turnover = fake_online
        VT.daily_turnover("600001", d10, d12, ["2026-11-10"])
        assert VT._DEAD == {}, VT._DEAD
    finally:
        DS.fetch_turnover, VT._baostock_turnover, VC.TURNOVER_DIR, VT._ZIYANG_BARS = keep
        VT._MEMO.clear()
        VT._DEAD.clear()
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS vane turnover breaker granularity")


def test_fetch_turnover_mixed_source_failure_propagates():
    """换手取数：混合组合（一级无数据 + 二级故障）必须上抛并计入熔断。

    2026-12-02 复审 B-3：fetch_turnover 此前用**一个 `answered` 布尔**混着表达
    「源正常应答（该股无数据）」与「源真故障」两件事 →
      东财抛 EmptyDataError（源正常、该股无数据）→ answered=True
      新浪抛网络故障 → 因 `not answered` 不成立 → **返回 {} 而不抛**
    上层收到 {} 当成「源正常但该股无数据」→ **不计入熔断计数** → 熔断永不触发。
    即「只有源故障才计数」这条口径此前只在「两级源都故障」时成立。

    本用例钉住三件事：
      ① 一级 EmptyDataError + 二级真故障 → **必须上抛**（不得静默返回 {}）；
      ② 两级都 EmptyDataError → 返回 {}（源健康、该股无数据，不算故障）；
      ③ 上抛后调用方的熔断连续失败计数**必须 +1**（否则熔断形同虚设）。
    """
    import shutil
    import tempfile

    import datasources.kline as K
    import data_source as DS
    import vane.config as VC
    import vane.turnover as VT
    from datasources.http import EmptyDataError

    keep = (K._turnover_em, K._turnover_sina)
    d0, d1 = dt.date(2026, 11, 10), dt.date(2026, 11, 12)
    try:
        # ── ① 一级「无数据」+ 二级「真故障」→ 必须上抛 ──
        def _em_empty(code, s, e):
            raise EmptyDataError(f"东财无 {code} 的换手数据")

        def _sina_boom(code, s, e):
            raise ConnectionError("新浪源不可达")

        K._turnover_em, K._turnover_sina = _em_empty, _sina_boom
        try:
            K.fetch_turnover("600001", d0, d1)
            raise AssertionError("混合组合必须上抛（不得静默返回 {}）")
        except EmptyDataError:
            raise AssertionError("混合组合应上抛**真故障**，不是 EmptyDataError")
        except ConnectionError:
            pass

        # ── ② 两级都「无数据」→ 返回 {}（源健康，不算故障）──
        K._turnover_em, K._turnover_sina = _em_empty, _em_empty
        assert K.fetch_turnover("600001", d0, d1) == {}

        # ── ③ 上抛后调用方的熔断计数必须 +1（否则熔断永远不触发）──
        tmp = tempfile.mkdtemp()
        keep2 = (DS.fetch_turnover, VT._baostock_turnover, VC.TURNOVER_DIR,
                 VT._ZIYANG_BARS)
        VC.TURNOVER_DIR = os.path.join(tmp, "turnover")
        VT._ZIYANG_BARS = {}
        VT._MEMO.clear()
        VT._DEAD.clear()
        DS.fetch_turnover = lambda code, s, e: (_ for _ in ()).throw(
            ConnectionError("源不可达"))
        VT._baostock_turnover = lambda code, s, e: {}
        try:
            VT.daily_turnover("600001", d0, d1, ["2026-11-10"])
            assert VT._DEAD.get("online", 0) == 1, VT._DEAD
        finally:
            DS.fetch_turnover, VT._baostock_turnover, VC.TURNOVER_DIR, VT._ZIYANG_BARS = keep2
            VT._MEMO.clear()
            VT._DEAD.clear()
            shutil.rmtree(tmp, ignore_errors=True)
    finally:
        K._turnover_em, K._turnover_sina = keep
    print("PASS fetch_turnover mixed source failure propagates")


def test_turnover_format_drift_counts_as_source_failure():
    """换手源三态区分（复审#9/#4/#6）。

    - 列数漂移（非空 klines 零行结构合法）/ 全 nan/inf（结构合法但零有限值）
      → 源故障 RuntimeError，计入熔断；
    - klines 缺失/为空、或结构合法但 f61 全为 "-" 停牌占位（整段停牌）
      → 健康无数据 EmptyDataError，**不计故障**（复审#4 修正此前误判）。
    """
    import shutil
    import tempfile

    import datasources.kline as K
    import vane.config as VC
    import vane.turnover as VT
    from datasources.http import EmptyDataError

    d0, d1 = dt.date(2026, 11, 10), dt.date(2026, 11, 12)
    keep_http = K._http_get_json
    try:
        # ① 非空 klines、列数漂移（全行 < 11 列）→ 源故障，不是 EmptyDataError
        K._http_get_json = lambda url, params, **kw: {
            "klines": ["2026-11-10,1,2,3,4,5", "2026-11-11,1,2,3,4,5"]}
        try:
            K._turnover_em("600001", d0, d1)
            raise AssertionError("格式漂移应抛源故障")
        except EmptyDataError:
            raise AssertionError("格式漂移不得判成健康无数据")
        except RuntimeError:
            pass
        # ② 非空 klines、结构合法（11 列）但 f61 全为 "-" 停牌占位 → 整段停牌，
        #    合法但无数据（EmptyDataError），**不计源故障**（复审#4 修正：此前
        #    把全停牌误判为格式漂移 → 累积在线源熔断）
        K._http_get_json = lambda url, params, **kw: {
            "klines": ["2026-11-10,1,2,3,4,5,6,7,8,9,-",
                       "2026-11-11,1,2,3,4,5,6,7,8,9,-"]}
        try:
            K._turnover_em("600001", d0, d1)
            raise AssertionError("全停牌应抛 EmptyDataError")
        except RuntimeError:
            raise AssertionError("全停牌（f61 全 '-'）不得判成源故障/格式漂移")
        except EmptyDataError:
            pass
        # ②b 结构合法、f61 全为 nan/inf（可解析但非有限）→ 数值污染＝源故障
        #     （复审#6：math.isfinite 过滤后零有限值，按格式漂移计熔断）
        for bad in ("nan", "inf"):
            K._http_get_json = lambda url, params, **kw: {
                "klines": [f"2026-11-10,1,2,3,4,5,6,7,8,9,{bad}",
                           f"2026-11-11,1,2,3,4,5,6,7,8,9,{bad}"]}
            try:
                K._turnover_em("600001", d0, d1)
                raise AssertionError("全非有限值应抛源故障")
            except EmptyDataError:
                raise AssertionError("nan/inf 污染不得判成健康无数据")
            except RuntimeError:
                pass
        # ③ klines 缺失/为空 → 仍是健康无数据（EmptyDataError），没改坏
        for payload in ({"klines": []}, {}):
            K._http_get_json = lambda url, params, **kw: payload
            try:
                K._turnover_em("600001", d0, d1)
                raise AssertionError("空 klines 应抛 EmptyDataError")
            except EmptyDataError:
                pass
    finally:
        K._http_get_json = keep_http

    # ④ 全链：两源都格式漂移 → daily_turnover 的 online 连续失败计数 +1；
    #    对照：两源都健康无数据 → 计数清零（不熔断）
    class _DriftAK:
        @staticmethod
        def stock_zh_a_daily(symbol, start_date, end_date, adjust):
            return pd.DataFrame({"date": ["2026-11-10"],
                                 "turnover": [float("nan")]})

    class _EmptyAK:
        @staticmethod
        def stock_zh_a_daily(symbol, start_date, end_date, adjust):
            return pd.DataFrame({"date": [], "turnover": []})

    tmp = tempfile.mkdtemp()
    keep = (K._http_get_json, K.ak, VT._baostock_turnover, VC.TURNOVER_DIR,
            VT._ZIYANG_BARS)
    VC.TURNOVER_DIR = os.path.join(tmp, "turnover")
    VT._ZIYANG_BARS = {}
    VT._baostock_turnover = lambda code, s, e: {}
    VT._MEMO.clear()
    VT._DEAD.clear()
    try:
        K._http_get_json = lambda url, params, **kw: {
            "klines": ["2026-11-10,1,2,3,4,5"]}
        K.ak = _DriftAK
        VT.daily_turnover("600001", d0, d1, ["2026-11-10"])
        assert VT._DEAD.get("online", 0) == 1, VT._DEAD
        # 健康无数据：东财空 klines + 新浪空表 → {} 且计数清零
        VT._MEMO.clear()
        K._http_get_json = lambda url, params, **kw: {"klines": []}
        K.ak = _EmptyAK
        got = VT.daily_turnover("600002", d0, d1, ["2026-11-10"])
        assert got == {}, got
        assert "online" not in VT._DEAD, VT._DEAD
    finally:
        K._http_get_json, K.ak, VT._baostock_turnover, VC.TURNOVER_DIR, VT._ZIYANG_BARS = keep
        VT._MEMO.clear()
        VT._DEAD.clear()
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS turnover format drift counts as source failure")


def test_turnover_sina_schema_and_finite_gaps():
    """新浪换手 schema/有限值漏口（复审#6）。

    - 非空 DataFrame 缺 turnover 列 → 格式漂移 RuntimeError（此前 EmptyDataError
      被当健康无数据清熔断）；空表缺列仍是 EmptyDataError。
    - inf 此前经 `v == v` 漏进结果 → 现按 math.isfinite 过滤；全 inf → 源故障。
    """
    import datasources.kline as K
    from datasources.http import EmptyDataError

    d0, d1 = dt.date(2026, 11, 10), dt.date(2026, 11, 12)
    keep_ak = K.ak

    class _MissingColAK:
        @staticmethod
        def stock_zh_a_daily(symbol, start_date, end_date, adjust):
            return pd.DataFrame({"date": ["2026-11-10"], "close": [10.0]})

    class _EmptyMissingColAK:
        @staticmethod
        def stock_zh_a_daily(symbol, start_date, end_date, adjust):
            return pd.DataFrame({"date": [], "close": []})

    class _InfAK:
        @staticmethod
        def stock_zh_a_daily(symbol, start_date, end_date, adjust):
            return pd.DataFrame({"date": ["2026-11-10", "2026-11-11"],
                                 "turnover": [float("inf"), 0.25]})

    class _AllInfAK:
        @staticmethod
        def stock_zh_a_daily(symbol, start_date, end_date, adjust):
            return pd.DataFrame({"date": ["2026-11-10"],
                                 "turnover": [float("inf")]})

    try:
        # 非空缺列 → 源故障
        K.ak = _MissingColAK
        try:
            K._turnover_sina("600001", d0, d1)
            raise AssertionError("非空缺 turnover 列应抛源故障")
        except EmptyDataError:
            raise AssertionError("非空缺列不得判成健康无数据")
        except RuntimeError:
            pass
        # 空表缺列 → 健康无数据
        K.ak = _EmptyMissingColAK
        try:
            K._turnover_sina("600001", d0, d1)
            raise AssertionError("空表应抛 EmptyDataError")
        except EmptyDataError:
            pass
        # inf 与有限值混合 → 只保留有限值（inf 被过滤）
        K.ak = _InfAK
        got = K._turnover_sina("600001", d0, d1)
        assert got == {"2026-11-11": 25.0}, got
        # 全 inf → 零有限值 → 源故障
        K.ak = _AllInfAK
        try:
            K._turnover_sina("600001", d0, d1)
            raise AssertionError("全 inf 应抛源故障")
        except EmptyDataError:
            raise AssertionError("全 inf 不得判成健康无数据")
        except RuntimeError:
            pass
    finally:
        K.ak = keep_ak
    print("PASS turnover sina schema/finite gaps")


# ============================================================================
# 第二批修复（2026-12-02）的回归测试
# ============================================================================

def test_clock_guards_timezone():
    """时区守卫（第二批 P0-2）：宿主机非北京时区时，15:05/09:15 守卫整体平移 8 小时。

    此前主工程 5 处守卫用裸 dt.datetime.now()（宿主机本地钟），ziyang 侧早已改用
    now_cn()：北京时间 07:05 被判「已收盘」，真盘中（10:00）盘中保护**不触发**
    → 盘中快照被当收盘数据落盘。现在统一走 clock.now_cn()，且守卫接受注入的
    now —— 本用例用固定时刻断言，不依赖真实时区与真实时刻。
    """
    import clock
    import config
    from datasources import calendar as CAL
    mk = dt.datetime
    today = dt.date(2026, 12, 2)
    yest = dt.date(2026, 12, 1)
    # ── 盘中保护（pipeline.guard_intraday） ──
    for hh, mm, should_raise in ((7, 5, False), (9, 14, False), (9, 15, True),
                                  (10, 0, True), (14, 50, True), (15, 5, False)):
        now = mk(2026, 12, 2, hh, mm)
        try:
            pipeline.guard_intraday(yest, [today], now=now)
            raised = False
        except RuntimeError:
            raised = True
        assert raised == should_raise, (hh, mm, raised)
    # ── 收盘确认（resolve_trade_date）：07:05 未收盘 → 复盘上一交易日 ──
    cal = [dt.date(2026, 11, 30), yest, today]
    d = CAL.resolve_trade_date(None, calendar=cal, now=mk(2026, 12, 2, 7, 5))
    assert d == yest, d
    d = CAL.resolve_trade_date(None, calendar=cal, now=mk(2026, 12, 2, 15, 4))
    assert d == yest, d
    d = CAL.resolve_trade_date(None, calendar=cal, now=mk(2026, 12, 2, 15, 5))
    assert d == today, d
    # ── 缓存「盘中写入」判定：时间戳按北京时间换算（此前按宿主机本地时区） ──
    tz = clock.cn_tz()
    assert tz is not None, "缺 tzdata → 北京时间换算不可用"
    intraday_ts = mk(2026, 12, 1, 14, 0, tzinfo=tz).timestamp()
    closed_ts = mk(2026, 12, 1, 15, 30, tzinfo=tz).timestamp()
    day = dt.date(2026, 12, 1)
    assert cache_store.is_intraday_cache({"date": day, "ts": intraday_ts}, day)
    assert not cache_store.is_intraday_cache({"date": day, "ts": closed_ts}, day)
    # ── 时段常量的单一事实源 ──
    assert config.AFTER_CLOSE_BUFFER_MINUTES == clock.AFTER_CLOSE_BUFFER_MINUTES
    assert config.INTRADAY_GUARD_START == clock.INTRADAY_GUARD_START
    assert clock.in_intraday_window(mk(2026, 12, 2, 10, 0)) is True
    assert clock.in_intraday_window(mk(2026, 12, 2, 7, 5)) is False
    assert clock.is_after_close(mk(2026, 12, 2, 15, 5)) is True
    print("PASS clock guards (timezone)")


def test_fstore_concurrent_same_target():
    """原子写并发（第二批 P1-4）：确定性临时名 → 并发写同一目标会崩。

    此前 _tmp_of 是确定性的 `x.tmp.txt`：4 线程写同一 target 时，一个写者的
    os.replace 把另一个的 tmp 消费掉（实测 3 个 FileNotFoundError: 'report_latest
    .tmp.txt' -> 'report_latest.txt'），更糟的是可能发布别人写到一半的内容
    ——「原子写防半成品」的保证本身被破坏。现在临时名带 pid+随机后缀。
    """
    import threading
    import tempfile

    import fstore
    with tempfile.TemporaryDirectory() as td:
        target = os.path.join(td, "report_latest.txt")
        errs: list = []

        def _w(i):
            try:
                for _ in range(20):
                    fstore.write_text(target, f"payload-{i}\n" * 50)
            except Exception as e:                             # noqa: BLE001
                errs.append(e)

        ths = [threading.Thread(target=_w, args=(i,)) for i in range(4)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        assert not errs, errs
        with open(target, encoding="utf-8") as f:
            body = f.read()
        # 最终内容完整（整块 payload，不是半截）
        assert body.count("payload-") == 50, body.count("payload-")
        assert body.endswith("\n")
        # 无临时文件残留
        assert not [f for f in os.listdir(td) if ".tmp" in f], os.listdir(td)
        # 扩展名必须保留（xgboost.save_model 按扩展名选格式）
        assert fstore._tmp_of(__import__("pathlib").Path(target)).suffix == ".txt"
    print("PASS fstore concurrent write")


def test_vane_pool_fetch_failure_aborts_registration():
    """池取数失败 ≠ 该日无板（第二批 P0-1）：失败必须整体放弃当日登记。

    取数失败与「合法空池」此前在上层被抹平为同一个 []：窗口内历史日拉失败 →
    本轮板数 B 低估 → 真 4/5 板股不进候选 → 不进**不可改写**的预注册台账，
    且主报告从不渲染 miss_days，读者完全看不出某天池数据缺失。
    """
    import vane
    import vane.ledger as VL
    import vane.screen as VS
    from unittest import mock
    dates = [dt.date(2026, 11, x) for x in range(2, 7)] + \
            [dt.date(2026, 11, x) for x in range(9, 14)]
    iso = [d.isoformat() for d in dates]
    today = dates[-1]
    miss_day = iso[3]                       # 窗口内某个历史日

    def raw(code, name, lb=1):
        return {"c": code, "n": name, "p": 12340, "zdp": 9.97, "amount": 8e7,
                "hs": 500.0, "lbc": lb, "fbt": 93100, "fund": 1.6e8,
                "hybk": "测试业", "ltsz": 5e9}

    pools = {iso[9]: [raw("600001", "甲一", 4)], iso[8]: [raw("600001", "甲一", 3)],
             iso[7]: [raw("600001", "甲一", 2)], iso[6]: [raw("600001", "甲一", 1)]}
    ymd = {k.replace("-", ""): v for k, v in pools.items()}

    def _mk(status):
        def _pool_raw(kind, d):
            if kind == "zt" and d == miss_day.replace("-", ""):
                return None                     # 取数失败
            return ymd.get(d) if kind == "zt" else []
        return _pool_raw

    keep = (VS.pool_raw, VS.parse_pool, VS.trade_calendar, VS.pool_status,
            VS._window_days)
    VS.parse_pool = data_source.parse_pool
    VS._window_days = lambda td, w=20: (dates, True)
    VS.trade_calendar = lambda: dates
    try:
        # ── ① 真故障（error）：整体放弃，不登记 ──
        VS.pool_raw = _mk("error")
        VS.pool_status = lambda kind, d: ("error" if d == miss_day.replace("-", "")
                                          else "ok")
        built = VS.build_rows(today)
        assert built.get("error"), built
        assert miss_day in built["error"], built["error"]
        assert miss_day in built["miss_days"]
        # ── ② 上游明确无数据（nodata，永久不可得）：不放弃，但缺日要留痕 ──
        VS.pool_status = lambda kind, d: ("nodata" if d == miss_day.replace("-", "")
                                          else "ok")
        built = VS.build_rows(today)
        assert not built.get("error"), built
        assert miss_day in built["miss_days"], built["miss_days"]
        assert built["nodata_days"] == [miss_day], built["nodata_days"]
        # ── ③ 主报告必须渲染缺日（此前只落 last_scan.json，从不渲染） ──
        import termstyle as _ts
        with mock.patch.object(VL, "rows_for", return_value=[]), \
             mock.patch.object(VL, "summary", return_value={"n": 0}), \
             mock.patch.object(VL, "scanned_on", return_value={
                 "date": today.isoformat(), "n_picks": 0,
                 "miss_days": 1, "miss_day_list": [miss_day]}):
            block = _ts.strip_ansi("\n".join(vane.section_lines(today)))
        assert "池缺日" in block and miss_day in block, block
        # ── ④ 台账登记行的 note 带上缺日 ──
        VL.register(today, [{"rank": 1, "code": "600001", "name": "甲一",
                              "group": "4to5", "label": "4连板", "B": 4,
                              "span": 4, "breaks": 0, "round_dates": [today.isoformat()]}],
                    note="缺池日 " + miss_day)
        rows = VL.rows_for(today)
        assert rows and miss_day in rows[0]["note"], rows
    finally:
        (VS.pool_raw, VS.parse_pool, VS.trade_calendar) = keep[:3]
        VS.pool_status = keep[3]
        VS._window_days = keep[4]
    print("PASS vane pool fetch failure aborts registration")


def test_outdir_propagation():
    """--out 必须一路透传（第二批 P0-3）：池存档/日历副本/vane/auction 同树。

    此前这些路径各自硬编码 "out"：用 --out D:\\foo 运行时，主流程缓存/台账/报告
    落在 D:\\foo，但风向标换手门槛读的快照仍来自默认 ./out/cache → 取不到换手
    → 候选被「缺数据」误挡在门槛外；池存档也写进另一棵树。

    2026-12-02 复审 B-4 扩面：断言覆盖到 **ziyang 的 fusion / legion /
    profile / scorer / themed** 与 **vane 的 premium_data**。要害是 premium11：
    模型工件走 VC.PREMIUM_MODEL_JSON、**训练数据**此前走 premium_data 的
    硬编码 <ROOT>/out → 两棵树 → 数据与模型分家。
    """
    import inspect
    import tempfile

    import auction.config as AC
    import datasources.calendar as CAL
    import datasources.pools as POOLS
    import outdir
    import research_scan as RS
    import vane.config as VC
    import vane.premium_data as PD
    import ziyang.config as ZC
    import ziyang.fusion as ZFU
    import ziyang.legion as ZLG
    import ziyang.profile as ZPR
    import ziyang.scorer as ZSC
    import ziyang.themed as ZTH
    # 复审#16：不得假设宿主未设 WSD_OUT_DIR——还原到**入口前生效值**而非
    # configure(None)（后者按 env/默认解析，宿主设了 env 时下方断言假失败；
    # 脚本入口还会把后续测试的输出树泄漏回真实 out）。
    prev_out = outdir.current()
    with tempfile.TemporaryDirectory() as td:
        try:
            eff = outdir.configure(td)
            assert eff == td
            assert POOLS.POOL_ARCHIVE.startswith(td), POOLS.POOL_ARCHIVE
            assert CAL.CALENDAR_FILE.startswith(td), CAL.CALENDAR_FILE
            assert VC.DATA_DIR.startswith(td), VC.DATA_DIR
            assert VC.TURNOVER_DIR.startswith(td), VC.TURNOVER_DIR
            assert VC.LEDGER_CSV.startswith(td), VC.LEDGER_CSV
            assert AC.DATA_DIR.startswith(td), AC.DATA_DIR
            assert AC.ARCHIVE_DIR.startswith(td), AC.ARCHIVE_DIR
            assert RS.KLINES.startswith(td), RS.KLINES
            # ── ziyang：画像/台账/融合/军团/题材/知春路标签源，同树 ──
            assert ZC.DATA_DIR.startswith(td), ZC.DATA_DIR
            assert ZC.LEDGER_CSV.startswith(td), ZC.LEDGER_CSV
            assert ZC.PROFILE_JSON.startswith(td), ZC.PROFILE_JSON
            assert ZC.SEAT_TRADES_CSV.startswith(td), ZC.SEAT_TRADES_CSV
            assert ZC.BARS_CACHE_PKL.startswith(td), ZC.BARS_CACHE_PKL
            assert ZC.FUSION_DIR.startswith(td), ZC.FUSION_DIR
            assert ZC.FUSION_PARTNER_DIR.startswith(td), ZC.FUSION_PARTNER_DIR
            assert ZC.ARCHIVE_DIR.startswith(td), ZC.ARCHIVE_DIR
            assert ZC.KAIYUAN_TRADES_CSV.startswith(td), ZC.KAIYUAN_TRADES_CSV
            assert ZFU.fusion_json().startswith(td), ZFU.fusion_json()
            assert ZFU.fusion_report().startswith(td), ZFU.fusion_report()
            assert ZFU.partner_dir().startswith(td), ZFU.partner_dir()
            assert ZLG.legion_json().startswith(td), ZLG.legion_json()
            assert ZLG.relay_raw().startswith(td), ZLG.relay_raw()
            assert ZSC._zcl_csv().startswith(td), ZSC._zcl_csv()
            assert ZTH.feat_csv().startswith(td), ZTH.feat_csv()
            assert ZTH.events_csv().startswith(td), ZTH.events_csv()
            # ── vane premium11：模型工件与训练数据必须同树（B-4 的要害）──
            assert str(PD.premium_dir()).startswith(td), PD.premium_dir()
            assert str(PD.labels_csv()).startswith(td), PD.labels_csv()
            assert str(PD.universe_dir()).startswith(td), PD.universe_dir()
            assert str(PD.minute_dir()).startswith(td), PD.minute_dir()
            assert VC.PREMIUM_MODEL_JSON.startswith(td), VC.PREMIUM_MODEL_JSON
            assert os.path.dirname(VC.PREMIUM_MODEL_JSON) == str(PD.premium_dir()), \
                "premium 模型工件与训练数据必须落在同一目录"
            # ── 结构断言：这些模块不得再有「硬编码 out 相对路径」拼接 ──
            for mod in (ZFU, ZLG, ZPR, ZSC, ZTH, PD):
                src = inspect.getsource(mod)
                assert '"out", "research"' not in src, (mod.__name__, "仍有硬编码 out 路径")
                assert 'C.ROOT, "out"' not in src, (mod.__name__, "仍有硬编码 <ROOT>/out 路径")
            assert outdir.current() == td
        finally:
            outdir.configure(prev_out)      # 还原入口前生效值（env/上层隔离均不破坏）
    assert POOLS.POOL_ARCHIVE == os.path.join(prev_out, "archive", "pools")
    assert VC.DATA_DIR == os.path.join(prev_out, "research", "vane")
    assert AC.DATA_DIR == os.path.join(prev_out, "research", "auction")
    # ziyang 的相对路径基准 = CWD（复审 B-11：此前按 ROOT 解析，与主工程分叉）
    assert ZC.DATA_DIR == os.path.join(os.path.abspath(prev_out), "research", "ziyang"), \
        ZC.DATA_DIR
    print("PASS out_dir propagation")


def test_bypass_sync_failure_visible_in_report():
    """旁路模块失败必须看得见（第二批 P1-6）：报告里不能整节省略。

    此前 pipeline.sync_bypass_modules 的兜底 except 只写 stdout → 交付物
    report_latest.txt 里对应区块直接省略，读者分不清「今天没信号」与「模块挂了」。
    """
    import tempfile

    import pipeline as PL
    import report as rpt
    import termstyle as _ts
    d = dt.date(2026, 12, 1)
    with tempfile.TemporaryDirectory() as td:
        keep = PL._BYPASS_MODULES
        PL._BYPASS_MODULES = (("坏模块", "__不存在的模块_xyz__", False),)
        try:
            PL.sync_bypass_modules(d, out_dir=td)
        finally:
            PL._BYPASS_MODULES = keep
        with open(os.path.join(td, "sync_status.json"), encoding="utf-8") as f:
            st = json.load(f)
        assert st["date"] == d.isoformat(), st
        assert st["modules"]["__不存在的模块_xyz__"]["ok"] is False, st
        # 主报告渲染出失败提示
        txt, _, _ = rpt.write_report([], [], [], d, td, signal_only=True, ctx={})
        with open(txt, encoding="utf-8") as f:
            body = _ts.strip_ansi(f.read())
        assert "旁路模块同步失败" in body, body[:2000]
    print("PASS bypass sync failure visible in report")


def test_analyzer_board_kline_not_serialized():
    """概念板块日K：网络请求不得在全局锁内（第二批 P1-7）。

    此前一个全局锁把 fetch 包在里面 → 8 只 2 板股分属 8 个板块时并发度 1.00
    （实测墙钟 2.41s ≈ 串行下界 2.40s）。用 barrier 判定：4 个不同板块必须
    同时进入 fetch 才过得去（串行化时直接超时）。
    """
    import threading

    import analyzer as AN
    barrier = threading.Barrier(4, timeout=5.0)

    def _fetch(bk):
        barrier.wait()                    # 4 个并发才过得去
        return {"close": [1.0]}

    keep = AN.fetch_board_closes
    AN.fetch_board_closes = _fetch
    ctx: dict = {}
    try:
        ths = [threading.Thread(target=AN._board_kline, args=(ctx, f"bk{i}"))
               for i in range(4)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        assert len(ctx.get("_board_kline") or {}) == 4, ctx
    except threading.BrokenBarrierError:
        raise AssertionError("板块日K被串行化（全局锁内含网络请求）")
    finally:
        AN.fetch_board_closes = keep
    print("PASS analyzer board kline concurrency")


def test_vane_turnover_batch_write():
    """换手库批量落盘（第二批 P1-8）：逐点写盘把当日整表重写一遍。

    实测：先灌 5000 只，再做 8 只 × 20 日的单点回写 = 160 次整表重写 =
    80 万行 I/O。批量接口把同一日的多点合并成一次写入。
    """
    import shutil
    import tempfile

    import vane.config as VC
    import vane.turnover as VT
    tmp = tempfile.mkdtemp()
    keep_dir = VC.TURNOVER_DIR
    keep_write = VT.fstore.write_csv
    calls: list = []
    VC.TURNOVER_DIR = tmp
    VT._DAY_MEMO.clear()
    VT._PENDING.clear()

    def _counting_write(path, cols, rows, **kw):
        calls.append(path)
        return keep_write(path, cols, rows, **kw)

    VT.fstore.write_csv = _counting_write
    try:
        VT.record_many({"2026-12-01": {f"6{i:05d}": 1.0 for i in range(50)}})
        assert len(calls) == 1, calls
        batch = {f"2026-12-{d:02d}": {f"60000{i}": 12.0 for i in range(8)}
                 for d in range(2, 22)}
        calls.clear()
        VT.record_many(batch)
        assert len(calls) == len(batch), (len(calls), len(batch))
        for day, m in batch.items():
            got = VT._read_day(day)
            assert got["600000"] == 12.0 and len(got) == 8, (day, len(got))
        # memo 与文件联动：写入后读到的就是新值
        VT.record_many({"2026-12-02": {"600000": 33.0}})
        assert VT._read_day("2026-12-02")["600000"] == 33.0
    finally:
        VT.fstore.write_csv = keep_write
        VC.TURNOVER_DIR = keep_dir
        VT._DAY_MEMO.clear()
        VT._PENDING.clear()
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS vane turnover batch write")


def test_http_guard_and_sina_https():
    """出站守卫（第二批 P1-9）：新浪端点改 https + 主取数路径接入守卫。

    新浪是快照的二级降级，产物直接驱动候选池与五维评分；此前明文 http 且
    主取数路径不走守卫（中间人可注入任意快照行）。
    """
    import datasources.http as HTTP
    import datasources.spot as SP
    assert SP.SINA_COUNT_URL.startswith("https://"), SP.SINA_COUNT_URL
    assert SP.SINA_LIST_URL.startswith("https://"), SP.SINA_LIST_URL
    # 本机/内网地址必须被拒
    for url in ("http://127.0.0.1/x", "http://localhost/x", "http://10.0.0.1/x",
                "ftp://example.com/x"):
        try:
            HTTP.assert_public_url(url)
            raise AssertionError("应拒绝出站地址: " + url)
        except ValueError:
            pass
    print("PASS http guard + sina https")


def test_http_guard_dns_jitter_retried():
    """出站守卫：DNS 抖动必须在重试循环内（2026-12-02 复审 B-5）。

    此前 `assert_public_url` 在 `_http_get_json` 的**重试循环之外**：
    `socket.getaddrinfo` 一次失败即抛 ValueError → DNS 抖动被挡在重试之外
    （实测：DNS 首失败 → getaddrinfo 只调 1 次、请求 0 次；对照组 DNS 正常、
    请求失败 → 请求 3 次，重试生效）。而 `_host_is_public` 的 docstring 自称
    「DNS 抖动是瞬时故障」——**意图与实现不符**。

    本用例：DNS 首次失败、第二次成功 → 必须重试成功（getaddrinfo ≥2 次）。
    """
    import socket
    import time as _time_mod

    import datasources.http as HTTP

    calls = {"dns": 0, "get": 0}
    real_dns = socket.getaddrinfo
    real_time = HTTP.time
    real_get = HTTP._SESSION.get

    class _TimeShim:
        """只桩掉 sleep（免得测试等 FETCH_SLEEP），其余透传。"""

        @staticmethod
        def sleep(*_a, **_k):
            pass

        @staticmethod
        def time():
            return _time_mod.time()

    def _dns(host, *a, **k):
        calls["dns"] += 1
        if calls["dns"] == 1:
            raise socket.gaierror(8, "nodename nor servname")
        return [(None, None, None, "", ("220.181.38.148", 0))]

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"data": {"klines": ["2026-11-20,1,2,3,4,5"]}}

    def _get(url, **kw):
        calls["get"] += 1
        return _Resp()

    HTTP._DNS_CACHE.clear()
    try:
        socket.getaddrinfo = _dns
        HTTP.time = _TimeShim
        HTTP._SESSION.get = _get
        out = HTTP._http_get_json("https://dns-jitter.example.com/x", {},
                                  referer="https://x/", retries=3)
        assert out == {"klines": ["2026-11-20,1,2,3,4,5"]}, out
        assert calls["dns"] >= 2, calls      # DNS 首失败后确实重试了
        assert calls["get"] == 1, calls      # 只有 DNS 失败那一轮没发请求
    finally:
        socket.getaddrinfo = real_dns
        HTTP.time = real_time
        HTTP._SESSION.get = real_get
        HTTP._DNS_CACHE.clear()
    print("PASS http guard dns jitter retried")


def test_calib_pvalue_df_switch():
    """calib p 值自由度口径（第二批 P1-10）：默认沿用旧口径，开关可切 Student-t。

    calib 与 auction 此前各算各的（正态近似 vs Student-t）：df=22 时 p 低估
    12~37%、df=7 时低估 30~67%，在 q<0.10 的过线门下会误打 ★。但这是**有意
    保留的旧口径**（脚注已披露、逐位一致是既有判读纪律），故默认不切，留开关。

    2026-12-02 复审 B-7：本用例此前**同时**改了 `config.CALIB_PVALUE_DF` 与
    `calib.features.CALIB_PVALUE_DF` 才通过 → **用测试掩盖了开关不可用**
    （calib/features.py 用 `from config import CALIB_PVALUE_DF` 把值定格在导入
    时刻，运行时改 config 无效；而文档口径是「改 config.py 后重跑」）。
    现在 calib/features.py 改为运行时读 `config.CALIB_PVALUE_DF`，故本用例
    **只改 config 那一处**即可观察到切换。
    """
    import config as C
    from calib.features import _p_df
    from calib.stats import two_sided_p
    assert C.CALIB_PVALUE_DF is False, "默认必须沿用旧口径（正态近似）"
    assert _p_df(10) is None
    keep = C.CALIB_PVALUE_DF
    C.CALIB_PVALUE_DF = True
    try:
        # 只改 config.CALIB_PVALUE_DF（不再改 calib.features 的模块属性）
        assert _p_df(10) == 9, _p_df(10)
        assert _p_df(1) is None, "配对日不足 → 退回正态近似"
    finally:
        C.CALIB_PVALUE_DF = keep
    assert _p_df(10) is None, "还原后必须回到正态近似"
    # 正态近似偏乐观：同样 t，Student-t 的 p 更大
    assert two_sided_p(2.0, df=7) > two_sided_p(2.0)
    assert two_sided_p(1.6449, df=7) > 0.10 > two_sided_p(1.6449)
    print("PASS calib p-value df switch")


def test_cache_split_parts():
    """缓存分部件（第二批 P2-13）：spot/bars/results 各写各的 + 旧缓存作废。

    此前整包一个 pkl：只改结果也要把 5000 行快照 + 全部日K 重写一遍，且同一次
    运行内同一文件被读 2~3 次。分文件后各写各的，读侧按部件 memo。
    """
    import tempfile

    import cache_store
    with tempfile.TemporaryDirectory() as td:
        d = dt.date(2026, 12, 1)
        cache_store.save_spot(td, d, pd.DataFrame({"code": ["600001"]}))
        cache_store.save_result(td, d, [{"code": "600001"}], [], [{"code": "600001"}],
                                bars={"600001": pd.DataFrame({"close": [1.0]})})
        files = sorted(os.listdir(os.path.join(td, "cache")))
        assert "20261201.pkl" in files, files
        assert "20261201.spot.pkl" in files, files
        assert "20261201.bars.pkl" in files, files
        got = cache_store.load(td, d)
        assert got["spot"] is not None and got["results"] and got["bars"], got
        assert got["version"] == cache_store.CACHE_VERSION
        # 写结果不动快照（分文件的收益点）
        mtime_before = os.path.getmtime(cache_store.spot_path(td, d))
        cache_store.save_result(td, d, [{"code": "600002"}], [], [],
                                bars={"600001": pd.DataFrame({"close": [1.0]})})
        assert os.path.getmtime(cache_store.spot_path(td, d)) == mtime_before
        assert cache_store.load(td, d)["results"][0]["code"] == "600002"
        # 缓存目录里的日期可枚举（研究脚本按日期找最新缓存）
        assert cache_store.cached_dates(td) == [d]
    print("PASS cache split parts")


def test_doctor_counts_low_price_sealed():
    """封板判定走交易所涨停价（第二批 P1-5）：低价位真封板股不能被漏掉。

    prev=1.03 → 交易所涨停价 1.13 → 涨幅 9.7087% < 9.9%（字面量口径会漏），
    在体检里不算封板 → 假告警「主板快照封板 N 只 vs 池连板股 M 只」。
    """
    spot = pd.DataFrame({"code": ["600001"], "name": ["低价股"], "pct": [9.7087],
                         "close": [1.13], "prev_close": [1.03], "turnover": [0.02]})
    results = [{"code": "600001", "lianban": 2, "vol_ratio": 1.0}]
    warns = pipeline.doctor_check(spot, results, {}, dt.date(2026, 12, 1))
    assert not any("封板" in w for w in warns), warns
    # 反证：真没封板时仍要告警（口径没被改坏）
    flat = spot.assign(close=1.05)
    warns = pipeline.doctor_check(flat, results, {}, dt.date(2026, 12, 1))
    assert any("封板" in w for w in warns), warns
    print("PASS doctor counts low-price sealed")


def test_ziyang_limit_thresholds_single_source():
    """涨停阈值（第二批 P2-11）：ziyang 内部归一 + 源文件里不再有字面量。"""
    from pathlib import Path

    import ziyang.config as ZC
    import ziyang.scorer as ZS
    assert ZC.ZT_GENE_APPROX == 9.5, ZC.ZT_GENE_APPROX
    assert ZC.LIMIT_UP_APPROX == 9.8, ZC.LIMIT_UP_APPROX
    assert ZS._ZT == ZC.ZT_GENE_APPROX, ZS._ZT
    src_screen = Path(ZS.__file__).with_name("screen.py").read_text(encoding="utf-8")
    assert "pc >= 9.5" not in src_screen, "screen.py 仍有涨停阈值字面量"
    assert "C.ZT_GENE_APPROX" in src_screen
    src_scorer = Path(ZS.__file__).read_text(encoding="utf-8")
    assert "_ZT = 9.5" not in src_scorer, "scorer.py 仍有涨停阈值字面量"
    # 复审#16：poolmodel/themed 的残留 9.5/9.8 字面量也接入单一源
    import ziyang.themed as ZTH
    src_pm = Path(ZS.__file__).with_name("poolmodel.py").read_text(encoding="utf-8")
    assert ">= 9.5" not in src_pm, "poolmodel.py 仍有股性阈值字面量"
    assert ZTH._TP_TOUCH_TH == ZC.ZT_GENE_APPROX, ZTH._TP_TOUCH_TH
    assert ZTH._TP_SEAL_TH == ZC.LIMIT_UP_APPROX, ZTH._TP_SEAL_TH
    print("PASS ziyang limit thresholds single source")


def test_research_scan_universe_records():
    """研究宇宙（第二批 P2-14）：5000 行快照不用 iterrows + 输出目录可配。"""
    import inspect
    import tempfile

    import research_scan as RS
    src = inspect.getsource(RS.universe)
    assert ".iterrows(" not in src, "research_scan.universe 仍在用 iterrows"
    with tempfile.TemporaryDirectory() as td:
        d = dt.date(2026, 12, 1)
        cache_store.save_spot(td, d, pd.DataFrame({
            "code": ["600001", "300001", "600002"],
            "name": ["甲", "乙", "ST丙"]}))
        RS.set_out_dir(td)
        try:
            uni = RS.universe()
        finally:
            RS.set_out_dir("out")
        assert ("600001", "甲") in uni, uni
        assert all(not c.startswith("300") for c, _ in uni), uni
        assert all("ST" not in n.upper() for _, n in uni), uni
    print("PASS research_scan universe records")


def test_cache_shard_generation_consistency():
    """分片代际一致性（复审#1）：第二次写失败不得形成「新主文件 + 旧分片」。

    save_spot/save_result 此前先写主文件、后写分片：第二次写失败/进程被杀时
    load() 把新主文件与旧分片合并，cache_is_valid 只看主文件 → 旧快照/旧日K
    被静默当成新缓存复用。现在分片带唯一代际号 gen、主文件是提交点（最后写，
    manifest 记 spot_gen/bars_gen），读端拒收代际不符的分片；主文件缺失 =
    该日从未提交，孤儿分片不认领。
    """
    import tempfile
    from unittest import mock

    import cache_store as CS
    import fstore
    from datasources.spot import cache_is_valid

    d = dt.date(2026, 12, 1)
    real_write = fstore.write_pkl

    def fail_main(path, data):
        if os.path.basename(path) == f"{d:%Y%m%d}.pkl":
            raise OSError("磁盘满（注入）")
        return real_write(path, data)

    with tempfile.TemporaryDirectory() as td:
        # ① 首次写：分片落地、主文件写失败 → 该日未提交，孤儿分片不认领
        with mock.patch.object(fstore, "write_pkl", side_effect=fail_main):
            try:
                CS.save_spot(td, d, pd.DataFrame({"code": ["600001"]}))
                raise AssertionError("主文件写失败应冒泡")
            except OSError:
                pass
        CS._MEMO.clear()                     # 排除 memo 假象，强制从磁盘读
        assert CS.load(td, d) == {}, "孤儿分片不得被当成缓存"
        assert not cache_is_valid(CS.load(td, d), d)

        # ② 正常提交：spot/bars/results 齐全且有效
        CS.save_spot(td, d, pd.DataFrame({"code": ["600001"]}))
        CS.save_result(td, d, [{"code": "600001"}], [], [],
                       bars={"600001": pd.DataFrame({"close": [1.0]})})
        got = CS.load(td, d)
        assert got["spot"] is not None and got["bars"] and got["results"], got
        assert cache_is_valid(got, d)

        # ③ 快照更新：新分片落地、主文件写失败 → 新快照被拒收（触发重拉），
        #    日K 代际未变仍认领，旧结果（旧主文件）保留
        with mock.patch.object(fstore, "write_pkl", side_effect=fail_main):
            try:
                CS.save_spot(td, d, pd.DataFrame({"code": ["600002"]}))
                raise AssertionError("主文件写失败应冒泡")
            except OSError:
                pass
        CS._MEMO.clear()
        got = CS.load(td, d)
        assert got.get("spot") is None, "新分片代际不符必须拒收"
        assert got.get("bars"), "日K代际未变，应仍认领"
        assert got["results"][0]["code"] == "600001", got["results"]
        # fetch_spot 的复用条件 = 有效缓存 + spot 在场 → 此处必须走重拉
        assert not (cache_is_valid(got, d) and got.get("spot") is not None)

        # ④ 结果更新：新日K分片落地、主文件写失败 → 新日K被拒收
        with mock.patch.object(fstore, "write_pkl", side_effect=fail_main):
            try:
                CS.save_result(td, d, [{"code": "600003"}], [], [],
                               bars={"600001": pd.DataFrame({"close": [2.0]})})
                raise AssertionError("主文件写失败应冒泡")
            except OSError:
                pass
        CS._MEMO.clear()
        got = CS.load(td, d)
        assert got.get("bars") is None, "新日K分片代际不符必须拒收"
        assert got["results"][0]["code"] == "600001", got["results"]

        # ⑤ 恢复后正常写：成功提交重新认领分片（没把正常路径改坏）
        CS.save_spot(td, d, pd.DataFrame({"code": ["600009"]}))
        CS.save_result(td, d, [{"code": "600009"}], [], [],
                       bars={"600001": pd.DataFrame({"close": [3.0]})})
        got = CS.load(td, d)
        assert got["spot"] is not None and got["bars"] and got["results"], got
        assert got["results"][0]["code"] == "600009"
    print("PASS cache shard generation consistency")


def test_spot_save_failure_invalidates_commit():
    """快照落盘失败必须使本次提交整体失效（复审#1 生产链）。

    此前 fetch_spot 吞掉 save_spot 异常继续返回 df，pipeline 随后无条件
    save_result，把新结果与旧/缺快照提交成「有效缓存」，下次运行静默复用。
    现在：① save_spot 失败上抛（不再被吞，运行显式失败、保留上次好缓存）；
    ② 残留孤儿分片使 cache_is_valid 拒绝命中（manifest 引用 spot_gen 但分片
    缺失/错代）。穿过真实 fetch_spot → save_spot 链，非仅 load() 孤立断言。
    """
    import tempfile
    from unittest import mock

    import cache_store as CS
    import datasources.spot as SP
    import fstore

    d = dt.date(2026, 12, 1)
    real_write = fstore.write_pkl
    big = pd.DataFrame({"code": [f"6000{i:02d}" for i in range(120)]})

    def fail_spot(path, data):
        if os.path.basename(path) == f"{d:%Y%m%d}.spot.pkl":
            raise OSError("磁盘满（注入 .spot.pkl）")
        return real_write(path, data)

    def fail_main(path, data):
        if os.path.basename(path) == f"{d:%Y%m%d}.pkl":
            raise OSError("磁盘满（注入主文件）")
        return real_write(path, data)

    with tempfile.TemporaryDirectory() as td:
        # 旧的有效缓存（已提交：old 结果 + old 快照）
        CS.save_spot(td, d, pd.DataFrame({"code": ["600000"]}))
        CS.save_result(td, d, [{"code": "600000", "marker": "old"}], [], [])
        CS._MEMO.clear()
        old = CS.load(td, d)
        assert SP.cache_is_valid(old, d) and old.get("spot") is not None

        # 场景A：.spot.pkl 写失败 → fetch_spot(force=True) 必须上抛，不得吞掉
        with mock.patch.object(fstore, "write_pkl", side_effect=fail_spot), \
             mock.patch.object(SP, "_spot_em_direct", return_value=big), \
             mock.patch.object(SP, "_normalize_spot", side_effect=lambda x: x):
            try:
                SP.fetch_spot(d, cache_dir=td, force=True)
                raise AssertionError("save_spot 失败必须上抛，不得被吞继续返回 df")
            except OSError:
                pass
        CS._MEMO.clear()
        # 旧提交点未被污染：仍是 old 结果 + old 快照且有效（refresh 失败保留好缓存）
        got = CS.load(td, d)
        assert got["results"][0]["marker"] == "old", got
        assert got.get("spot") is not None and SP.cache_is_valid(got, d)

        # 场景B：spot 分片写成功但主文件写失败 → 孤儿新分片 + 旧主文件。
        # 下次运行 cache_is_valid 必须拒绝（spot_gen 指向已被覆盖的分片）。
        with mock.patch.object(fstore, "write_pkl", side_effect=fail_main), \
             mock.patch.object(SP, "_spot_em_direct", return_value=big), \
             mock.patch.object(SP, "_normalize_spot", side_effect=lambda x: x):
            try:
                SP.fetch_spot(d, cache_dir=td, force=True)
                raise AssertionError("save_spot 主文件写失败必须上抛")
            except OSError:
                pass
        CS._MEMO.clear()
        got = CS.load(td, d)
        assert got.get("spot") is None, "错代分片必须拒收"
        assert not SP.cache_is_valid(got, d), "manifest 引用缺失分片 → 不得判有效命中"
    print("PASS spot save failure invalidates commit")


def test_partial_spot_result_not_committed():
    """partial 快照的结果不得提交主文件（复审#1 partial 分支）。

    fetch_spot 对 attrs["partial"]=True 不写 spot 分片但仍返回 DataFrame，
    pipeline 此前无条件 save_result：① 有旧完整缓存时继承旧 spot_gen →
    「partial 新结果 + 旧快照 + 新时间戳」的有效缓存；② 首次 partial 运行写出
    无 spot_gen 的纯结果缓存，cache_is_valid 仍放行、下次直接命中不自愈。
    现在 partial 一律不提交结果主文件（上一次已提交的好缓存原样保留）。
    """
    import tempfile
    from unittest import mock

    import cache_store as CS
    import datasources.spot as SP
    import pipeline as PL

    d = dt.date(2026, 12, 1)
    partial = pd.DataFrame({"code": [f"6000{i:02d}" for i in range(120)]})
    partial.attrs["partial"] = True

    def run_partial(td):
        with mock.patch.object(SP, "_spot_em_direct", return_value=partial), \
             mock.patch.object(SP, "_normalize_spot", side_effect=lambda x: x), \
             mock.patch.object(PL, "guard_intraday", return_value=None), \
             mock.patch.object(PL, "candidates_from_spot",
                               return_value=[{"code": "600001"}]), \
             mock.patch.object(PL, "assemble_market_context",
                               return_value=({}, {})), \
             mock.patch.object(PL, "analyze_all",
                               return_value=([{"code": "600001",
                                               "marker": "new"}], [])), \
             mock.patch.object(PL, "doctor_check", return_value=[]):
            return PL.run_day(d, d, td, workers=1, refresh=True, calendar=[d])

    with tempfile.TemporaryDirectory() as td:
        # 场景A：已有旧的完整提交（old 结果 + old 快照）
        CS.save_spot(td, d, pd.DataFrame({"code": ["600000"]}))
        CS.save_result(td, d, [{"code": "600000", "marker": "old"}], [], [])
        CS._MEMO.clear()
        old = CS.load(td, d)
        assert SP.cache_is_valid(old, d) and old.get("spot") is not None
        res, _, _, _ = run_partial(td)
        assert res[0]["marker"] == "new", "本次仍应照常出结果（只是不落缓存）"
        CS._MEMO.clear()
        got = CS.load(td, d)
        assert got["results"][0]["marker"] == "old", \
            "partial 结果不得提交，旧提交点须原样保留"
        assert got["ts"] == old["ts"] and got["spot_gen"] == old["spot_gen"], \
            "不得形成「新结果 + 旧快照 + 新时间戳」的混合缓存"
        assert got.get("spot") is not None and SP.cache_is_valid(got, d)

    with tempfile.TemporaryDirectory() as td:
        # 场景B：空缓存首次 partial 运行 → 不得写出无 spot_gen 的纯结果缓存
        run_partial(td)
        CS._MEMO.clear()
        got = CS.load(td, d)
        assert not got.get("results"), f"partial 首次运行不得提交结果: {got}"
        assert not SP.cache_is_valid(got, d), "缺快照的结果缓存不得判有效命中"
    print("PASS partial spot result not committed")


def test_work_env_outdir_full_tree():
    """work.py + WSD_OUT_DIR 必须整树下发（复审#2）。

    outdir.current() 只解析路径，configure() 才下发到各硬编码模块。此前
    work 用 current → WSD_OUT_DIR 下主缓存/报告写进自定义目录，但池存档/
    日历副本/vane/auction/ziyang/research_scan 仍写默认 out，继续污染默认
    生产树。子进程验证（work 的 OUT_DIR 在 import 时定型，进程内改 env 无效）。
    """
    import subprocess
    import tempfile
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with tempfile.TemporaryDirectory() as td:
        script = (
            "import os\n"
            "import work\n"
            "import datasources.pools as P, datasources.calendar as C\n"
            "import vane.config as V, auction.config as A, ziyang.config as Z\n"
            "import research_scan as R, outdir\n"
            f"td = {td!r}\n"
            "assert work.OUT_DIR == td, work.OUT_DIR\n"
            "assert outdir.current() == td\n"
            "for p in (P.POOL_ARCHIVE, C.CALENDAR_FILE, V.DATA_DIR,\n"
            "          V.TURNOVER_DIR, V.LEDGER_CSV, A.DATA_DIR, Z.DATA_DIR,\n"
            "          Z.LEDGER_CSV, R.KLINES):\n"
            "    assert os.path.abspath(p).startswith(os.path.abspath(td)), p\n"
            "print('OK')\n"
        )
        env = dict(os.environ, WSD_OUT_DIR=td, PYTHONIOENCODING="utf-8")
        r = subprocess.run([sys.executable, "-c", script], check=False,
                           cwd=root, env=env,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=180)
        assert r.returncode == 0, (r.stdout, r.stderr)
        assert "OK" in r.stdout, r.stdout
    print("PASS work env out_dir full tree")


def test_vane_pool_parse_failure_is_not_empty_pool():
    """非空 raw 但 0 行解析 = 格式漂移（复审#3）：必须放弃当日登记。

    此前该情形与「合法空池」混记 empty_pool_days、不计缺日 → 板数 B 被低估，
    真 4/5 板股不进候选、永久漏记不可改写的台账。只有 raw == [] 才是合法
    空池（历史日记 empty_pool_days、不计缺日）。当日池取不到（含合法空池）
    沿用既定口径：结构化 error 放弃登记——复审#3 明确「今日空池已有结构化
    error 并放弃登记，本条仅针对历史日非空坏格式」；当日若改登记空名单，会在
    ledger.register(regen_same_day=True, picks=[]) 下抹掉当日早先登记。
    """
    import vane.screen as VS
    dates = [dt.date(2026, 11, x) for x in range(9, 14)]
    iso = [d.isoformat() for d in dates]
    today = dates[-1]
    bad_day, today_ymd = iso[1], iso[4].replace("-", "")

    def raw(code, name, lb=1):
        return {"c": code, "n": name, "p": 12340, "zdp": 9.97, "amount": 8e7,
                "hs": 500.0, "lbc": lb, "fbt": 93100, "fund": 1.6e8,
                "hybk": "测试业", "ltsz": 5e9}

    pools = {iso[4]: [raw("600001", "甲一", 4)], iso[3]: [raw("600001", "甲一", 3)],
             iso[2]: [raw("600001", "甲一", 2)], iso[0]: [raw("600001", "甲一", 1)]}
    ymd = {k.replace("-", ""): v for k, v in pools.items()}
    keep = (VS.pool_raw, VS.parse_pool, VS.trade_calendar, VS.pool_status,
            VS._window_days)
    VS.parse_pool = data_source.parse_pool
    VS._window_days = lambda td, w=20: (dates, True)
    VS.trade_calendar = lambda: dates
    VS.pool_status = lambda kind, d: "ok"
    try:
        # ① 历史日非空 raw、全部行格式坏（缺 c / 代码非法）→ 真故障，放弃登记
        ymd[bad_day.replace("-", "")] = [{"n": "格式漂移", "p": 12340},
                                         {"c": "not-a-code", "n": "x"}]
        VS.pool_raw = lambda kind, d: (ymd.get(d) if kind == "zt" else [])
        built = VS.build_rows(today)
        assert built.get("error"), built
        assert bad_day in built["fail_days"], built
        assert bad_day in built["miss_days"], built
        assert bad_day not in built["empty_pool_days"], built
        # ② 当日 raw == []：合法空池仍记 empty_pool_days（不计缺日/故障），
        #    但当日池取不到 → 结构化 error 放弃登记（复审#3 既定口径；不得
        #    登记空名单，否则 regen_same_day=True 会抹掉当日早先登记）
        ymd[bad_day.replace("-", "")] = [raw("600001", "甲一", 3)]
        ymd[today_ymd] = []
        built = VS.build_rows(today)
        assert built.get("error"), built
        assert iso[4] in built["empty_pool_days"], built
        assert iso[4] not in built["miss_days"], built
        assert iso[4] not in built["fail_days"], built
    finally:
        (VS.pool_raw, VS.parse_pool, VS.trade_calendar, VS.pool_status,
         VS._window_days) = keep
    print("PASS vane pool parse failure is not empty pool")


def test_pool_raw_positive_tc_empty_is_failure():
    """历史 pool=[]/不足 但 tc>0 = 取数失败，不是合法空池（复审#5）。

    此前重试+存档合并后仍 0/tc 只打印告警、返回 [] 且 status=ok → 历史日进
    empty_pool_days、板数低估、台账永久漏记。现在 tc>0 且不足 → None+error
    （screen 计 fail_days 放弃）；只有 tc==0 才是合法空池；盘中预览 partial 照常。
    """
    import shutil
    import tempfile

    import datasources.pools as P
    import vane.screen as VS

    def row(c, lb=1):
        return {"c": c, "n": "票" + c[-2:], "p": 12340, "zdp": 9.97,
                "amount": 8e7, "hs": 500.0, "lbc": lb, "fbt": 93100,
                "fund": 1.6e8, "hybk": "测试业", "ltsz": 5e9}

    tmp = tempfile.mkdtemp()
    keepP = (P.POOL_ARCHIVE, P._http_get_json, P._is_intraday)
    P.POOL_ARCHIVE = os.path.join(tmp, "pools")
    P._is_intraday = lambda date: False
    try:
        # ① 历史 0/tc → None + error（不是合法空池）
        P._http_get_json = lambda *a, **k: {"pool": [], "tc": 3}
        P._POOL_MEMO.clear(); P._POOL_STATUS.clear()
        assert P.pool_raw("zt", "20261110") is None
        assert P.pool_status("zt", "20261110") == "error"
        # ② 历史 partial 1/3（重取仍不足）→ None + error
        P._http_get_json = lambda *a, **k: {"pool": [row("600001")], "tc": 3}
        P._POOL_MEMO.clear(); P._POOL_STATUS.clear()
        assert P.pool_raw("zt", "20261111") is None
        assert P.pool_status("zt", "20261111") == "error"
        # ③ tc==0 → 合法空池 [] + ok
        P._http_get_json = lambda *a, **k: {"pool": [], "tc": 0}
        P._POOL_MEMO.clear(); P._POOL_STATUS.clear()
        assert P.pool_raw("zb", "20261112") == []
        assert P.pool_status("zb", "20261112") == "ok"
        # ④ 盘中预览 partial 1/3 → 照常返回（不追完整、不判失败）
        P._is_intraday = lambda date: True
        P._http_get_json = lambda *a, **k: {"pool": [row("600001")], "tc": 3}
        P._POOL_MEMO.clear(); P._POOL_STATUS.clear()
        got = P.pool_raw("zt", "20261125")
        assert got is not None and len(got) == 1, got
    finally:
        P.POOL_ARCHIVE, P._http_get_json, P._is_intraday = keepP
        P._POOL_MEMO.clear(); P._POOL_STATUS.clear()
        shutil.rmtree(tmp, ignore_errors=True)

    # ⑤ 穿过真实 screen.build_rows：历史 0/tc 日进 fail_days（非 empty_pool_days）
    dates = [dt.date(2026, 11, x) for x in range(9, 14)]
    iso = [d.isoformat() for d in dates]
    today = dates[-1]
    bad_iso, bad_ymd = iso[1], iso[1].replace("-", "")
    tmp2 = tempfile.mkdtemp()
    keepP2 = (P.POOL_ARCHIVE, P._http_get_json, P._is_intraday)
    keepV = (VS.pool_raw, VS.parse_pool, VS.trade_calendar, VS.pool_status,
             VS._window_days)
    P.POOL_ARCHIVE = os.path.join(tmp2, "pools")
    P._is_intraday = lambda date: False

    def fake(url, params, referer, timeout=6, retries=None, fresh=False):
        if params["date"] == bad_ymd:
            return {"pool": [], "tc": 3}
        return {"pool": [row("600001", 1)], "tc": 1}

    P._http_get_json = fake
    P._POOL_MEMO.clear(); P._POOL_STATUS.clear()
    VS.pool_raw = P.pool_raw
    VS.pool_status = P.pool_status
    VS.parse_pool = data_source.parse_pool
    VS._window_days = lambda td, w=20: (dates, True)
    VS.trade_calendar = lambda: dates
    try:
        built = VS.build_rows(today)
        assert built.get("error"), built
        assert bad_iso in built["fail_days"], built
        assert bad_iso in built["miss_days"], built
        assert bad_iso not in built["empty_pool_days"], built
    finally:
        P.POOL_ARCHIVE, P._http_get_json, P._is_intraday = keepP2
        (VS.pool_raw, VS.parse_pool, VS.trade_calendar, VS.pool_status,
         VS._window_days) = keepV
        P._POOL_MEMO.clear(); P._POOL_STATUS.clear()
        shutil.rmtree(tmp2, ignore_errors=True)
    print("PASS pool raw positive tc empty is failure")


def test_pool_raw_empty_pool_needs_explicit_tc_zero():
    """历史空池只有**明确 tc==0** 才合法（复审#4 tc 缺失口径）。

    不完整检查此前要求 tc is not None and tc>0，于是历史 {"pool": []} 且 tc
    缺失/空串/非数字（解析为 None）绕过失败分支，被记忆化为 status=ok →
    screen 记入 empty_pool_days，把「接口没给总数」当成「当日确认无涨停」。
    现在 n_merged==0 且 tc!=0 一律 None+error；盘中 preview 分支不变。
    """
    import shutil
    import tempfile

    import datasources.pools as P
    import vane.screen as VS

    def row(c, lb=1):
        return {"c": c, "n": "票" + c[-2:], "p": 12340, "zdp": 9.97,
                "amount": 8e7, "hs": 500.0, "lbc": lb, "fbt": 93100,
                "fund": 1.6e8, "hybk": "测试业", "ltsz": 5e9}

    tmp = tempfile.mkdtemp()
    keepP = (P.POOL_ARCHIVE, P._http_get_json, P._is_intraday)
    P.POOL_ARCHIVE = os.path.join(tmp, "pools")
    P._is_intraday = lambda date: False
    try:
        # ①②③ tc 缺失 / 空串 / 非数字 + 空池 → None + error
        for i, payload in enumerate(({"pool": []},
                                     {"pool": [], "tc": ""},
                                     {"pool": [], "tc": "abc"})):
            P._http_get_json = lambda *a, _p=payload, **k: _p
            P._POOL_MEMO.clear(); P._POOL_STATUS.clear()
            day = f"2026111{i}"
            assert P.pool_raw("zt", day) is None, payload
            assert P.pool_status("zt", day) == "error", payload
        # ④ 明确 tc==0 仍是合法空池（口径没被改坏）
        P._http_get_json = lambda *a, **k: {"pool": [], "tc": 0}
        P._POOL_MEMO.clear(); P._POOL_STATUS.clear()
        assert P.pool_raw("zt", "20261114") == []
        assert P.pool_status("zt", "20261114") == "ok"
        # ⑤ 有行但 tc 缺失：无法核对完整性，照常返回（不是空池分支）
        P._http_get_json = lambda *a, **k: {"pool": [row("600001")]}
        P._POOL_MEMO.clear(); P._POOL_STATUS.clear()
        got = P.pool_raw("zt", "20261115")
        assert got is not None and len(got) == 1, got
        # ⑥ 盘中预览：空池照常返回（live 不追完整）
        P._is_intraday = lambda date: True
        P._http_get_json = lambda *a, **k: {"pool": []}
        P._POOL_MEMO.clear(); P._POOL_STATUS.clear()
        assert P.pool_raw("zt", "20261125") == []
    finally:
        P.POOL_ARCHIVE, P._http_get_json, P._is_intraday = keepP
        P._POOL_MEMO.clear(); P._POOL_STATUS.clear()
        shutil.rmtree(tmp, ignore_errors=True)

    # ⑦ 穿过真实 screen.build_rows：tc 缺失的空池日进 fail_days（非 empty_pool_days）
    dates = [dt.date(2026, 11, x) for x in range(9, 14)]
    iso = [d.isoformat() for d in dates]
    today = dates[-1]
    bad_iso, bad_ymd = iso[1], iso[1].replace("-", "")
    tmp2 = tempfile.mkdtemp()
    keepP2 = (P.POOL_ARCHIVE, P._http_get_json, P._is_intraday)
    keepV = (VS.pool_raw, VS.parse_pool, VS.trade_calendar, VS.pool_status,
             VS._window_days)
    P.POOL_ARCHIVE = os.path.join(tmp2, "pools")
    P._is_intraday = lambda date: False

    def fake(url, params, referer, timeout=6, retries=None, fresh=False):
        if params["date"] == bad_ymd:
            return {"pool": []}                  # tc 缺失
        return {"pool": [row("600001", 1)], "tc": 1}

    P._http_get_json = fake
    P._POOL_MEMO.clear(); P._POOL_STATUS.clear()
    VS.pool_raw = P.pool_raw
    VS.pool_status = P.pool_status
    VS.parse_pool = data_source.parse_pool
    VS._window_days = lambda td, w=20: (dates, True)
    VS.trade_calendar = lambda: dates
    try:
        built = VS.build_rows(today)
        assert built.get("error"), built
        assert bad_iso in built["fail_days"], built
        assert bad_iso not in built["empty_pool_days"], built
    finally:
        P.POOL_ARCHIVE, P._http_get_json, P._is_intraday = keepP2
        (VS.pool_raw, VS.parse_pool, VS.trade_calendar, VS.pool_status,
         VS._window_days) = keepV
        P._POOL_MEMO.clear(); P._POOL_STATUS.clear()
        shutil.rmtree(tmp2, ignore_errors=True)
    print("PASS pool raw empty pool needs explicit tc zero")


def test_http_fresh_drops_pool_on_all_paths():
    """fresh=True 成功/无数据路径也必须清连接池（复审#4）。

    此前只有重试耗尽路径清池：成功返回与 EmptyDataError 都在
    _drop_pooled_connections 之前直接退出 → keep-alive 连接被下一次 fresh
    请求复用，「换连接才算独立观测」失效（东财不同连接返回不同历史快照的
    场景下反复拿到同一份不完整快照）。用「每次请求前池必须为空」判定。
    """
    import time as _time_mod

    import datasources.http as HTTP

    url = "https://push2ex.eastmoney.com/getTopicZTPool"
    params, ref = {"date": "20261201"}, "https://quote.eastmoney.com/ztb/detail"

    class _Resp:
        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    class _TimeShim:
        @staticmethod
        def sleep(*_a, **_k):
            pass

        @staticmethod
        def time():
            return _time_mod.time()

    seen: list = []
    sess = HTTP._fresh_session()
    real_get, real_guard, real_time = sess.get, HTTP.assert_public_url, HTTP.time

    def _mk_get(payload):
        def _get(u, **kw):
            pm = sess.get_adapter(u).poolmanager
            seen.append(len(pm.pools))       # 独立观测必须从空池开始
            pm.connection_from_url(u)        # 模拟 keep-alive 建池
            if isinstance(payload, Exception):
                raise payload
            return _Resp(payload)
        return _get

    HTTP.assert_public_url = lambda u: None
    HTTP.time = _TimeShim
    try:
        # ① 两次成功调用：第二次开始前池必须已清空
        sess.get = _mk_get({"data": {"pool": []}})
        HTTP._http_get_json(url, params, referer=ref, fresh=True)
        HTTP._http_get_json(url, params, referer=ref, fresh=True)
        assert seen == [0, 0], seen
        # ② EmptyDataError 抛出后池也要清掉
        seen.clear()
        sess.get = _mk_get({"data": None})
        try:
            HTTP._http_get_json(url, params, referer=ref, fresh=True)
            raise AssertionError("应抛 EmptyDataError")
        except HTTP.EmptyDataError:
            pass
        sess.get = _mk_get({"data": {"pool": []}})
        HTTP._http_get_json(url, params, referer=ref, fresh=True)
        assert seen == [0, 0], seen
        # ③ 重试耗尽（2 次失败）后池同样清掉。同一次调用内的重试允许复用
        #    连接（重试的是同一次观测）；契约是**下一次调用**开始前池为空
        seen.clear()
        sess.get = _mk_get(ConnectionError("断连（注入）"))
        try:
            HTTP._http_get_json(url, params, referer=ref, fresh=True, retries=2)
            raise AssertionError("应抛 ConnectionError")
        except ConnectionError:
            pass
        sess.get = _mk_get({"data": {"pool": []}})
        HTTP._http_get_json(url, params, referer=ref, fresh=True)
        assert seen[0] == 0 and seen[-1] == 0, seen
    finally:
        sess.get = real_get
        HTTP.assert_public_url = real_guard
        HTTP.time = real_time
        HTTP.close_sessions()
    print("PASS http fresh drops pool on all paths")


def test_sync_status_structured_failure():
    """结构化同步状态（复审#5）：错误字符串不得记成 ok:true。

    vane/auction 的 daily_sync 用普通字符串报告失败（「风向标：…放弃」
    「竞价采集⚠…」），pipeline 此前对任何正常返回一律记 ok:true →
    sync_status.json 与主报告把失败当成功。现在模块返回 SyncMsg（str 子类）
    携带 ok/error 属性，pipeline 读属性判定、不解析字符串措辞；普通字符串
    返回（紫阳）仍按成功。失败提示行不得撑破 100 显示列版面。
    """
    import tempfile
    import types

    import pipeline as PL
    import termstyle as _ts
    from syncmsg import SyncMsg

    d = dt.date(2026, 12, 1)
    fake = types.ModuleType("__fake_vane__")
    fake.daily_sync = lambda td, **kw: SyncMsg(
        "风向标：窗口内涨停池取数失败（2026-11-30）——本次筛选放弃、不登记（可重试）",
        ok=False, error="窗口内涨停池取数失败（2026-11-30）")
    ok_mod = types.ModuleType("__fake_ok_mod__")
    ok_mod.daily_sync = lambda td, **kw: SyncMsg("竞价采集：正常", ok=True)
    plain = types.ModuleType("__fake_plain_mod__")
    plain.daily_sync = lambda td, **kw: "紫阳同步：正常（普通字符串）"
    keep = PL._BYPASS_MODULES
    for m in (fake, ok_mod, plain):
        sys.modules[m.__name__] = m
    with tempfile.TemporaryDirectory() as td:
        PL._BYPASS_MODULES = (("风向标", fake.__name__, False),
                              ("竞价采集", ok_mod.__name__, False),
                              ("紫阳", plain.__name__, False))
        try:
            PL.sync_bypass_modules(d, out_dir=td)
        finally:
            PL._BYPASS_MODULES = keep
            for m in (fake, ok_mod, plain):
                sys.modules.pop(m.__name__, None)
        with open(os.path.join(td, "sync_status.json"), encoding="utf-8") as f:
            st = json.load(f)
        assert st["modules"][fake.__name__]["ok"] is False, st
        assert "取数失败" in st["modules"][fake.__name__]["error"], st
        assert st["modules"][ok_mod.__name__]["ok"] is True, st
        assert st["modules"][plain.__name__]["ok"] is True, st
        txt, _, _ = rpt.write_report([], [], [], d, td, signal_only=True, ctx={})
        with open(txt, encoding="utf-8") as f:
            body = _ts.strip_ansi(f.read())
        assert "旁路模块同步失败" in body, body[:2000]
        for line in body.splitlines():
            assert _ts.disp_width(line) <= 100, line
    print("PASS sync status structured failure")


def test_ziyang_auction_degraded_sync_status():
    """紫阳捕获式降级 / 竞价空日历必须记 ok:false（复审#5 生产链）。

    此前 ziyang.daily_sync 把画像/THS/特征/军团/核验异常捕获后只打印，返回
    普通 str；auction 空日历也返回普通 str → pipeline 兜底 ok:true，
    sync_status.json/主报告分不清「正常完成」与「带降级/未采集完成」。
    现在两者返回 SyncMsg(ok=False)，穿过真实 pipeline.sync_bypass_modules。
    """
    import contextlib
    import tempfile
    from unittest import mock

    import auction
    import data_source as DS
    import pipeline as PL
    import ziyang
    import ziyang.config as ZC
    import ziyang.fusion as ZF
    import ziyang.ledger as ZL
    import ziyang.legion as ZG
    import ziyang.profile as ZP
    import ziyang.screen as ZS
    import ziyang.seatdata as ZD
    import ziyang.themed as ZT
    from syncmsg import SyncMsg

    d = dt.date(2026, 12, 1)

    # ① 竞价空日历：直接调用 → 结构化失败（此前普通 str 被记 ok:true）
    m1 = auction.daily_sync(d, calendar=[])
    assert isinstance(m1, SyncMsg) and m1.ok is False, m1
    assert m1.error, m1

    fixed_now = dt.datetime(2026, 12, 1, 16, 0)
    keep_mods = PL._BYPASS_MODULES
    with tempfile.TemporaryDirectory() as td, contextlib.ExitStack() as es:
        for mod, name, val in (
            (ZD, "last_trade_date", d), (ZD, "now_cn", fixed_now),
            (ZD, "update_seat_trades", []), (ZD, "fetch_snapshot_any", {}),
            (ZD, "load_bars_cache", {}), (ZD, "float_shares_map", {}),
            (ZD, "industry_map", {}), (ZP, "build_profile", {"eve": {}}),
            (ZS, "predict", {"trade_date": d, "predictions": [], "all": []}),
            (ZL, "register", "登记0只"), (ZG, "daily_tick", "军团正常"),
        ):
            es.enter_context(mock.patch.object(mod, name, return_value=val))
        for mod, name in ((ZD, "save_bars_cache"), (ZD, "snapshot_ths_pool"),
                          (ZT, "build_features"), (ZF, "ensure_partner_trades")):
            es.enter_context(mock.patch.object(mod, name, return_value=None))
        es.enter_context(mock.patch.object(
            ZL, "verify", side_effect=RuntimeError("核验源不可达")))
        es.enter_context(mock.patch.object(DS, "trade_calendar", return_value=[]))
        es.enter_context(mock.patch.object(ZC, "DATA_DIR", td))

        # ② 紫阳：核验抛错被捕获 → 带降级完成 → SyncMsg(ok=False)
        m2 = ziyang.daily_sync(d)
        assert isinstance(m2, SyncMsg) and m2.ok is False, m2
        assert "核验失败" in (m2.error or ""), m2.error

        # ③ 穿过真实 pipeline.sync_bypass_modules → sync_status.json ok:false
        PL._BYPASS_MODULES = (("紫阳", "ziyang", False),
                              ("竞价采集", "auction", True))
        try:
            PL.sync_bypass_modules(d, calendar=None, out_dir=td)
        finally:
            PL._BYPASS_MODULES = keep_mods
        with open(os.path.join(td, "sync_status.json"), encoding="utf-8") as f:
            st = json.load(f)
        assert st["modules"]["ziyang"]["ok"] is False, st
        assert st["modules"]["auction"]["ok"] is False, st
    print("PASS ziyang/auction degraded sync status")


def test_ziyang_internal_degradation_and_empty_calendar():
    """内部吞掉的降级也要记 ok:false；显式空日历必须下传（复审#5）。

    此前只有**抛异常**的失败进 degraded：snapshot_ths_pool 失败返回 None、
    ensure_partner_trades 单成员失败后继续、legion 评审把拉取失败记 skip 后
    返回普通摘要 —— 这三类内部降级 daily_sync 收不到，仍返回 ok=True。
    另外 pipeline 用 `if calendar` 判断，显式 calendar=[] 被当「没给」丢掉。
    """
    import contextlib
    import tempfile
    from unittest import mock

    import pipeline as PL
    import ziyang
    import ziyang.config as ZC
    import ziyang.fusion as ZF
    import ziyang.ledger as ZL
    import ziyang.legion as ZG
    import ziyang.profile as ZP
    import ziyang.screen as ZS
    import ziyang.seatdata as ZD
    import ziyang.themed as ZT
    from syncmsg import SyncMsg

    d = dt.date(2026, 12, 1)
    fixed_now = dt.datetime(2026, 12, 1, 16, 0)

    # ① 真实 legion.review：成员 CSV 拉取失败记 skip → 结构化 ok=False
    with tempfile.TemporaryDirectory() as td, contextlib.ExitStack() as es:
        es.enter_context(mock.patch.object(ZC, "DATA_DIR", td))
        # 每次返回新 dict：review 会就地 update state，共享同一对象会让
        # 第二次调用误判「本月已评」而跳过
        es.enter_context(mock.patch.object(ZG, "load_state", side_effect=lambda: {
            "members": {"在任甲": {"code": "10000002"}},
            "challengers": {"测试盟友甲": {"code": "10000001", "relay_n": 5}},
            "last_review": None}))
        es.enter_context(mock.patch.object(
            ZG, "_zy_ignitions",
            return_value=pd.DataFrame(columns=["交易日期", "股票代码", "d1"])))
        es.enter_context(mock.patch.object(ZG, "_save_state", return_value=None))
        es.enter_context(mock.patch.object(ZG, "_pull_csv",
                                           return_value=False))
        r = ZG.review(today=d)
        assert isinstance(r, SyncMsg) and r.ok is False, r
        assert "CSV 拉取失败" in (r.error or ""), r.error
        tick = ZG.daily_tick()
        assert isinstance(tick, SyncMsg) and tick.ok is False, tick
        assert "CSV 拉取失败" in (tick.error or ""), tick.error

    # ② daily_sync：THS 返回 None / 军团明细部分失败 / 军团进化降级（均不抛）
    with tempfile.TemporaryDirectory() as td, contextlib.ExitStack() as es:
        for mod, name, val in (
            (ZD, "last_trade_date", d), (ZD, "now_cn", fixed_now),
            (ZD, "update_seat_trades", []), (ZD, "fetch_snapshot_any", {}),
            (ZD, "load_bars_cache", {}), (ZD, "float_shares_map", {}),
            (ZD, "industry_map", {}), (ZP, "build_profile", {"eve": {}}),
            (ZS, "predict", {"trade_date": d, "predictions": [], "all": []}),
            (ZL, "register", "登记0只"), (ZL, "verify", "核验0行"),
            (ZD, "snapshot_ths_pool", None),
            (ZF, "ensure_partner_trades", ["测试盟友甲 刷新失败（RuntimeError）"]),
            (ZG, "daily_tick",
             SyncMsg("军团tick：军团重排", ok=False,
                     error="测试盟友甲：CSV 拉取失败，留池待下月")),
        ):
            es.enter_context(mock.patch.object(mod, name, return_value=val))
        es.enter_context(mock.patch.object(ZD, "save_bars_cache",
                                           return_value=None))
        es.enter_context(mock.patch.object(ZT, "build_features",
                                           return_value=None))
        es.enter_context(mock.patch.object(ZC, "DATA_DIR", td))
        m = ziyang.daily_sync(d)
        assert isinstance(m, SyncMsg) and m.ok is False, m
        for mark in ("THS 快照", "军团明细刷新降级", "军团进化降级"):
            assert mark in (m.error or ""), (mark, m.error)

    # ③ pipeline：显式 calendar=[] 必须原样下传（此前被当「没给」丢掉）
    import auction
    with tempfile.TemporaryDirectory() as td:
        keep = PL._BYPASS_MODULES
        PL._BYPASS_MODULES = (("竞价采集", "auction", True),)
        try:
            with mock.patch.object(auction, "daily_sync",
                                   return_value=SyncMsg("竞价 ok", ok=True)) as m:
                PL.sync_bypass_modules(d, calendar=[], out_dir=td)
            assert m.call_args.kwargs.get("calendar") == [], m.call_args
        finally:
            PL._BYPASS_MODULES = keep
    print("PASS ziyang internal degradation and empty calendar")












def test_history_pool_backfill_commits_result():
    """历史池补录（spot=None + 历史池接口可用）必须照常提交结果（第四轮非阻塞项）。

    维护者指出该分支缺专门回归测试：_run_day 里 spot is None 且 trade_date <
    latest 时走 fetch_history_pool_candidates 补录，成功后仍须 save_result
    （partial 不提交的口径只针对 attrs['partial'] 的缺行快照，与此无关）。
    """
    import tempfile
    from unittest import mock

    import cache_store as CS
    import pipeline as PL

    d = dt.date(2026, 12, 1)
    latest = d + dt.timedelta(days=1)
    cands = [{"code": "600001", "name": "甲一"}]
    with tempfile.TemporaryDirectory() as td, \
         mock.patch.object(PL, "acquire_spot", return_value=None), \
         mock.patch.object(data_source, "fetch_history_pool_candidates",
                           return_value=(cands, {"600001": {"zt_status": "封板"}})), \
         mock.patch.object(PL, "analyze_all",
                           return_value=([{"code": "600001", "marker": "hist"}], [])), \
         mock.patch.object(PL, "doctor_check", return_value=[]), \
         mock.patch.object(cache_store, "save_result",
                           wraps=cache_store.save_result) as spy:
        res, skipped, got_cands, ctx = PL.run_day(d, latest, td, workers=1,
                                                   refresh=True, calendar=[])
        assert spy.called, "历史池补录成功后必须提交结果主文件"
        assert res and res[0]["marker"] == "hist", res
        assert got_cands == cands, got_cands
        CS._MEMO.clear()
        got = CS.load(td, d)
        assert got.get("results") and got["results"][0]["marker"] == "hist", got
    print("PASS history pool backfill commits result")


def test_run_daily_batch_aggregates_exit_code():
    """run_daily.bat 必须汇总三步退出码（复审#7/#6 真实批处理入口）。

    此前顺序执行 main/calibrate/research 无 errorlevel 检查，只要最后一步成功
    整个计划任务就以 0 结束 —— main.py 报告写失败的非零退出被掩盖。现在任一
    步非零即 exit /b 非零；判据是「不等于 0」而非 if errorlevel 1（后者语义
    >=1，sys.exit(-1) 等负非零码会漏掉）。同时验证失败后**三步仍都执行**。
    用真实 batch 文本、仅把三步 python 调用换成退出码桩，穿过 cmd.exe 验证。
    """
    import subprocess
    import tempfile
    from pathlib import Path
    if os.name != "nt":
        print("SKIP run_daily batch exit code (非 Windows)")
        return
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "run_daily.bat"), encoding="utf-8") as f:
        real = f.read()
        steps = {
            "main": '"%PY%" main.py >> "%WSD_OUT_DIR%\\auto.log" 2>&1',
            "cal": '"%PY%" calibrate.py >> "%WSD_OUT_DIR%\\auto.log" 2>&1',
            "res": '"%PY%" research_scan.py --update >> "%WSD_OUT_DIR%\\auto.log" 2>&1',
            "vane": '"%PY%" vane_premium_daily.py >> "%WSD_OUT_DIR%\\research\\vane\\automation\\logs\\run_daily_hook.log" 2>&1',
        }
    for c1, c2, c3, want in ((1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1),
                             (0, 0, 0, 0), (1, 1, 1, 1),
                             (-1, 0, 0, 1), (0, -1, 0, 1), (0, 0, -1, 1),
                             (-1, -1, -1, 1)):
        txt = real
        for key, code in (("main", c1), ("cal", c2), ("res", c3), ("vane", 0)):
            assert steps[key] in txt, f"batch 步骤行变了，测试需同步: {key}"
            txt = txt.replace(
                steps[key],
                f'cmd /c "echo STEP_{key.upper()} & exit {code}"'
                ' >> "%WSD_OUT_DIR%\\auto.log" 2>&1')
        with tempfile.TemporaryDirectory() as td:
            bat = os.path.join(td, "run_daily_stub.bat")
            with open(bat, "w", encoding="utf-8") as f:
                f.write(txt)
            # 启动器的环境体检必须通过，测试才能走到三步退出码汇总
            Path(td, "envcheck.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
            out = os.path.join(td, "out")
            env = dict(os.environ, WSD_OUT_DIR=out)
            r = subprocess.run(["cmd", "/c", bat], check=False, env=env,
                               capture_output=True)
            assert r.returncode == want, (c1, c2, c3, r.returncode,
                                          r.stdout, r.stderr)
            with open(os.path.join(out, "auto.log"), encoding="utf-8",
                      errors="replace") as f:
                log = f.read()
            for key in steps:
                assert f"STEP_{key.upper()}" in log, \
                    f"失败后仍须执行全部三步，缺 {key}: {(c1, c2, c3)}\n{log}"
    print("PASS run_daily batch aggregates exit code")


def test_prune_spares_fresh_tmp():
    """prune 只回收陈旧 tmp（复审#6）：新鲜 tmp 可能属于并发写者。

    main/work 的 prune 都在 run_day 锁外：原子写进行中（tmp 已建、尚未
    os.replace）时另一进程跑 prune，旧实现见 tmp 就删 → 对方 replace 失败。
    龄期门槛与运行锁同款（fstore.LOCK_STALE_SECONDS）：只删明显陈旧的。
    """
    import tempfile
    import time as _time

    import cache_store as CS
    import fstore

    with tempfile.TemporaryDirectory() as td:
        cdir = os.path.join(td, "cache")
        os.makedirs(cdir)
        fresh = "20261201.9999.deadbeef.tmp.pkl"
        stale = "20261201.9999.cafef00d.tmp.pkl"
        for name in (fresh, stale):
            with open(os.path.join(cdir, name), "wb") as f:
                f.write(b"x")
        old = _time.time() - fstore.LOCK_STALE_SECONDS - 60
        os.utime(os.path.join(cdir, stale), (old, old))
        cal = [dt.date(2026, 12, 1)]
        CS.prune(td, cal, cal[-1], keep=3)
        files = os.listdir(cdir)
        assert fresh in files, files
        assert stale not in files, files
    print("PASS prune spares fresh tmp")


def test_report_write_failure_propagates():
    """报告写入失败不得吞掉（复审#7）：OSError 必须冒泡、成功话术不得出现。

    此前 write_report 把 TXT/CSV 落盘包在 try/except 里只打一行警告，main
    照常打印「报告已生成」并以 0 退出 → 定时任务（run_daily.bat）按退出码
    判成功，交付物实际缺失。现在落盘失败直接抛，入口非零退出；成功路径的
    话术保持不变（没改坏正常流程）。
    """
    import contextlib
    import io
    import tempfile
    from unittest import mock

    import main as M
    import outdir
    import pipeline as PL

    d = dt.date(2026, 12, 1)
    prev_out = outdir.current()
    with tempfile.TemporaryDirectory() as td:
        # ① write_report：TXT 写失败必须抛（不再返回路径假装成功）
        with mock.patch.object(rpt.fstore, "write_text",
                               side_effect=OSError("磁盘满（注入）")):
            try:
                rpt.write_report([], [], [], d, td, signal_only=True, ctx={})
                raise AssertionError("TXT 写失败应抛 OSError")
            except OSError:
                pass
        # ② main 全链：写报告失败 → 异常冒泡（非零退出），不打印「报告已生成」
        argv = ["main.py", "--date", "20261201", "--out", td]
        buf = io.StringIO()
        try:
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(M, "trade_calendar", return_value=[d]), \
                 mock.patch.object(M, "resolve_trade_date",
                                   side_effect=lambda x, calendar=None: d), \
                 mock.patch.object(M, "collect_data",
                                   return_value=([], [], [], {})), \
                 mock.patch.object(PL, "sync_bypass_modules",
                                   side_effect=lambda *a, **k: None), \
                 mock.patch.object(PL, "load_spot",
                                   side_effect=lambda *a, **k: None), \
                 mock.patch.object(PL, "run_calibrate_quiet",
                                   side_effect=lambda *a, **k: None), \
                 mock.patch.object(cache_store, "prune",
                                   side_effect=lambda *a, **k: None), \
                 mock.patch.object(rpt.fstore, "write_text",
                                   side_effect=OSError("磁盘满（注入）")), \
                 contextlib.redirect_stdout(buf):
                try:
                    M.main()
                    raise AssertionError("写报告失败 main() 应抛 OSError")
                except OSError:
                    pass
            assert "报告已生成" not in buf.getvalue(), buf.getvalue()
            # ③ 成功路径话术不变（反证：没把正常流程改坏）
            buf2 = io.StringIO()
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(M, "trade_calendar", return_value=[d]), \
                 mock.patch.object(M, "resolve_trade_date",
                                   side_effect=lambda x, calendar=None: d), \
                 mock.patch.object(M, "collect_data",
                                   return_value=([], [], [], {})), \
                 mock.patch.object(M, "write_report",
                                   return_value=("x.txt", "x.csv", "")), \
                 mock.patch.object(PL, "sync_bypass_modules",
                                   side_effect=lambda *a, **k: None), \
                 mock.patch.object(PL, "load_spot",
                                   side_effect=lambda *a, **k: None), \
                 mock.patch.object(PL, "run_calibrate_quiet",
                                   side_effect=lambda *a, **k: None), \
                 mock.patch.object(cache_store, "prune",
                                   side_effect=lambda *a, **k: None), \
                 contextlib.redirect_stdout(buf2):
                M.main()
            assert "报告已生成" in buf2.getvalue(), buf2.getvalue()
        finally:
            outdir.configure(prev_out)       # 还原入口前的输出树（两种入口都隔离）
    print("PASS report write failure propagates")


def test_research_scan_env_outdir():
    """research_scan 必须遵循 WSD_OUT_DIR 并整树下发（复审#10）。

    此前 --out default="out" 且只 set_out_dir(自身)：计划任务链里 main/
    calibrate 写自定义树、本脚本仍读写默认 out——要么报「无本地快照缓存」，
    要么把研究数据写进另一棵树（run_daily.bat 日志同步改为 WSD_OUT_DIR 树）。
    子进程验证两种入口：① import 入口 --update：env 生效且整树下发；
    ② 脚本入口 --stats-only：本模块是 __main__ 时 configure 经 importlib
    下发的是 import 副本，运行中这份必须重算路径（读自定义树的 events.csv）。
    """
    import subprocess
    import tempfile
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with tempfile.TemporaryDirectory() as td:
        script = (
            "import os, sys, datetime as dt\n"
            "import pandas as pd\n"
            "import research_scan as R\n"
            "import datasources.pools as P, vane.config as V\n"
            f"td = {td!r}\n"
            "seen = {}\n"
            "def fake_universe():\n"
            "    seen['out'] = R._OUT_DIR\n"
            "    return [('600001', '测试')]\n"
            "R.universe = fake_universe\n"
            "R.window_start = lambda months, refreeze=False: dt.date(2026, 11, 1)\n"
            "R.update_cache = lambda codes, start: {}\n"
            "R.scan_all = lambda klines, name_of, start: pd.DataFrame()\n"
            "R.stats = lambda df: None\n"
            "sys.argv = ['research_scan.py', '--update']\n"
            "R.main()\n"
            "assert seen['out'] == td, seen\n"
            "for p in (R.KLINES, R.EVENTS, R.WINDOW_META,\n"
            "          P.POOL_ARCHIVE, V.DATA_DIR):\n"
            "    assert os.path.abspath(p).startswith(os.path.abspath(td)), p\n"
            "print('OK')\n"
        )
        env = dict(os.environ, WSD_OUT_DIR=td, WSD_OFFLINE="1",
                   PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        r = subprocess.run([sys.executable, "-c", script], check=False,
                           cwd=root, env=env,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=180)
        assert r.returncode == 0, (r.stdout, r.stderr)
        assert "OK" in r.stdout, r.stdout
        # ② 脚本入口 --stats-only：1 行夹具 events.csv 放自定义树，统计必须读到它
        os.makedirs(os.path.join(td, "research"), exist_ok=True)
        with open(os.path.join(td, "research", "events.csv"), "w",
                  encoding="utf-8") as f:
            f.write("code,date,one_word_next,gap_best,shrink,low_price,"
                    "first_word,ret_cc,ret_oc\n")
            f.write("600001,2026-11-20,False,False,False,True,False,0.02,0.01\n")
        r2 = subprocess.run([sys.executable, "research_scan.py", "--stats-only"],
                            check=False, cwd=root, env=env,
                            capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=180)
        assert r2.returncode == 0, (r2.stdout, r2.stderr)
        assert "（n=1 /" in r2.stdout, (r2.stdout, r2.stderr)
    print("PASS research_scan env out_dir")


def test_ziyang_xgb_train_error_propagates():
    """非依赖缺失的训练异常不得静默回落 logistic（复审#11）。

    此前 _fit_model 捕 Exception 一律回落：数据坏/环境故障也被记成
    logistic 口径的「正常训练」，台账归因失真。只有 ImportError（xgboost
    装不上）才允许回落，其余上抛。
    """
    from ziyang import scorer as ZS

    X = np.random.default_rng(7).normal(size=(40, len(ZS.LOGIT_FEATS)))
    y = (np.arange(40) % 4 == 0).astype(float)
    meta = {"trained_at": "2026-12-02 00:00:00"}
    keep = ZS._fit_xgb

    def _boom(_X, _y):
        raise ValueError("训练数据坏（注入）")

    ZS._fit_xgb = _boom
    try:
        try:
            ZS._fit_model(X, y, meta)
            raise AssertionError("非 ImportError 训练异常应上抛，不得回落 logistic")
        except ValueError:
            pass
    finally:
        ZS._fit_xgb = keep
    assert not meta.get("ok"), meta
    print("PASS ziyang xgb train error propagates")


def test_ziyang_ledger_backend_stratified():
    """台账按 (version, backend) 分层归因（复审#11）。

    xgb 依赖缺失回落 logistic 时 MODEL_VERSION 不变，只按 version 分层会把
    回落期准确率混进 xgb 口径。登记行须落 model_backend，accuracy_summary
    的 by_version 键细分到 version|backend；无 backend 的存量行保持原键。
    """
    import json
    import tempfile

    import ziyang.config as ZC
    import ziyang.ledger as ZL

    with tempfile.TemporaryDirectory() as td:
        keep = (ZC.DATA_DIR, ZC.LEDGER_CSV)
        ZC.DATA_DIR = td
        ZC.LEDGER_CSV = os.path.join(td, "ledger.csv")
        try:
            mdir = os.path.join(td, "model")
            os.makedirs(mdir)
            mp = os.path.join(mdir, "model.json")
            base = {"ok": True, "version": "v-test", "cutoff": "2026-12-01"}
            p1 = {"code": "600001", "name": "甲", "score": 1.0, "rank": 1}
            p2 = {"code": "600002", "name": "乙", "score": 0.5, "rank": 1}
            with open(mp, "w", encoding="utf-8") as f:
                json.dump(dict(base, kind="xgb", backend="xgb-cpu"), f)
            ZL.register(dt.date(2026, 11, 20), [p1])
            with open(mp, "w", encoding="utf-8") as f:
                json.dump(dict(base, kind="logistic", backend="cpu-sklearn",
                               coef=[0.1], intercept=0.0), f)
            ZL.register(dt.date(2026, 11, 21), [p2])
            rows = ZL._load()
            assert {r["model_backend"] for r in rows} == {"xgb-cpu", "cpu-sklearn"}, rows
            for r in rows:                  # 模拟核验回填（accuracy 只计 verified 行）
                r["status"], r["outcome"], r["seat_bought"] = "verified", "miss", "N"
            ZL._save(rows)
            bv = ZL.accuracy_summary()["by_version"]
            assert "v-test|xgb-cpu" in bv and "v-test|cpu-sklearn" in bv, bv
            assert bv["v-test|xgb-cpu"]["n_rows"] == 1, bv
            assert bv["v-test|cpu-sklearn"]["n_rows"] == 1, bv
            # 存量行（无 backend 列）保持原 version 键，不猜后端
            import csv as _csv
            with open(ZC.LEDGER_CSV, encoding="utf-8-sig", newline="") as f:
                raw = list(_csv.DictReader(f))
            for r in raw:
                r.pop("model_backend", None)
            with open(ZC.LEDGER_CSV, "w", encoding="utf-8-sig", newline="") as f:
                w = _csv.DictWriter(f, fieldnames=list(raw[0].keys()))
                w.writeheader()
                w.writerows(raw)
            bv2 = ZL.accuracy_summary()["by_version"]
            assert "v-test" in bv2 and bv2["v-test"]["n_rows"] == 2, bv2
        finally:
            ZC.DATA_DIR, ZC.LEDGER_CSV = keep
    print("PASS ziyang ledger backend stratified")


def test_ziyang_ensure_model_refuses_unusable_xgb_fallback():
    """工件不可用的旧 xgb meta 不得回退返回（复审#12，合并前必修）。

    xgb 依赖缺失 → _booster_loadable=False → 坏件隔离（.corrupt）→ 重训
    也失败时，此前回退护栏仍返回旧 kind=xgb meta，score_rows 在打分阶段
    才崩（booster 缺失/ImportError）。现在护栏只接受工件可用的旧模型；
    logistic 旧模型与可加载的 xgb 工件回退不受影响（对照）。
    """
    import json
    import tempfile
    import types

    from ziyang import scorer as ZS

    month_start = dt.date.today().replace(day=1)
    old_cutoff = (month_start - dt.timedelta(days=1)).isoformat()
    old_meta = {"ok": True, "kind": "xgb", "version": ZS.MODEL_VERSION,
                "features": ZS.LOGIT_FEATS, "cutoff": month_start.isoformat(),
                "coef": [], "intercept": 0.0, "backend": "xgb-cpu"}
    had_xgb = "xgboost" in sys.modules
    saved_xgb = sys.modules.get("xgboost")
    with tempfile.TemporaryDirectory() as td:
        keep = (ZS.MODEL_DIR, ZS.MODEL_JSON, ZS.MODEL_XGB_JSON,
                ZS.MODEL_PREV_JSON, ZS.ISO_JSON, ZS.train)
        ZS.MODEL_DIR = td
        ZS.MODEL_JSON = os.path.join(td, "model.json")
        ZS.MODEL_XGB_JSON = os.path.join(td, "model_xgb.json")
        ZS.MODEL_PREV_JSON = os.path.join(td, "model_prev.json")
        ZS.ISO_JSON = os.path.join(td, "iso.json")
        sys.modules["xgboost"] = None     # import xgboost → ImportError（依赖缺失）
        ZS.train = lambda *a, **k: {"ok": False, "n_pos": 0}
        try:
            with open(ZS.MODEL_JSON, "w", encoding="utf-8") as f:
                json.dump(old_meta, f)
            with open(ZS.MODEL_XGB_JSON, "w", encoding="utf-8") as f:
                f.write("{}")
            try:
                m = ZS.ensure_model({}, {}, {})
                raise AssertionError(
                    f"工件不可用的旧 xgb meta 不得回退返回（kind={m.get('kind')}）")
            except RuntimeError:
                pass
            assert os.path.exists(ZS.MODEL_XGB_JSON + ".corrupt"), "坏件应已隔离"
            # 对照①：logistic 旧模型（系数在 meta 内，无外部工件）→ 回退仍可用
            with open(ZS.MODEL_JSON, "w", encoding="utf-8") as f:
                json.dump(dict(old_meta, kind="logistic", cutoff=old_cutoff,
                               coef=[0.0] * len(ZS.LOGIT_FEATS),
                               backend="cpu-sklearn"), f)
            m = ZS.ensure_model({}, {}, {})
            assert m.get("kind") == "logistic", m
            # 对照②：xgb 工件可加载 → 回退允许
            fake = types.ModuleType("xgboost")

            class _B:
                def load_model(self, path):
                    pass

            fake.Booster = _B
            sys.modules["xgboost"] = fake
            with open(ZS.MODEL_JSON, "w", encoding="utf-8") as f:
                json.dump(dict(old_meta, cutoff=old_cutoff), f)
            with open(ZS.MODEL_XGB_JSON, "w", encoding="utf-8") as f:
                f.write("{}")
            m = ZS.ensure_model({}, {}, {})
            assert m.get("kind") == "xgb", m
        finally:
            (ZS.MODEL_DIR, ZS.MODEL_JSON, ZS.MODEL_XGB_JSON,
             ZS.MODEL_PREV_JSON, ZS.ISO_JSON, ZS.train) = keep
            if had_xgb:
                sys.modules["xgboost"] = saved_xgb
            else:
                sys.modules.pop("xgboost", None)
    print("PASS ziyang ensure_model refuses unusable xgb fallback")


def test_ziyang_bars_cache_seat_independent():
    """市场级日K缓存席位无关（复审#13）。

    此前 _bind_paths 把 BARS_CACHE_PKL 绑在当前席位 DATA_DIR 下：
    use_seat("kyxadj") 后全市场日K重拉，更新件也不被默认紫阳席位复用。
    席位切换前后缓存路径必须不变；旧位置存量件由 load_bars_cache 一次性
    接管（不接管则移动后首跑仍全量重拉）。
    """
    import pickle
    import tempfile

    import ziyang.config as ZC
    import ziyang.seatdata as ZSD

    with tempfile.TemporaryDirectory() as td:
        keep_root, keep_key = ZC._OUT_ROOT, ZC._ACTIVE_KEY
        ZC.set_out_dir(td)
        try:
            p0 = ZC.BARS_CACHE_PKL
            assert os.path.abspath(p0).startswith(os.path.abspath(td)), p0
            ZC.use_seat("kyxadj")
            assert "kaiyuan" in ZC.DATA_DIR, ZC.DATA_DIR   # 席位确实切换了
            assert ZC.BARS_CACHE_PKL == p0, (p0, ZC.BARS_CACHE_PKL)
            ZC.use_seat("ziyang")
            assert ZC.BARS_CACHE_PKL == p0, (p0, ZC.BARS_CACHE_PKL)
            # 存量件接管：旧席位目录有缓存、共享根没有 → load 接管而非重拉
            legacy = os.path.join(td, "research", "ziyang", "bars_cache.pkl")
            os.makedirs(os.path.dirname(legacy), exist_ok=True)
            with open(legacy, "wb") as f:
                pickle.dump({"600001": "bars"}, f)
            got = ZSD.load_bars_cache()
            assert got == {"600001": "bars"}, got
            assert os.path.exists(p0) and not os.path.exists(legacy)
        finally:
            ZC._OUT_ROOT = keep_root
            ZC.use_seat(keep_key)
    print("PASS ziyang bars cache seat independent")


def test_ziyang_submodule_paths_rebind_on_outdir():
    """ziyang 子模块导入期路径随 --out 下发重绑（复审#7）。

    scorer.MODEL_DIR / seatdata._SNAPSHOT_CSV / poolmodel.POOL_MODEL_JSON 等在
    各自 import 时按当时 C.DATA_DIR 算定。若子模块先于 outdir.configure 被导入，
    此前 set_out_dir 只重绑 config 自身常量，子模块仍读写旧输出树（模型/快照/
    日历/THS 池落进默认 out）。现在 config._bind_paths 经 sys.modules 调用各子
    模块 _rebind_paths，穿过真实 outdir.configure 下发链后全部跟随新根；席位
    切换（use_seat）走同一 _bind_paths，子模块路径亦跟随新席位。
    """
    import tempfile

    import outdir as OD
    import ziyang.config as ZC
    import ziyang.poolmodel as ZPM
    import ziyang.scorer as ZSC
    import ziyang.seatdata as ZSD

    prev_override, prev_eff = OD._override, OD.current()
    prev_key = ZC._ACTIVE_KEY
    with tempfile.TemporaryDirectory() as td:
        try:
            OD.configure(td)
            root = os.path.abspath(td)
            assert os.path.abspath(ZC.DATA_DIR).startswith(root), ZC.DATA_DIR
            # 子模块导入期常量必须一并跟随（复审#7 修复点）
            for p in (ZSC.MODEL_DIR, ZSC.MODEL_JSON, ZSC.MODEL_PREV_JSON,
                      ZSC.MODEL_XGB_JSON, ZSC.ISO_JSON,
                      ZSD._SNAPSHOT_CSV, ZSD._TRADE_CAL_CSV, ZSD._THS_POOL_DIR,
                      ZPM.POOL_MODEL_JSON, ZPM.SR_MODEL_JSON):
                assert os.path.abspath(p).startswith(root), p
            # 席位切换走同一 _bind_paths：切到 kyxadj 后子模块路径跟随新席位
            ZC.use_seat("kyxadj")
            assert "kaiyuan" in ZC.DATA_DIR, ZC.DATA_DIR
            seat_root = os.path.abspath(ZC.DATA_DIR)
            assert os.path.abspath(ZSC.MODEL_DIR).startswith(seat_root), ZSC.MODEL_DIR
            assert os.path.abspath(ZSD._SNAPSHOT_CSV).startswith(seat_root), ZSD._SNAPSHOT_CSV
            assert os.path.abspath(ZPM.POOL_MODEL_JSON).startswith(seat_root), ZPM.POOL_MODEL_JSON
        finally:
            ZC.use_seat(prev_key)
            OD.configure(prev_eff)
            OD._override = prev_override
    print("PASS ziyang submodule paths rebind on outdir")


def test_ziyang_memo_invalidated_on_rebind():
    """路径重绑必须失效进程内记忆（复审#2 跨树/跨席位污染）。

    _rebind_paths 此前只改路径常量：scorer._MEM_CACHE 仍存旧树的交易日历、
    旧席位的事件与 squad_by_date，seatdata._IND_MAP_MEMO 仍存旧归档树的行业
    映射。先在 A 树/A 席预热再切到 B，模型路径已换而特征仍来自 A → 排名错乱
    且写进不可改写的台账。现在重绑即清空/作废两处记忆。
    """
    import tempfile

    import outdir as OD
    import ziyang.config as ZC
    import ziyang.scorer as ZSC
    import ziyang.seatdata as ZSD

    prev_override, prev_eff = OD._override, OD.current()
    prev_key = ZC._ACTIVE_KEY
    with tempfile.TemporaryDirectory() as ta, \
            tempfile.TemporaryDirectory() as tb:
        try:
            OD.configure(ta)
            # 在 A 树预热三处记忆（直接塞标记值，避免依赖真实 CSV/网络）
            ZSC._MEM_CACHE["cal"] = (["2026-11-10"], {"2026-11-10": 0})
            ZSC._MEM_CACHE["zy"] = "A 席事件"
            ZSC._MEM_CACHE["squad_by_date"] = {"2026-11-10": {"600001"}}
            ZSD._IND_MAP_MEMO = {"600001": "A 树行业"}
            assert ZSD.archive_industry_map() == {"600001": "A 树行业"}

            # ① 换输出树：记忆必须失效（否则特征仍来自 A 树）
            OD.configure(tb)
            assert not ZSC._MEM_CACHE, ZSC._MEM_CACHE
            assert ZSD._IND_MAP_MEMO is None, ZSD._IND_MAP_MEMO

            # ② 换席位（同一棵树）：同样必须失效（否则特征仍来自旧席位）
            ZSC._MEM_CACHE["zy"] = "A 席事件"
            ZSC._MEM_CACHE["squad_by_date"] = {"2026-11-10": {"600001"}}
            ZSD._IND_MAP_MEMO = {"600001": "A 席行业"}
            ZC.use_seat("kyxadj")
            assert not ZSC._MEM_CACHE, ZSC._MEM_CACHE
            assert ZSD._IND_MAP_MEMO is None, ZSD._IND_MAP_MEMO

            # ③ 失效后重取须落到新树/新席位（不是拿回旧记忆）
            root_b = os.path.abspath(tb)
            assert os.path.abspath(ZSC.MODEL_DIR).startswith(root_b)
            assert "kaiyuan" in ZC.DATA_DIR, ZC.DATA_DIR
            got = ZSD.archive_industry_map()
            assert got == {}, f"新树无归档 → 空映射，不得返回旧树内容: {got}"
        finally:
            ZC.use_seat(prev_key)
            OD.configure(prev_eff)
            OD._override = prev_override
            ZSC._MEM_CACHE.clear()
            ZSD._IND_MAP_MEMO = None
    print("PASS ziyang memo invalidated on rebind")




def test_vane_turnfuse_shadow():
    """换手融合影子榜（2026-12-02 用户选 C）：换手贡献 = 参数件系数 · 标准化换手特征，
    缺失按训练中位数填补；特征全 T 收盘可知；与生产并排留痕（同日重跑保留已结算结果）；
    结算与汇总；没参数件/没模型分时整节省略。全程离线。"""
    import csv
    import io
    import math
    import shutil
    import tempfile
    from pathlib import Path

    import data_source as DS
    import fstore
    import vane.config as VC
    import vane.turnfuse as TF
    from vane.engine import sort_key

    tmp = tempfile.mkdtemp(prefix="zc_tf_")
    keep = {k: getattr(TF, k) for k in ("_PARAMS", "_LOADED", "_base20", "_vr5")}
    keep_c = (VC.TURNSHADOW_CSV, DS.trade_calendar, DS.fetch_daily)
    cal = [f"2026-10-{i:02d}" for i in range(1, 31)]            # 只用顺序，不当真实日历
    keys = ["hs", "rel_hs_round", "amt_yi", "vr5", "hs_last_ratio"]
    std = ["l_hs", "l_rel", "l_amt", "l_vr5", "l_hlr", "death_turn"] + [
        f"{b}_x_zlcap" for b in ["l_hs", "l_rel", "l_amt", "l_vr5", "l_hlr"]]
    params = {
        "raw_median": dict(zip(keys, [8.0, 2.0, 5.0, 2.0, 1.0])),
        "q01": dict(zip(keys, [0.5] * 5)), "q99": dict(zip(keys, [100.0] * 5)),
        "mu": {k: 0.0 for k in std}, "sd": {k: 1.0 for k in std},
        "coef": {k: 0.0 for k in std},
        "lc_mean": 4.0, "lc_sd": 1.0,
    }
    params["mu"].update(l_hs=2.0, l_rel=math.log(2), l_amt=math.log(5), l_vr5=math.log(2),
                        death_turn=0.1)
    params["coef"].update(l_hs=-0.2, l_hlr=-0.1, death_turn=0.3, l_hs_x_zlcap=-0.05)
    try:
        VC.TURNSHADOW_CSV = os.path.join(tmp, "shadow.csv")
        DS.trade_calendar = lambda: [dt.date.fromisoformat(x) for x in cal]
        TF._PARAMS, TF._LOADED = params, True
        TF._base20 = lambda code, cal_, i0: 5.0
        TF._vr5 = lambda code, d, today: 2.5

        # ── 换手贡献：系数 · 标准化特征；缺失按中位数；截尾；市值交互 ──
        f = {"hs": math.exp(2.5), "hs_last_ratio": math.exp(0.5), "death_turn": 1,
             "float_cap_yi": math.exp(5.0)}                    # 其余缺失 → 中位数
        exp = -0.2 * 0.5 - 0.1 * 0.5 + 0.3 * 0.9 - 0.05 * 0.5   # 0.095
        assert abs(TF.contrib(f) - exp) < 1e-9
        all_med = -0.2 * (math.log(8) - 2.0) + 0.3 * (0 - 0.1)
        assert abs(TF.contrib({}) - all_med) < 1e-9             # 全缺 = 不加分不扣分
        assert abs(TF.contrib({"hs": 1000.0}) - TF.contrib({"hs": 100.0})) < 1e-12   # 截尾

        # ── 特征：全 T 收盘可知，只读本轮逐日换手序列与当日池行 ──
        row = {"code": "600001", "B": 4, "span": 5, "round_dates": [cal[10], cal[11], cal[14]],
               "turn_seq": "12.0|11.0|—|3.0|3.0", "amount": 6e8, "ltsz": 5e9}   # 50 亿流通盘
        g = TF.features(row, cal, cal[14], fetch=False)
        assert (g["hs"], round(g["hs_last_ratio"], 4), g["amt_yi"], g["float_cap_yi"],
                g["death_turn"], g["rel_hs_round"]) == (3.0, round(3 / 11, 4), 6.0, 50.0, 0, None)
        hot = TF.features(dict(row, turn_seq="30.0|11.0|—|3.0|30.0"), cal, cal[14], fetch=False)
        assert hot["death_turn"] == 1                           # 当日换手 >25% 且本轮有断板日
        g = TF.features(row, cal, cal[14])                     # fetch：自身常态与量比
        assert abs(g["rel_hs_round"] - 7.25 / 5.0) < 1e-9 and g["vr5"] == 2.5
        assert TF.features(row, cal[:9], cal[14])["hs"] is None   # 日历没覆盖 → 全空

        # ── 与生产并排留痕 ──
        def cand(code, ms, hs):
            return {"code": code, "name": f"票{code[-1]}", "B": 4, "breaks": 0, "span": 5,
                    "seal_ratio": 1.0, "fbt": "0930", "seat_tier": 0, "model_score": ms,
                    "round_dates": [cal[10], cal[11], cal[14]], "amount": 6e8, "ltsz": 5e9,
                    "turn_seq": f"{hs}|{hs}|—|{hs}|{hs}"}
        rows = [cand("600001", 1.0, 60.0), cand("600002", 0.9, 2.0),
                cand("600003", 0.8, 20.0), cand("600004", 0.7, 1.0)]
        for r, ns, hn, cr in zip(rows, [10, 2, 8, 1], [1, 0, 1, 0], [0, 0, 0, 1]):
            r.update(n_seats=ns, hot_n=hn, crowd=bool(cr))
        prod_key = lambda r: (-(r.get("seat_tier") or 0), -r["model_score"], sort_key(r))  # noqa: E731
        tf = TF.shadow(rows, prod_key, dt.date.fromisoformat(cal[14]))
        assert tf["status"] == "ok" and tf["n"] == 4
        order = {r["code"]: (r["prod_rank"], r["fuse_rank"]) for r in rows}
        assert order == {"600001": (1, 3), "600002": (2, 1), "600003": (3, 4), "600004": (4, 2)}
        assert all(r["fuse_score"] == r["model_score"] + r["turn_contrib"] for r in rows)
        assert rows[0]["turn_contrib"] < 0 < rows[1]["turn_contrib"]   # 高换手扣分、低换手加分
        assert tf["overlap"] == 2 and [c for c, _ in tf["fuse_top"]] == ["600002", "600004", "600001"]
        csv_rows = list(csv.DictReader(io.StringIO(Path(VC.TURNSHADOW_CSV).read_text("utf-8-sig"))))
        assert len(csv_rows) == 4 and {r["date"] for r in csv_rows} == {cal[14]}
        assert all(r["promoted"] == "" for r in csv_rows)
        assert {r["code"]: r["n_seats"] for r in csv_rows} == {"600001": "10", "600002": "2",
                                                               "600003": "8", "600004": "1"}
        assert "换手融合影子（不切生产）" in "\n".join(TF.mark_lines(tf)) and TF.mark_lines({}) == []
        # 同日重跑：已结算的结果列保留
        for r in csv_rows:
            if r["code"] == "600001":
                r["ret1"], r["promoted"] = "0.02", "0"
        fstore.write_csv(VC.TURNSHADOW_CSV, TF.SHADOW_COLS, csv_rows, quoting=csv.QUOTE_NONNUMERIC)
        TF.shadow(rows, prod_key, dt.date.fromisoformat(cal[14]))
        again = {r["code"]: r for r in TF._read()}
        assert again["600001"]["promoted"] == "0" and again["600002"]["promoted"] == ""
        # 结算：T+1 收盘涨幅 ≥ 晋级口径；T+1 一字买不进单独打标；汇总同时给原始/可成交口径
        def fake_bars(code, today):
            close1 = 10.2 if code in ("600001", "600004") else 11.5
            if code == "600002":                       # 融合第 1 名：T+1 一字，只记录、不剔除
                o1 = h1 = l1 = 11.5
            else:
                o1, h1, l1 = 10.1, max(close1, 10.3), 10.0
            return pd.DataFrame({"date": [cal[14], cal[15]], "close": [10.0, close1],
                                 "open": [10.0, o1], "high": [10.0, h1], "low": [10.0, l1]})
        DS.fetch_daily = fake_bars
        assert TF.settle(dt.date.fromisoformat(cal[15])) == 4
        got = {r["code"]: r for r in TF._read()}
        assert got["600002"]["impossible"] == "1" and got["600001"]["impossible"] == "0"
        rep = TF.report(dt.date.fromisoformat(cal[15]))
        assert "第 1 名晋级率" in rep and "生产 0.0% ｜ 融合 100.0%" in rep
        assert "一字板不剔除、不顺延，只看强度与合力" in rep
        assert "可成交口径" not in rep and "合力档（买入榜≥8家）" in rep
        assert "合力" in rep and "非合力" in rep
        assert TF.settle(dt.date.fromisoformat(cal[15])) == 0    # 幂等
        # 没参数件 / 没模型分：整节省略，不抛
        TF._PARAMS, TF._LOADED = None, True
        assert TF.contrib({"hs": 3.0}) == 0.0
        assert TF.shadow(rows, prod_key, dt.date.fromisoformat(cal[14])) == {"status": "no_params"}
        TF._PARAMS = params
        plain = [dict(r, model_score=None) for r in rows]
        assert TF.shadow(plain, prod_key, dt.date.fromisoformat(cal[14])) == {"status": "no_model"}
    finally:
        for k, v in keep.items():
            setattr(TF, k, v)
        VC.TURNSHADOW_CSV, DS.trade_calendar, DS.fetch_daily = keep_c
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS vane turnfuse shadow")


def test_run_after_report_chain():
    """报告后收尾链的触发规则（2026-12-01 起无计划任务，全链由 work 拉数触发）：
    校准恒跑；研究缓存看 pulled / with_research / 环境变量；影子采集兜底只看 pulled。"""
    calls = []
    names = ["run_calibrate_quiet", "run_research_update_quiet", "run_vane_premium_quiet"]
    saved = {n: getattr(pipeline, n) for n in names}
    saved_env = os.environ.pop("WORK_WITH_RESEARCH", None)
    try:
        for n in names:
            setattr(pipeline, n, lambda *a, n=n, **k: calls.append(n))

        calls.clear()
        pipeline.run_after_report()                    # 只看「已更新」日期
        assert calls == names[:1], calls

        calls.clear()
        pipeline.run_after_report(pulled=True)         # 选「待更新」日期：拉数+训练后
        assert calls == names, calls

        calls.clear()
        pipeline.run_after_report(with_research=True)  # main.py --with-research
        assert calls == names[:2], calls

        os.environ["WORK_WITH_RESEARCH"] = "1"
        calls.clear()
        pipeline.run_after_report()
        assert calls == names[:2], calls
    finally:
        for n, fn in saved.items():
            setattr(pipeline, n, fn)
        if saved_env is None:
            os.environ.pop("WORK_WITH_RESEARCH", None)
        else:
            os.environ["WORK_WITH_RESEARCH"] = saved_env

    # 挂点唯一：两个入口都只经 run_after_report，不得再各自手抄一份链
    # （sync_bypass_modules 立项前的教训：手抄清单漏挂 vane）
    from pathlib import Path
    w_src = Path("work.py").read_text(encoding="utf-8")
    m_src = Path("main.py").read_text(encoding="utf-8")
    assert w_src.count("run_after_report(") == 2 and "run_calibrate_quiet" not in w_src
    assert m_src.count("run_after_report(") == 1 and "run_research_update_quiet" not in m_src
    print("PASS run_after_report 触发规则")


def test_legion_reselect_every_three_trading_days():
    """军团引擎（2026-12-01 用户定向）：每 3 个交易日从头重选——在任没有保护；
    不按身份剔除任何具名席位（游资/量化一视同仁，只有聚合通道账户不入池），
    战绩门槛对所有人一样；候选池按席位代码去重、已知盟友的全名不再占坑；
    探码有预算、失败有记忆；非评审日证据与权重照常刷新。全程离线（触点全部打桩）。"""
    import tempfile
    from pathlib import Path
    from ziyang import legion as LG

    tmp = tempfile.mkdtemp(prefix="zc_legion_")
    patch = ("legion_json", "relay_raw", "relay_pool_raw", "KNOWN_FULL",
             "_trade_cal", "_zy_ignitions", "_seat_events", "_has_csv", "_pull_csv",
             "_probe", "_load_raw", "_zy_events_since", "_lhb_buy")
    keep = {k: getattr(LG, k) for k in patch}
    d = dt.date
    cal = {(d(2026, 11, 30) + dt.timedelta(days=i)).isoformat():
           (d(2026, 11, 30) + dt.timedelta(days=i)).weekday() < 5 for i in range(14)}
    ign = pd.DataFrame({"交易日期": [d(2026, 11, 20)], "股票代码": ["600001"], "d1": [3.0]})

    def ev(*ages):                    # 共击事件：距 12-01 的天数
        return {(d(2026, 12, 1) - dt.timedelta(days=a), "600001") for a in ages}

    def score(*ages):                 # 证据分 = Σ 0.5^(距今天数/45)
        return round(sum(0.5 ** (a / 45) for a in ages), 3)

    cofires = {
        "A": ev(11, 18, 25),          # 甲 2.283
        "B": ev(11, 18, 25),          # 乙 2.283
        "C": ev(19, 26, 33),          # 丙 2.019
        "D": ev(21, 28, 35),          # 丁 1.956
        "E": ev(22, 29, 36),          # 戊：末位在任 1.922
        "F": ev(20, 27, 34),          # 己：挑战者 1.986——只略强于戊
        "G": ev(61, 62),              # 庚：90 日内只共击 2 次，不够战绩门槛
        "J": ev(15, 17, 19),          # 壬：共击次数够多，但出手 300 次 → 共击率约 1%
    }
    own = {c: sorted(d for d, _ in evs) for c, evs in cofires.items()}   # 自己的出手日
    own["J"] = sorted(own["J"] + [d(2026, 12, 1) - dt.timedelta(days=i)
                                  for i in range(1, 91) for _ in range(10)])  # 窗口内 900 次
    have = set("ABCDEFGJ")            # 明细档就位的席位
    probed, pulled = [], []
    names = (["中信证券股份有限公司上海分公司",
              "华泰证券股份有限公司苏州吴中大道证券营业部",
              "华泰证券股份有限公司苏州大道东证券营业部"]
             + [f"测试证券股份有限公司第{i:02d}营业部" for i in range(30)])
    raw = pd.DataFrame([{"seat": "ziyang", "code": "600002", "day": "2026-11-25",
                         "tag": "cur", "partner": n, "amt": 1e7} for n in names]
                       + [{"seat": "ziyang", "code": "600002", "day": "2026-11-25",
                           "tag": "cur", "partner": "深股通专用", "amt": 9e8},  # 聚合通道
                          {"seat": "ziyang", "code": "600004", "day": "2026-11-18",
                           "tag": "cur",
                           "partner": "东方财富证券股份有限公司拉萨金融城南环路证券营业部",
                           "amt": 1e7},                       # 旧档案里的无码席位：同榜样本
                          {"seat": "kyxadj", "code": "600002", "day": "2026-11-25",
                           "tag": "cur", "partner": "开源证券股份有限公司西安西大街证券营业部",
                           "amt": 1e7}])       # 西大街自己的榜：不该进紫阳的候选池
    state = {                          # 旧版档案：月份串 + 污染过的候选池
        "members": {n: {"code": c, "evidence": {"score": 99}}
                    for n, c in zip("甲乙丙丁戊", "ABCDE")},
        "challengers": {
            "己": {"code": "F", "relay_n": 3, "evidence": {}},
            "庚": {"code": "G", "relay_n": 2, "evidence": {}},
            "壬": {"code": "J", "relay_n": 9, "evidence": {}},
            "开源证券股份有限公司西安太华路证券营业部": {"code": "10477800", "relay_n": 8},
            "开源太华路": {"code": "10477800", "relay_n": 8},          # 同码两条 → 合并
            "甲氏证券股份有限公司甲营业部": {"code": "A", "relay_n": 5},  # 现任全名（同码）
            "乙氏证券股份有限公司乙营业部": {"code": None, "relay_n": 7},  # 现任全名（无码）
            "高盛(中国)证券有限责任公司上海世纪大道证券营业部": {"code": "X", "relay_n": 9},
            "东方财富证券股份有限公司拉萨金融城南环路证券营业部": {"code": None, "relay_n": 4},
        },
        "reviews": [{"date": "2026-11-22", "action": "hold", "seat": "—", "reason": "旧"}],
        "last_review": "2026-11", "member_n": 5}
    lj = os.path.join(tmp, "legion.json")
    try:
        LG.legion_json = lambda: lj
        LG.relay_raw = LG.relay_pool_raw = lambda: os.path.join(tmp, "none.json")
        LG.KNOWN_FULL = {"甲氏证券股份有限公司甲营业部": "甲",
                         "乙氏证券股份有限公司乙营业部": "乙",
                         "开源证券股份有限公司西安太华路证券营业部": "开源太华路"}
        LG._trade_cal = lambda: cal
        LG._zy_ignitions = lambda: ign
        LG._seat_events = lambda code, ign: (cofires.get(code, set()), own.get(code, []))
        LG._has_csv = lambda code: code in have
        LG._pull_csv = lambda code: pulled.append(code) or False
        LG._load_raw = lambda: raw
        LG._zy_events_since = lambda last: []
        LG._lhb_buy = lambda code, day: {}
        LG._probe = lambda name, stock, day: probed.append(name) or (
            "H" if name == "中信证券股份有限公司上海分公司" else None)
        Path(lj).write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")

        # ① 首届重选：旧版月份串视为到期；从头选，己以 1.986 换下 1.922 的戊
        msg = LG.review(today=d(2026, 12, 1))
        st = json.loads(Path(lj).read_text(encoding="utf-8"))
        assert "军团重选" in msg, msg
        assert set(st["members"]) == {"甲", "乙", "丙", "丁", "己"}, set(st["members"])
        assert st["last_review"] == "2026-12-01"
        assert st["reviews"][0]["action"] == "hold"            # 旧留痕保留
        assert st["reviews"][-1]["in"] == ["己"] and st["reviews"][-1]["out"] == ["戊"]
        assert st["members"]["甲"]["evidence"]["score"] == score(11, 18, 25)
        assert st["members"]["甲"]["evidence"]["share"] == 1.0     # 出手全与紫阳同日同票
        ch = st["challengers"]
        # 两道战绩门槛对所有席位一样：只共击 2 次（庚）、共击率不足 3%（壬）都不入团
        assert "壬" in ch and ch["壬"]["evidence"]["share"] < 0.03
        assert not any(n.startswith(("甲氏", "乙氏")) for n in ch), ch.keys()
        # 不按身份剔除：量化/外资/散户营业部照样凭战绩参选，只有聚合通道账户不入池
        gs = [n for n in ch if "高盛" in n]
        assert gs and ch[gs[0]]["code"] == "X" and "X" in pulled, ch.keys()
        assert (ch["东方财富证券股份有限公司拉萨金融城南环路证券营业部"]["probe_tried"]
                == "2026-12-01")
        assert not any("深股通" in n for n in ch)
        assert "庚" in ch                                       # 只共击 2 次：有码有档也不够门槛
        assert "开源太华路" in ch and "开源证券股份有限公司西安太华路证券营业部" not in ch
        assert ch["开源太华路"]["relay_n"] == 8
        assert "开源西大街" not in ch                        # 西大街自己的榜不入紫阳池
        # 探码：中信探到码 → 短名入池并尝试拉档；其余失败记日
        assert ch["中信上海分公司"]["code"] == "H" and "H" in pulled and "10477800" in pulled
        assert ch["华泰证券股份有限公司苏州吴中大道证券营业部"]["probe_tried"] == "2026-12-01"
        assert "戊" in ch and ch["戊"]["code"] == "E"         # 降出者留在池里，随时可回来

        # ② 节奏：每 3 个交易日一次（周二评 → 周三 2、周四 1、周五到期）
        assert "还有 2 个交易日" in LG.review(today=d(2026, 12, 2))
        assert "还有 1 个交易日" in LG.review(today=d(2026, 12, 3))
        assert json.loads(Path(lj).read_text(encoding="utf-8"))["last_review"] == "2026-12-01"
        assert "军团重选" in LG.review(today=d(2026, 12, 4))
        assert "还有 1 个交易日" in LG.review(today=d(2026, 12, 8))   # 周一、周二各算 1 天
        assert "军团重选" in LG.review(today=d(2026, 12, 9))
        assert "军团重选" in LG.review(force=True, today=d(2026, 12, 10))  # 手动强制
        assert LG._td_since("2026-12-04", d(2026, 12, 7)) == 1        # 周末不算交易日
        LG._trade_cal = lambda: None
        assert LG._td_since("2026-12-01", d(2026, 12, 4)) == 3        # 无日历退回自然日
        assert LG._td_since("2026-11", d(2026, 12, 1)) == LG.REVIEW_EVERY_TD
        LG._trade_cal = lambda: cal

        # ③ 探码预算与失败记忆：34 个无码席位 → 首届只探 20 个；下次只探剩下的 14 个
        assert len(probed) == 20 + 14, len(probed)
        assert len(set(probed)) == 34 and "H" not in probed       # 无一重复

        # ④ 非评审日：证据与权重照常重算落盘
        st = json.loads(Path(lj).read_text(encoding="utf-8"))
        st["members"]["甲"]["evidence"] = {"score": 0}
        Path(lj).write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
        msg = LG.daily_tick(today=d(2026, 12, 11))
        st = json.loads(Path(lj).read_text(encoding="utf-8"))
        assert "证据与权重已刷新" in msg and "还有 2 个交易日" in msg, msg
        assert st["members"]["甲"]["evidence"]["score"] == score(21, 28, 35)
        assert set(LG.seat_weights()) == set(st["members"])
        assert all(w == 1.0 for w in LG.seat_weights().values())   # 样本 <10 不计质量

        # ⑤ 短名派生：公司名 + 营业部名；撞名以代码尾号区分
        assert LG._short_name("平安证券股份有限公司浙江分公司", "1", set()) == "平安浙江分公司"
        base = LG._short_name("华泰证券股份有限公司苏州吴中大道证券营业部", "1", set())
        assert base == "华泰苏州吴中大道"
        assert LG._short_name("华泰证券股份有限公司苏州吴中大道证券营业部", "10012345",
                              {base}) == "华泰苏州吴中大道#2345"

        # ⑥ 共击画像接在每日同步里、且在军团 tick 之后（读到当日名单）
        src = Path("ziyang/__init__.py").read_text(encoding="utf-8")
        assert "co_attack_stats()" in src
        assert src.index("legion.daily_tick()") < src.index("co_attack_stats()")
    finally:
        for k, v in keep.items():
            setattr(LG, k, v)
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS legion 每3个交易日从头重选")


def test_hotseats_board_and_vane_tags():
    """带节奏席位榜（2026-12-01 用户定向：做风向标 4板/5板候选的主力，原排序为辅助）：
    席位战绩只在涨停票上算；聚合通道/创业板不计；出手不足不参评；主力分 = 合力(买入榜
    ≥8家) + 当红 − 散户簇；排序键 = (−主力分, 原键)；当日龙虎榜未发布 → 未知、退回原键；
    留痕与回填；挂点顺序在风向标之前。全程离线。"""
    import tempfile
    from pathlib import Path
    import hotseats as HS

    tmp = tempfile.mkdtemp(prefix="zc_hot_")
    keep = {k: getattr(HS, k) for k in
            ("DAY_CACHE", "STATE_JSON", "HISTORY_JSON", "TAGS_CSV", "_fetch_day",
             "_fetch_detail", "_sleep")}
    d = dt.date
    cal = [d(2026, 11, 16) + dt.timedelta(days=i) for i in range(14)
           if (d(2026, 11, 16) + dt.timedelta(days=i)).weekday() < 5][:10]   # 10 个交易日
    iso = [x.isoformat() for x in cal]
    A = "甲证券股份有限公司上海分公司"      # 当红：买涨停票后溢价高（第 4 次买的不是涨停票）
    B = "乙证券有限责任公司北京知春路证券营业部"
    C = "丙证券股份有限公司杭州营业部"      # 只出手 1 次：不参评
    CH = "机构专用"                         # 聚合通道：不计
    D = "丁证券股份有限公司南京分公司"      # 只买创业板：主板口径下无事件
    CROWD_SEAT = "东方财富证券股份有限公司拉萨金融城南环路证券营业部"   # 散户簇
    OTHERS = [f"戊{i}证券股份有限公司第{i}营业部" for i in range(7)]    # 凑成合力
    rets = {A: [6.0, 5.0, 4.0, 8.0], B: [1.0, 2.0, 3.0, 1.0], C: [20.0], CH: [30.0] * 6,
            D: [15.0] * 5}
    days, name_code, r1, pct = {}, {}, {}, {}
    for i, day in enumerate(iso[:-1]):                    # 前 9 天：隔日结果已知
        rows = []
        for k, s in enumerate((A, B, C, CH, D)):
            if i < len(rets[s]):
                nm, code = f"股{k}{i}", ("300001" if s == D else f"6000{k}{i}")
                rows.append([s, f"10{k}", [nm]])
                name_code[nm], r1[(day, nm)] = code, rets[s][i]
                pct[(day, nm)] = 10.0
        days[day] = rows
    pct[(iso[3], "股03")] = 5.0                          # 甲这一笔买的不是涨停票
    days[iso[-1]] = ([[A, "100", ["涨停壹", "涨停贰"]], [B, "101", ["涨停贰"]],
                      [CROWD_SEAT, "102", ["涨停壹"]]]
                     + [[s, f"20{i}", ["涨停贰"]] for i, s in enumerate(OTHERS)])   # 当日榜
    name_code.update({"涨停壹": "600990", "涨停贰": "600991"})

    def fake_fetch_day(day):
        return days.get(day, [])

    def fake_fetch_detail(a, b):
        return dict(name_code), r1, pct

    try:
        for k in ("DAY_CACHE", "STATE_JSON", "HISTORY_JSON", "TAGS_CSV"):
            setattr(HS, k, os.path.join(tmp, Path(getattr(HS, k)).name))
        HS._fetch_day, HS._fetch_detail = fake_fetch_day, fake_fetch_detail
        HS._sleep = lambda: None
        st = HS.compute(cal, iso[-1])
        names = [m["short"] for m in st["members"]]
        assert names == ["甲上海分公司", "乙北京知春路"], names   # 丙只出手 1 次；丁只买创业板
        assert st["members"][0]["n"] == 3 and st["members"][0]["mean"] == 5.0   # 非涨停那一笔不算
        assert abs(st["baseline"] - 42 / 8) < 1e-9 and st["baseline_n"] == 8    # 涨停票、已完成
        assert st["members"][0]["today"] == ["涨停壹", "涨停贰"]
        # 当日命中：涨停贰被两个当红席位买入；那天没有榜单缓存 → None（未知≠0）
        assert HS.hits("600991", iso[-1]) == (2, sorted(names))
        assert HS.hits("600990", iso[-1]) == (1, ["甲上海分公司"])
        assert HS.hits("600990", iso[3]) is None
        lines = HS.section_lines(cal[-1])
        assert lines and "带节奏席位" in lines[0] and any("涨停壹" in x for x in lines)
        assert HS.section_lines(cal[-2]) == []                   # 没算过的日子整节省略
        # 候选席位结构与主力分：涨停贰=合力(9家)+当红 → +3；涨停壹=当红+散户簇 → 0；
        # 不在买入榜 → 0。留痕同日重跑整日替换
        rows = [{"code": "600990", "name": "涨停壹", "B": 4},
                {"code": "600991", "name": "涨停贰", "B": 5},
                {"code": "600888", "name": "没命中", "B": 4}]
        assert HS.annotate(rows, iso[-1]) == 2
        assert [(r["n_seats"], r["hot_n"], r["crowd"], r["seat_tier"]) for r in rows] == [
            (2, 1, True, 0), (9, 2, False, 3), (0, 0, False, 0)]
        assert rows[1]["hot_seats"] == sorted(names)
        assert HS.annotate(rows, iso[-1]) == 2
        tags = HS._tag_rows()
        assert len(tags) == 3 and all(t["date"] == iso[-1] for t in tags)
        ts = HS.tag_summary(iso[-1])
        assert {c: v["tier"] for c, v in ts.items()} == {"600990": 0, "600991": 3, "600888": 0}
        assert ts["600990"]["crowd"] is True and ts["600991"]["n_seats"] == 9
        # 排序键 = (−主力分, 原键)：主力分高者先，同分内按原键——原排序是辅助，没被抛弃
        key = HS.main_key(lambda r: r["name"])
        assert [r["name"] for r in sorted(rows, key=key)] == ["涨停贰", "没命中", "涨停壹"]
        bare = {"code": "x", "B": 4, "breaks": 0, "span": 4}
        assert HS.main_key(None)(bare) == (0, (-4, 0, 4, float("inf"), "9999", "x"))  # 无席位信息→原键
        # 龙虎榜未发布的日子：全部未知、不留痕
        rows2 = [{"code": "600990", "name": "涨停壹", "B": 4}]
        assert HS.annotate(rows2, iso[3]) == 0 and rows2[0]["seat_tier"] is None
        assert all(t["date"] != iso[3] for t in HS._tag_rows())
        # 回填：前一交易日的名额当时没留痕 → 用 vane 台账补上
        from vane import ledger as VL
        keep_rows = VL.rows_for
        VL.rows_for = lambda day: ([{"code": "600030", "name": "丙", "B": 4}]
                                   if day == cal[-2] else [])
        try:
            HS.compute(cal[:-1], iso[-2])                      # 前一日也算过榜单
            msg = HS.backfill_prev(cal, iso[-1])
            assert msg == f"｜回填 {iso[-2][5:]} 留痕 1 条", msg
            assert HS.backfill_prev(cal, iso[-1]) == ""         # 已有留痕 → 不重复回填
        finally:
            VL.rows_for = keep_rows
        # 挂点：带节奏席位在风向标之前同步（风向标要读它）；主报告独立成节；
        # vane 的排序键经 main_key 组合后才截名额
        import pipeline
        mods = [m[1] for m in pipeline._BYPASS_MODULES]
        assert mods.index("hotseats") < mods.index("vane")
        src = Path("report.py").read_text(encoding="utf-8")
        assert "hot_block = hotseats.section_lines(trade_date)" in src
        assert "vane_block + hot_block + bypass_warn + summary + watch" in src
        vsrc = Path("vane/__init__.py").read_text(encoding="utf-8")
        assert vsrc.index("hotseats.annotate(") < vsrc.index("hotseats.main_key(order_key)")
        assert vsrc.index("hotseats.main_key(order_key)") < vsrc.index("key=order_key")
    finally:
        for k, v in keep.items():
            setattr(HS, k, v)
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS hotseats 带节奏席位做风向标主力")


if __name__ == "__main__":
    # ── 运行目录隔离（全程有效，2026-12-02 复审 B-1）──────────────────────
    # 脚本入口此前只重定向了 TURNOVER_DIR 与 POOL_ARCHIVE，**漏了台账与状态
    # 文件**（vane 的 ledger.csv / last_scan.json / report_latest.txt、auction
    # 的台账、ziyang 的画像/台账、日历副本…）→ 合成数据被写进真实运行目录
    # （实测：台账里出现 "600001"/"甲一" 的假登记行，会在 T+1 被真实行情核验、
    # 永久污染「累计晋级率」指标）。
    # 现在与 pytest 入口（tests/conftest.py）**同源**：都走 outdir.configure
    # 整树下发，两处隔离强度一致。
    import tempfile as _tf
    import vane.screen as _VS
    import outdir as _OD
    _tmp_out = _tf.mkdtemp(prefix="zc_out_")
    _OD.configure(_tmp_out)
    # 风向标取数的离线隔离：断板日换手的补取不打网络——个别测试会自己再打
    # 补丁，还原时落回这里的桩
    _VS.daily_turnover = lambda *a, **k: {}
    test_main_board()
    test_limit_prices()
    test_build_candidates()
    test_cache_is_valid()
    test_window_dates()
    test_cache_store()
    test_pool_candidates()
    test_pool_candidates_dict()
    test_norm_pool_row_units()
    test_incremental_bars()
    test_second_board()
    test_gap_score_single_source()
    test_em_spot_units()
    test_spot_fallback_chain()
    test_watch_tier()
    test_open_pool()
    test_open_pool_tracking()
    test_slam_ledger()
    test_cycle_series()
    test_doctor()
    test_board_report()
    test_calibrate_summarize()
    test_cluster_inference()
    test_calibrate_forward_states()
    test_forward_tradable_metrics()
    test_forward_cache_schema()
    test_source_stratification()
    test_calibrate_features()
    test_calibrate_oos()
    test_ledger_health()
    test_report_plain_file()
    test_name_normalization()
    test_wrap_helpers()
    test_stats_line_daily_equal_weight()
    test_report_summary()
    test_no_lookahead_fields()
    test_module_contracts()
    test_limit_price_matches_exchange()
    test_ziyang_limit_price_matches_trade_rules()
    test_calib_facade()
    test_forward_safe_write()
    test_calib_nodata_row_kept()
    test_research_scan_window_and_lianban()
    test_ledger_backfill_settlement()
    test_watchlist_block()
    test_watchlist_unified_score()
    test_ziyang_xgb_missing_falls_back_to_logistic()
    test_vane_booster_cache_invalidated_on_replace()
    test_ziyang_progress()
    test_ziyang_bars_batch()
    test_ziyang_bars_batch_retry()
    test_ziyang_snapshot_fresh()
    test_ziyang_baostock_layer()
    test_ziyang_judgement_baseline_recall()
    test_ziyang_snap_reuse_and_calendar()
    test_vane_streak()
    test_vane_ranking()
    test_vane_scan_pipeline()
    test_vane_report_guard()
    test_vane_section()
    test_vane_model_samples()
    test_vane_model_train_score()
    test_vane_model_ensure()
    test_vane_zspace_guards_artifact_drift()
    test_vane_refit_preserves_trained_at()
    test_auction_guard_and_parse()
    test_auction_collect_offline()
    test_auction_all_skipped_not_collected()
    test_fstore_text_contract()
    test_mood_missing_pool_day()
    test_history_pool_source_label()
    test_ledger_tracking_protection()
    test_round3_fstore_calendar_prune()
    test_round3_cache_and_bars_guards()
    test_round3_kline_sources()
    test_round3_pools_backfill_research_stats()
    test_pool_raw_stale_snapshot()
    test_round3_auction_report_gates()
    test_round3_vane_model_space()
    test_round3_ziyang_guards()
    test_round4_optimization_equivalences()
    test_vane_turn_gate()
    test_vane_turn_gate_off_mode()
    test_vane_turnfuse_shadow()
    test_run_after_report_chain()
    test_legion_reselect_every_three_trading_days()
    test_hotseats_board_and_vane_tags()
    test_vane_turnover_breaker_granularity()
    test_fetch_turnover_mixed_source_failure_propagates()
    test_turnover_format_drift_counts_as_source_failure()
    test_turnover_sina_schema_and_finite_gaps()
    test_trade_rules()
    test_mood_stages()
    test_concept_boards_parse()
    test_end_to_end_report()
    test_clock_guards_timezone()
    test_fstore_concurrent_same_target()
    test_vane_pool_fetch_failure_aborts_registration()
    test_outdir_propagation()
    test_bypass_sync_failure_visible_in_report()
    test_analyzer_board_kline_not_serialized()
    test_vane_turnover_batch_write()
    test_http_guard_and_sina_https()
    test_http_guard_dns_jitter_retried()
    test_calib_pvalue_df_switch()
    test_cache_split_parts()
    test_doctor_counts_low_price_sealed()
    test_ziyang_limit_thresholds_single_source()
    test_research_scan_universe_records()
    test_cache_shard_generation_consistency()
    test_spot_save_failure_invalidates_commit()
    test_partial_spot_result_not_committed()
    test_work_env_outdir_full_tree()
    test_vane_pool_parse_failure_is_not_empty_pool()
    test_pool_raw_positive_tc_empty_is_failure()
    test_pool_raw_empty_pool_needs_explicit_tc_zero()
    test_http_fresh_drops_pool_on_all_paths()
    test_sync_status_structured_failure()
    test_ziyang_auction_degraded_sync_status()
    test_ziyang_internal_degradation_and_empty_calendar()
    test_history_pool_backfill_commits_result()
    test_run_daily_batch_aggregates_exit_code()
    test_prune_spares_fresh_tmp()
    test_report_write_failure_propagates()
    test_research_scan_env_outdir()
    test_ziyang_xgb_train_error_propagates()
    test_ziyang_ledger_backend_stratified()
    test_ziyang_ensure_model_refuses_unusable_xgb_fallback()
    test_ziyang_bars_cache_seat_independent()
    test_ziyang_submodule_paths_rebind_on_outdir()
    test_ziyang_memo_invalidated_on_rebind()
    print("\n全部离线测试通过")
