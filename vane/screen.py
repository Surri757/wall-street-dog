# -*- coding: utf-8 -*-
"""编排层：拉窗口涨停池 → engine 回溯 → 附封板质量/梯队上下文 → 产出名单。

数据通道全走 data_source 门面现成导出（pool_raw/parse_pool/trade_calendar），
每天 1 次请求、6 秒快速失败、进程内 memo。

**取数失败 ≠ 该日无板（2026-12-02）**：此前 `parse_pool("zt", pool_raw(...))`
把 pool_raw 的 None（断连 / 超出东财 3 周保留期）静默变成空池 —— 取数失败与
「合法空池」在上层被抹平为同一个 []。后果：窗口内历史日取数失败 → 本轮板数 B
被低估 → 真 4/5 板股不进候选 → **不进不可改写的预注册台账**（事后无法补记），
而 miss_days 只落在 last_scan.json，主报告从不渲染，用户完全看不出缺了哪几天。

现在三态分明（pool_raw + pool_status）：
  - ok      拿到池行（可能是合法空池 []）→ 按该日无板/有板处理
  - nodata  上游明确答复无该日数据（超出保留期，永久不可得）→ 记入缺日，
            **不放弃登记**（放弃等于永久关掉本模块：窗口 20 日里有近半在
            保留期外），但缺日必须进主报告 + 台账 note（板数可能被低估）
  - error   真故障（断连/格式漂移，可重试）→ **整体放弃当日登记**（与当日
            池取不到的处理一致），错误与缺日一并留痕，主报告明示「本次放弃」

脏数据单点收敛：池字段的 NaN（东财 null/缺位）在本层统一清成 None，
下游 engine/report/ledger 只判 None，不再各自散写 v==v 判断。
"""
from __future__ import annotations

import datetime as dt

from data_source import parse_pool, pool_raw, pool_status, trade_calendar

from . import config as C
from . import turnover
from .engine import label, select, streak
from .turnover import daily_turnover


def _is_main_board(code: str) -> bool:
    # 不复用 candidates.is_main_board：旁路子包自持惯例（同 ziyang），
    # 前缀口径经 vane.config 转发自主 config 单一事实源
    return code.startswith(C.MAIN_BOARD_PREFIXES)


def _num_or_none(v) -> float | None:
    """池数值字段 NaN → None（缺失的统一表达；正常值原样透传）。"""
    return v if v is not None and v == v else None


def _ymd(d: dt.date) -> str:
    return f"{d:%Y%m%d}"


def _turn_stats(code: str, st: dict, cal_str: list[str],
                zt_by_day: dict) -> dict:
    """本轮换手统计（换手门槛，口径见 vane.config.TURN_GATE_*）。

    本轮交易日 = 首板日到今日的全部交易日（涨停日 + 断板日）。涨停日取当日涨停池行
    的换手率；其余日子（断板日，以及池行缺换手的涨停日）向 daily_turnover 补取
    ——**每一天的换手都要补齐**，哪怕凭已知天数就已过线（逐日序列要完整给用户看；
    取数顺序见 vane.turnover：本地库优先、多源互备）。实在取不到的日子记为「缺」，
    不当成 0：turn_ok 按已知天数判定，turn_miss 如实留痕并报警。

    返回 turn_days（本轮交易日数）/ turn_hi（换手≥门槛的天数）/ turn_miss（缺数据
    天数）/ turn_max（本轮单日最高换手%）/ turn_seq（逐日换手%，"|" 分隔，缺=—）
    / turn_ok（是否过门槛）。
    """
    board = set(st["round_dates"])
    days = cal_str[cal_str.index(st["round_dates"][0]):
                   cal_str.index(st["round_dates"][-1]) + 1]
    seq: list[float | None] = []
    for d in days:
        row = zt_by_day.get(d, {}).get(code) if d in board else None
        t = _num_or_none(row["turnover"]) if row is not None else None
        seq.append(100.0 * t if t is not None else None)
    lack = [d for t, d in zip(seq, days) if t is None]
    if lack:
        # defer_write=True：取到的换手只入缓冲，全部候选处理完统一 flush
        # （逐点写盘会把当日整表 5000 行重写一遍：8 只 × 20 日 = 80 万行 I/O）
        got = daily_turnover(code, dt.date.fromisoformat(days[0]),
                             dt.date.fromisoformat(days[-1]), lack,
                             defer_write=True)
        seq = [t if t is not None else got.get(d) for t, d in zip(seq, days)]
    known = [t for t in seq if t is not None]
    n_hi = sum(1 for t in known if t >= C.TURN_GATE_PCT)
    return {"turn_days": len(days), "turn_hi": n_hi,
            "turn_miss": len(seq) - len(known),
            "turn_max": round(max(known), 1) if known else None,
            "turn_seq": "|".join("—" if t is None else f"{t:.1f}" for t in seq),
            "turn_ok": n_hi >= C.TURN_GATE_DAYS}


def _window_days(trade_date: dt.date, window: int) -> tuple[list[dt.date], bool]:
    """窗口交易日（旧→新，含 trade_date）。只用交易日历；日历不可用或未覆盖
    复盘日返回 ([], False)，由 build_rows 判为本次放弃。

    不做「非空池=交易日」的池试探降级：历史池对非交易日会回声最后一个交易日
    的数据（backfill.py 实测 8/29 周六与 8/28 池完全一致）——回声日会让周五
    的板被数三次，B/span 虚高，而结果会写进不可改写的预注册台账、并进入
    训练样本。日历坏了就放弃当天，明日重跑。
    """
    cal = trade_calendar()
    past = [d for d in cal if d <= trade_date][-window:]
    if past and past[-1] == trade_date:
        return past, True
    return [], False


def scan(trade_date: dt.date, window: int = C.WINDOW,
         order_key=None) -> dict:
    """跑一次完整筛选。返回 dict（picks/bench/ladder/miss_days/...），不写任何盘。

    order_key 缺省=启发式排序；模型主排时由 daily_sync 传入 model_rank_key
    （先 apply_ranking 出分，再以模型键截断名额）。
    """
    built = build_rows(trade_date, window)
    if built.get("error"):
        return built
    picks, bench = select(built["rows"], top_n=C.TOP_N,
                          board_range=C.BOARD_RANGE, key=order_key,
                          gate=C.TURN_GATE_MODE)
    for i, r in enumerate(picks, 1):
        r["rank"] = i
        r["group"] = f"{r['B']}to{r['B'] + 1}"
    built["picks"], built["bench"] = picks, bench
    return built


def build_rows(trade_date: dt.date, window: int = C.WINDOW) -> dict:
    """纯数据层：拉窗口池 → 今日候选行（不选名额）。scan 的分解步骤，
    供模型评分链复用（daily_sync：build_rows → apply_ranking → select）。"""
    past, cal_ok = _window_days(trade_date, window)
    if not cal_ok or len(past) < 2:
        return {"error": f"{trade_date} 无法确定窗口交易日（非交易日，或交易日历"
                         "不可用/未覆盖该日）——本次筛选放弃，不登记"}
    cal_str = [f"{d:%Y-%m-%d}" for d in past]

    # 1) 拉窗口内每日涨停池（收盘封板口径），聚合出每票涨停日集合
    zt_by_day: dict[str, dict[str, dict]] = {}       # iso日 → {code: 归一行}
    miss_days: list[str] = []      # 窗口内**无可用池数据**的日（缺数据日）
    fail_days: list[str] = []      # 其中「真故障」（可重试）→ 放弃当日登记
    nodata_days: list[str] = []    # 其中「上游明确无数据」（永久不可得）
    empty_pool_days: list[str] = []  # 上游答复**合法空池**（该日确实无板）
    for d, iso in zip(past, cal_str):
        ymd = _ymd(d)
        raw = pool_raw("zt", ymd)
        if raw is None:
            miss_days.append(iso)
            # 只有**确知的真故障**（error）才放弃登记：上游明确答复无该日数据
            # （nodata，超出保留期，永久不可得）或状态未知（unknown，自定义
            # pool_raw 实现/测试替身）都按「该日无板」处理并记入缺日。
            st = pool_status("zt", ymd)
            if st == "error":
                fail_days.append(iso)
            elif st == "nodata":
                nodata_days.append(iso)
            continue
        rows = parse_pool("zt", raw)
        if not rows:
            if raw:
                # 非空 raw 但 0 行解析成功 = 接口格式漂移（真故障，可重试）。
                # 复审#3：此前与合法空池混为一谈记入 empty_pool_days —— 板数 B
                # 被低估，真 4/5 板股不进候选、永久漏记不可改写的台账。
                # 只有 raw == []（上游明确答复该日无板）才是合法空池。
                miss_days.append(iso)
                fail_days.append(iso)
                continue
            # 合法空池（上游答复「该日无板」）→ 该日**确实无板**，不是缺数据。
            # 2026-12-02 复审 B-14：此前把它也计入 miss_days → 主报告渲染
            # 「池缺日 N 天——板数可能被低估」，与「上游明确答复无该日数据」
            # 混为一谈。现在单独记 empty_pool_days，**不计入缺日**。
            # （A股交易日涨停池恒非空，实际影响极小，但口径要准。）
            empty_pool_days.append(iso)
            continue
        zt_by_day[iso] = {r["code"]: r for r in rows}
    today_iso = cal_str[-1]
    today_pool = zt_by_day.get(today_iso)
    if today_pool is None:
        # 当日池取不到（含上游答复合法空池 raw==[]）→ 结构化 error 放弃登记。
        # 复审#3 明确：今日空池「已有结构化 error 并放弃登记」是既定口径，本条
        # 只针对历史日非空坏格式。当日若改登记空名单，会在 regen_same_day=True
        # 下抹掉当日早先登记（ledger.register picks=[]），故保持放弃。
        return {"error": f"{today_iso} 涨停池拉取失败，本次筛选放弃（明日重跑）",
                "miss_days": miss_days, "fail_days": fail_days,
                "nodata_days": nodata_days, "empty_pool_days": empty_pool_days}
    if fail_days:
        # 窗口内某日**取数失败**（断连/格式漂移，可重试）→ 本轮板数 B 可能被
        # 低估，真 4/5 板股会因此不进候选；台账一经写入不得改写（事后无法
        # 补记）→ 与「当日池取不到」同款处理：整体放弃当日登记，缺日留痕。
        return {"error": (f"窗口内涨停池取数失败（{'、'.join(fail_days)}）——"
                          f"本轮板数可能被低估，本次筛选放弃、不登记（可重试）"),
                "miss_days": miss_days, "fail_days": fail_days,
                "nodata_days": nodata_days, "empty_pool_days": empty_pool_days}
    # 本地换手库：把已经拿到的换手率存下来（涨停池各行 + 当日全市场快照，都是
    # 现成的数据）——以后任何一天先查本地，不再看接口当天的脸色
    for iso_d, pool in zt_by_day.items():
        turnover.record(iso_d, {c: 100.0 * t for c, r in pool.items()
                                if (t := _num_or_none(r["turnover"])) is not None})
    turnover.record_snapshot(today_iso)
    turnover.prune()

    zt_dates_of: dict[str, list[str]] = {}           # code → 窗口内涨停日
    for iso, pool in zt_by_day.items():
        for code in pool:
            zt_dates_of.setdefault(code, []).append(iso)

    # 2) 今日封板的主板非 ST 票逐只回溯本轮板数
    rows: list[dict] = []
    ladder: dict[int, int] = {}                      # 本轮板数 B ≥ 2 → 家数（主板）
    for code, prow in today_pool.items():
        if not _is_main_board(code):
            continue
        if C.EXCLUDE_ST and "ST" in prow["name"].upper():
            continue
        st = streak(zt_dates_of.get(code, []), today_iso, cal_str, C.MAX_GAP)
        if st is None:
            continue
        amount = prow["amount"]
        fund = prow["fund"]
        row = {
            "code": code, "name": prow["name"],
            "B": st["B"], "span": st["span"], "breaks": st["breaks"],
            "round_dates": st["round_dates"], "label": label(st),
            "close": prow["close"], "pct": prow["pct"],
            "amount": amount,                      # 当日成交额（换手融合影子用）
            "fbt": prow["fbt"], "industry": prow["industry"],
            "ltsz": _num_or_none(prow["ltsz"]),
            "seal_ratio": (round(fund / amount, 2)
                           if fund == fund and amount > 0 else None),
        }
        # 换手门槛只对占名额的板数组（4/5 板）算；其余板数组不涉及，不白花请求
        if st["B"] in C.BOARD_RANGE:
            row.update(_turn_stats(code, st, cal_str, zt_by_day))
        rows.append(row)
        if st["B"] >= 2:
            ladder[st["B"]] = ladder.get(st["B"], 0) + 1

    # 换手取数阶段只 stage 不写盘（逐点写盘会把当日整表 5000 行重写一遍）：
    # 全部候选处理完一次性 flush（每个日期一次整表写）
    turnover.flush()

    return {
        "trade_date": today_iso,
        "window": len(cal_str),
        "miss_days": miss_days,
        "fail_days": fail_days,
        "nodata_days": nodata_days,
        "empty_pool_days": empty_pool_days,   # 上游答复合法空池（非缺数据）
        "rows": rows,                      # 候选行（不选名额——名额在 scan/模型链）
        "ladder": dict(sorted(ladder.items(), reverse=True)),
        "n_today_mb_zt": len(rows),        # 今日主板封板数（非ST）
    }
