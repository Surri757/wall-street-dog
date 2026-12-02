# -*- coding: utf-8 -*-
"""情绪风向标模块（vane）。

筛选对象：下一交易日 4板晋级5板 / 5板晋级6板 的主板票，名额 TOP_N=3。
板数不要求连续（连板优先），但同一轮内相邻两板间隔 ≤ MAX_GAP 个交易日
——久远断档即重置（情绪延续性优先）。定位是**观察标**（市场空间/分歧的
锚点），不是买入清单：只挂主报告摘要行 + 独立报告，不进明日关注清单。

━━━ 已接入主工程（约定：主报告**独立区块**，不并入决策摘要/关注清单） ━━━

    work / python main.py 复盘最新交易日时自动调用 daily_sync()：
    拉窗口涨停池 → 回溯本轮板数 → 排序取名额 → 台账登记（预注册纪律）。
    历史日期查看与盘中自动跳过；失败只打一行警告，不阻断主流程。
    report.py 渲染「▎情绪风向标」独立区块（section_lines，零网络只读台账）；
    完整报告（板链/梯队/落选观察）在 out/research/vane/report_latest.txt，
    CLI: python -m vane report。

    独立运行仍有完整 CLI：
    python -m vane scan [--date YYYYMMDD] | verify | report

━━━ 程序化接口（供主工程/研究脚本调用） ━━━

    vane.daily_sync(trade_date)     # -> str  当日筛选+登记（幂等，含当日重登）
    vane.section_lines(trade_date)  # -> list[str] 主报告独立区块（零网络）
    vane.verify_pending()           # -> str  核验台账并返回摘要
"""
from __future__ import annotations

import datetime as dt

import clock
from syncmsg import SyncMsg

__all__ = ["daily_sync", "section_lines", "verify_pending"]
__version__ = "2.0.0"


def daily_sync(trade_date: dt.date | None = None,
               calendar: list | None = None,
               now: dt.datetime | None = None) -> str:
    """当日同步：核验标签 → 三日门 → 模型评分主排 → 登记 → 报告 → 每日微调。

    幂等，可重复跑。守卫：trade_date 非最新已收盘交易日（历史查看）或
    盘中（<15:05）→ 跳过。模型任一环节失败回退启发式排序（留痕不静默）。
    calendar：入口层已拉的交易日历（免重复下载；None 则自取）。
    now：可注入的「当前时刻」（测试用；默认走**北京时间** clock.now_cn——
    此前用宿主机本地钟，非北京时区时 15:05 守卫整体平移 8 小时）。
    """
    from data_source import resolve_trade_date, trade_calendar

    from . import config as C
    from . import ledger, report
    from .engine import select
    from .screen import build_rows

    anchor = resolve_trade_date(None, calendar=calendar or trade_calendar())
    trade_date = trade_date or anchor
    if trade_date != anchor:
        return f"风向标跳过（{trade_date} 非最新已收盘交易日）"
    now = clock.now_cn() if now is None else now
    if trade_date == now.date() and now.time() < clock.after_close_time():
        return "风向标跳过（盘中，收盘后运行）"

    # 0) 核验到期 pending（标签回填——模型训练数据源，先于训练）
    try:
        ledger.verify(trade_date)
    except Exception as e:                     # noqa: BLE001 核验失败不阻断
        print(f"[风向标] 核验失败（{type(e).__name__}: {e}），不影响后续")

    # 1) 三日门（自动重训/坏件自愈/回退护栏；失败→启发式排序并留痕）
    meta, mnote = None, ""
    try:
        from . import model
        meta, mnote = model.ensure_model(trade_date)
    except Exception as e:                     # noqa: BLE001
        mnote = f"模型异常（{type(e).__name__}: {e}），启发式排序"
        print(f"[风向标] {mnote}")

    # 2) 候选构建 → 模型评分主排（模型可用）→ 名额截断
    built = build_rows(trade_date)
    if built.get("error"):
        # 失败也要留痕：主报告区块据此渲染「本次放弃」，用户才分得清
        # 「今天没信号」与「模块挂了/数据缺了」（此前直接 return，整节省略）
        miss = built.get("miss_days") or []
        try:
            ledger.mark_scanned(trade_date, 0, len(miss),
                                 miss_day_list=miss,
                                 error=built["error"])
        except Exception as e:                     # noqa: BLE001 留痕失败不阻断
            print(f"[风向标] 失败留痕写入异常（{type(e).__name__}: {e}）")
        # 结构化失败状态（复审#5）：普通字符串会被 pipeline 记成 ok:true，
        # sync_status.json 失真、主报告失败提示不出现
        return SyncMsg(f"风向标：{built['error']}", ok=False, error=built["error"])
    rows = built["rows"]
    # 席位结构（2026-12-01 用户定向：带节奏席位做主力，原模型排序降为辅助）：给候选行
    # 算买入榜席位家数 / 当红席位 / 散户簇 → 主力分 seat_tier，并留痕到 hotseats/tags.csv。
    try:
        import hotseats
        hotseats.annotate(rows, f"{trade_date:%Y-%m-%d}")
    except Exception as e:                     # noqa: BLE001
        print(f"[风向标] 席位结构失败（{type(e).__name__}: {e}），按原排序")
    if meta:
        try:
            from . import model
            rows = model.apply_ranking(rows, trade_date, meta)
            order_key = model.model_rank_key()
        except Exception as e:                 # noqa: BLE001 评分失败回退启发式
            print(f"[风向标] 评分失败（{type(e).__name__}: {e}），启发式排序")
            meta, rows = None, built["rows"]
            order_key = None
    else:
        order_key = None
    # 排序键 = (−seat_tier, 原键)：主力分高者先占名额，同分之内仍按模型/启发式
    try:
        import hotseats
        order_key = hotseats.main_key(order_key)
    except Exception as e:                     # noqa: BLE001
        print(f"[风向标] 席位主力排序不可用（{type(e).__name__}: {e}），按原排序")
    picks, bench = select(rows, top_n=C.TOP_N, board_range=C.BOARD_RANGE,
                          key=order_key, gate=C.TURN_GATE_MODE)
    for i, r in enumerate(picks, 1):
        r["rank"] = i
        r["group"] = f"{r['B']}to{r['B'] + 1}"
    # 换手门槛留痕：过线数/入围数；被挡下的候选记进 last_scan，主报告区块如实展示
    in_range = [r for r in rows if int(r.get("B") or 0) in C.BOARD_RANGE]
    n_pass = sum(1 for r in in_range if r.get("turn_ok") is not False)
    gated = [{"code": r["code"], "name": r["name"], "label": r["label"],
              "B": r["B"], "turn_hi": r.get("turn_hi"),
              "turn_days": r.get("turn_days"), "turn_miss": r.get("turn_miss", 0)}
             for r in in_range if r.get("turn_ok") is False]
    result = dict(built, picks=picks, bench=bench, model_meta=meta,
                  model_note=mnote)

    # 3) 登记（含 model_version/model_score/shadow_rank/换手统计 归因列）+ 留痕
    # 缺池日写进登记行 note：事后翻台账仍能看出这天的板数是在缺数据前提下算的
    miss_days = built.get("miss_days") or []
    note = ("缺池日 " + "、".join(miss_days)) if miss_days else ""
    rmsg = ledger.register(trade_date, picks, regen_same_day=True, note=note)
    # 3a) 换手融合影子（只影子，不切生产）：与生产名单并排留痕；任何失败隔离
    try:
        from . import turnfuse
        result["turnfuse"] = turnfuse.shadow(rows, order_key, trade_date)
    except Exception as e:                     # noqa: BLE001 影子失败不影响生产
        print(f"[风向标] 换手融合影子异常（{type(e).__name__}: {e}），不影响主排")
        result["turnfuse"] = {"status": f"shadow_error:{type(e).__name__}"}
    ledger.mark_scanned(trade_date, len(picks),
                        len(miss_days), gated=gated,
                        miss_day_list=miss_days, turnfuse=result.get("turnfuse"))

    # 3b) premium11 溢价影子对照：独立工件/台账，只出影子榜；任何失败留痕，
    #     不阻断旧晋级模型主排与后续微调。须在 report.render 前挂入 result，
    #     影子区块才能随主报告落盘。
    try:
        from . import premium_model
        premium = premium_model.daily_shadow(trade_date, rows, meta)
        result["premium_shadow"] = premium
    except Exception as e:                     # noqa: BLE001 影子链路失败隔离
        print(f"[风向标] 溢价影子异常（{type(e).__name__}: {e}），不影响旧链路")
        result["premium_shadow"] = {"status": f"shadow_error:{type(e).__name__}"}

    report.render(result)

    try:
        if meta:
            from . import model
            model.retrain_diff(rows, trade_date)
    except Exception as e:                     # noqa: BLE001 对照失败不阻断
        print(f"[风向标] 新旧对照失败（{type(e).__name__}: {e}）")

    # 4) 每日微调（影响明日；xgb warm-start / logreg 重算；幂等守卫）
    try:
        if meta:
            from . import model
            fmsg = model.refit_today(trade_date)
        else:
            fmsg = "微调跳过（无模型）"
    except Exception as e:                     # noqa: BLE001 微调失败不阻断
        fmsg = f"微调异常（{type(e).__name__}）"
        print(f"[风向标] {fmsg}")

    lad = result.get("ladder") or {}
    lad_s = "｜".join(f"{b}板×{n}" for b, n in list(lad.items())[:3])
    m_s = (f"｜模型 {meta.get('version')}·{mnote}" if meta
           else f"｜{mnote}")
    ps = result.get("premium_shadow") or {}
    p_s = (f"｜溢价影子 {ps.get('status')}"
           + ("·SCREENING" if ps.get("screening") else "")) if ps.get("status") else ""
    # 断板日换手率取不到 = 该票可能被误挡：必须大声说出来，不能淹没在明细里
    lack = [f"{r['name']}×{r['turn_miss']}天" for r in in_range if r.get("turn_miss")]
    l_s = f"｜⚠换手缺数据（该票按已知天数判定，稍后重跑可补）：{'、'.join(lack)}" if lack else ""
    gate_s = (f"换手达标 {n_pass}/{len(in_range)}（不占名额）" if C.TURN_GATE_MODE == "off"
              else f"换手门槛 {n_pass}/{len(in_range)}")
    tf = result.get("turnfuse") or {}
    tf_s = (f"｜融合影子重合 {tf.get('overlap')}/{C.TOP_N}"
            if tf.get("status") == "ok" else "")
    return (f"风向标同步：名额 {len(picks)}/{C.TOP_N}"
            f"｜{gate_s}"
            f"｜梯队 {lad_s or '无2板+'}｜{m_s}｜{fmsg}｜{rmsg}{p_s}{tf_s}{l_s}")


def section_lines(trade_date: dt.date) -> list[str]:
    """主报告开头独立区块（零网络只读台账）：情绪风向标，关注清单同款规格。

    用户约定（2026-11-22）：单独列出来、放报告开头、显眼展示（星级+加粗，
    对齐明日关注清单视觉语言）；不并入「明日决策摘要」，也不进关注清单
    统一关注分。星级 = 模型 score100 当日归一分档（≥67★★★ / ≥34★★☆ /
    其余★☆☆）；模型未启用时不挂星（不伪造档位）。

    当日已跑但无候选 → 明示空缺（区分空间断层与模块未跑）；
    当日未跑（无台账也无 last_scan 痕迹）→ 返回 [] 整节省略。
    """
    import termstyle as T

    from . import config as C
    from . import ledger

    C_TURN_DAYS, C_TURN_PCT = C.TURN_GATE_DAYS, C.TURN_GATE_PCT

    def _seal(v) -> str:
        try:
            return f"{float(v):.2f}"
        except (TypeError, ValueError):
            return "—"

    def _fbt(v) -> str:
        v = str(v or "")
        return f"{v[:2]}:{v[2:]}" if len(v) == 4 else "—"

    def _score_num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    def _stars(score100):
        s = _score_num(score100)
        if s is None:
            return ""
        return T.stars3(0 if s >= 66.7 else (1 if s >= 33.4 else 2))

    rows = ledger.rows_for(trade_date)
    mark = ledger.scanned_on(trade_date)
    if not rows and not mark:
        return []
    # 席位结构留痕（hotseats.tags.csv）：零网络只读，有记录才显示
    try:
        import hotseats
        seat_of = hotseats.tag_summary(trade_date.isoformat())
    except Exception:                          # noqa: BLE001
        seat_of = {}
    tf = (mark or {}).get("turnfuse") or {}
    contrib_of = tf.get("contrib") or {} if tf.get("status") == "ok" else {}
    lines = [
        T.bold("▎情绪风向标（4板晋5 / 5板晋6 · 三名额 · 明日晋级观察）"),
        "─" * 78,
    ]
    # 三日模型状态行（坏件/缺失=不显示；模型不可用日由 picks 行 model_version 空
    # 串在台账中留痕，by_model_version 对照不受影响）
    try:
        from . import model as _m
        m = _m._meta_load()
        if m and m.get("ok"):
            lines.append(
                f"  模型 {m['version']} · {m['n_rows']}行样本 · 基率 "
                f"{m['base_rate']}% · cutoff {m['cutoff']}"
                + (" · 已微调" if m.get("finetuned") else ""))
    except Exception:                          # noqa: BLE001 模型行失败不阻断
        pass
    if not rows:
        lines.append(T.dim("  （今日无 4板/5板 晋级候选——空间断层或情绪冰点，"
                           "如实空缺）"))
    # 本次放弃（池取数失败等）→ 必须明示，不能让读者把「模块挂了」误读成
    # 「今天没信号」
    err = str((mark or {}).get("error") or "")
    if err:
        lines.append(T.dim(f"  ⚠ 本次放弃登记：{err}"))
    # 缺池日：此前只落 last_scan.json、从不渲染——用户日常读的 report_latest.txt
    # 完全看不出某天池数据缺失（板数可能被低估，真 4/5 板股会因此不进候选）
    miss_list = [str(x) for x in ((mark or {}).get("miss_day_list") or [])]
    if miss_list:
        shown = "、".join(miss_list[:6])
        more = f"等{len(miss_list)}天" if len(miss_list) > 6 else ""
        lines.append(T.dim(f"  ⚠ 池缺日 {len(miss_list)} 天（{shown}{more}）"
                           "——板数可能被低估，可重跑补齐"))
    for r in rows:
        stars = _stars(r.get("score100"))
        star_s = f"{stars} " if stars else ""
        ms = _score_num(r.get("model_score"))
        ms_s = f"模型分{ms:+.2f} " if ms is not None else ""
        shadow = r.get("shadow_rank")
        shadow_s = f"影子#{shadow}" if shadow else ""
        seat = seat_of.get(r["code"])
        seat_s = ""
        if seat:
            tier = seat["tier"]
            flags = (("合力" if seat["n_seats"] >= 8 else "")
                     + ("·当红" if seat["hot_n"] else "") + ("·散户簇" if seat["crowd"] else ""))
            seat_s = f" ｜{T.bold(f'席位分{tier:+d}')}" + (f"（{flags.strip('·')}）" if flags else "")
        lines.append(
            f"  {star_s}#{r['rank']} {T.cyan(r['code'])} "
            f"{T.bold(r['name'])} {r['label']}(晋{int(r['B']) + 1})"
            f"  {ms_s}{shadow_s}".rstrip() + seat_s)
        chain = str(r.get("round_dates") or "")
        parts = chain.split("|")
        chain_s = "→".join(x[5:] if len(x) >= 10 else x for x in parts) \
            if parts and parts[0] else ""
        detail = f"封成比{_seal(r['seal_ratio'])} · {_fbt(r['fbt'])}封"
        if r.get("industry"):
            detail += f" · {r['industry']}"
        if r.get("turn_days"):
            detail += f" ｜ 高换手 {r['turn_hi']}/{r['turn_days']} 天"
        tc = contrib_of.get(r["code"])
        if tc is not None:
            detail += f" ｜ 换手项 {tc:+.2f}"
        lines.append(f"     {detail}"
                     + (f" ｜ 板链 {chain_s}" if chain_s else ""))
        if seat:
            lines.append(T.dim(f"     买入榜 {seat['n_seats']} 家席位"
                               + (f" ｜ 当红：{'、'.join(seat['hot_seats'])}" if seat["hot_seats"] else "")
                               + (" ｜ 散户簇在场" if seat["crowd"] else "")))
    # 换手未达标：off 模式只作参考，且只列没进名额的；hard 模式保留旧标题
    gated = (mark or {}).get("gated") or []
    rest = [g for g in gated if g["code"] not in {r["code"] for r in rows}]
    if rest:
        head = ("换手未达标（仅参考，不占名额）：" if C.TURN_GATE_MODE == "off" else
                f"换手门槛外（本轮换手≥{C_TURN_PCT:g}% 不足 {C_TURN_DAYS} 天，不占名额）：")
        lines.append(T.dim(f"  {head}"))
        for g in rest:
            miss = f"·{g['turn_miss']} 天缺数据" if g.get("turn_miss") else ""
            lines.append(T.dim(f"    {g['code']} {g['name']} {g['label']}"
                               f"（高换手 {g.get('turn_hi')}/{g.get('turn_days')} 天{miss}）"))
    try:
        from . import turnfuse as _tf
        lines += _tf.mark_lines(tf)
    except Exception:                          # noqa: BLE001
        pass
    if seat_of:
        n_join = sum(1 for v in seat_of.values() if v["n_seats"] >= 8)
        lines.append(T.dim(f"  席位分（买入榜≥8家 +2｜当红 +1｜散户簇 −1；同分内按模型）："
                           f"今日封板 {len(seat_of)} 只留痕，合力 {n_join} 只"))
    s = ledger.summary()
    if s.get("n"):
        rate = s.get("promote_rate")
        rate_s = f"（{rate:.0f}%）" if isinstance(rate, (int, float)) else ""
        lines.append(T.dim(f"  台账:晋级 {s['promoted']}/{s['n']}{rate_s}"
                           " · 全量详情: out/research/vane/report_latest.txt"
                           "（python -m vane report）"))
    else:
        lines.append(T.dim("  台账:待核验 · 全量详情: "
                           "out/research/vane/report_latest.txt"))
    lines.append("")                        # 与后续区块的呼吸空行
    return lines


def verify_pending(today: dt.date | None = None) -> str:
    """核验台账 pending 行（拉次日后首根日K回填晋级结果）。"""
    from . import ledger
    return ledger.verify(today)
