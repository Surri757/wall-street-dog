# -*- coding: utf-8 -*-
"""渲染层：情绪风向标独立报告（out/research/vane/report_latest.txt 纯文本）。

契约：result 为 screen.scan 的返回 dict；error 结果只返回文本不落盘——
report_latest.txt 始终保留最近一次成功筛选的完整报告。
"""
from __future__ import annotations

import fstore

from . import config as C
from . import ledger as LG

RULE_W = 68


def _fmt_seal(v) -> str:
    """封成比显示（None=缺失，上游 screen 已把 NaN 统一清成 None）。"""
    return f"{v:.2f}" if v is not None else "—"


def _ltsz_yi(v) -> str:
    """流通市值（亿元）显示。"""
    return f"{v / 1e8:.0f}亿" if v is not None else "—"


def _fbt_hhmm(v: str) -> str:
    return f"{v[:2]}:{v[2:]}" if v else "—"


def _turn_line(r: dict) -> str:
    """本轮逐日换手（首板→今日，含断板日；%）与高换手天数。"""
    seq = "→".join(str(r.get("turn_seq") or "").split("|"))
    miss = r.get("turn_miss") or 0
    return (f"     本轮换手% {seq}｜≥{C.TURN_GATE_PCT:g}% {r.get('turn_hi')}"
            f"/{r.get('turn_days')} 天"
            + (f"（{miss} 天缺数据未计）" if miss else ""))


def _pick_line(r: dict) -> list[str]:
    """单个名额三行：概要行 + 板链行 + 本轮换手行。"""
    head = (f"  #{r['rank']} {r['code']} {r['name']:<8} {r['label']}"
            f"(晋{r['B'] + 1})  封成比{_fmt_seal(r.get('seal_ratio'))}"
            f" · {_fbt_hhmm(r.get('fbt') or '')}封"
            f" · {_ltsz_yi(r.get('ltsz'))}"
            + (f" · {r['industry']}" if r.get("industry") else ""))
    # 席位主力分（hotseats.annotate 写入行内）：合力=买入榜 8 家以上；未打标则不显示
    if r.get("seat_tier") is not None:
        flags = (("合力" if (r.get("n_seats") or 0) >= 8 else "")
                 + ("·当红" if r.get("hot_n") else "") + ("·散户簇" if r.get("crowd") else ""))
        head += (f" ｜席位分{r['seat_tier']:+d}（买入榜 {r.get('n_seats', 0)} 家"
                 + (f"·{flags.strip('·')}" if flags else "") + "）")
    # ISO 日期取 [5:] → "MM-DD"；板链直观展示断板分布
    chain = "→".join(x[5:] for x in r["round_dates"])
    out = [head, f"     板链 {chain}",
           _turn_line(r) if r.get("turn_days") else ""]
    if r.get("hot_seats"):
        out.append(f"     当红席位：{'、'.join(r['hot_seats'])}")
    if r.get("turn_contrib") is not None:
        out.append(f"     换手项 {r['turn_contrib']:+.2f} → 融合分 {r['fuse_score']:+.2f}"
                   f"（影子#{r.get('fuse_rank', '—')}，不切生产）")
    return out


def _shadow_lines(tf: dict) -> list[str]:
    """换手融合影子区块：只读 daily_sync 挂进 result 的摘要。"""
    if (tf or {}).get("status") != "ok":
        return []
    top = tf.get("fuse_top") or []
    if not top:
        return []
    return (["", f"▎换手融合影子（不切生产）· 与生产重合 {tf.get('overlap')}/{C.TOP_N}",
             "  " + " ｜ ".join(f"#{i + 1} {c} {n}" for i, (c, n) in enumerate(top))
             + f"｜{tf.get('n')} 只候选已留痕（python -m vane.turnfuse report 看累计）"])


def render(result: dict) -> str:
    """渲染完整报告文本；成功结果落盘、error 结果只返回文本（保住上次好报告）。"""
    if result.get("error"):
        return f"━━━ 情绪风向标 ━━━\n{result['error']}\n"
    d = result["trade_date"]
    meta = result.get("model_meta")
    lines = [
        "━━━ 情绪风向标 · " + d + " ━━━",
        "─" * RULE_W,
        f"口径：明晋5(4板)与明晋6(5板)合并取前{C.TOP_N}｜板=收盘封板｜同轮断板间隔"
        f"≤{C.MAX_GAP}个交易日｜仅主板非ST",
        (f"换手门槛：本轮（涨停日+断板日）至少 {C.TURN_GATE_DAYS} 个交易日换手"
         f"≥{C.TURN_GATE_PCT:g}% 才占名额，不设上限"
         if C.TURN_GATE_MODE == "hard" else
         f"换手：本轮（涨停日+断板日）换手≥{C.TURN_GATE_PCT:g}% 的天数只作参考、"
         "不占名额（2026-12-02 起；回测见 research_log 五AF）"),
        ("排序：模型主排（三日模型）｜影子=板高 > 断板少 > 跨度紧凑 > 封成比"
         if meta else
         "排序：板高 > 断板少 > 跨度紧凑 > 封成比 > 封板时间（启发式）"),
        "",
        "▎名额（下一交易日 " + d + " 后首个交易日晋级观察）",
    ]
    # 三日模型状态行（模型不可用=启发式排序，如实呈现）
    if meta:
        lines.append(
            f"  模型 {meta.get('version')} · 三日门 · 样本 {meta.get('n_rows')} 行"
            f"（正例 {meta.get('n_pos')}·基率 {meta.get('base_rate')}%）"
            f" · cutoff {meta.get('cutoff')} · {meta.get('backend', meta.get('kind'))}"
            + (" · 已微调" if meta.get("finetuned") else ""))
    else:
        lines.append(f"  模型: 未启用（{result.get('model_note') or '样本门未过'}）"
                     "——启发式排序（shadow_rank 已登记供对照）")
    picks = result["picks"]
    gated_out = [r for r in result["bench"] if r.get("turn_ok") is False]
    bench = [r for r in result["bench"] if r.get("turn_ok") is not False]
    if not picks:
        lines.append(
            f"  （今日 {len(gated_out)} 只 4板/5板 候选全部在换手门槛外——"
            "如实空缺，不拿门槛外的票凑数）" if gated_out else
            "  （今日无 4板/5板 晋级候选——空间断层或情绪冰点，如实空缺）")
    for r in picks:
        lines += [ln for ln in _pick_line(r) if ln]
        if r.get("model_score") is not None:
            lines.append(f"     模型分 {r['model_score']:+.2f}"
                         + (f"（score100 {r.get('score100')}｜贡献 {r.get('contribs')}）"
                            if r.get("contribs") else "")
                         + f"  影子#{r.get('shadow_rank', '—')}")
    if gated_out:
        lines.append("")
        lines.append(f"▎换手门槛外（本轮换手≥{C.TURN_GATE_PCT:g}% 不足 "
                     f"{C.TURN_GATE_DAYS} 天 · 不占名额）"
                     if C.TURN_GATE_MODE == "hard" else
                     f"▎换手未达标（本轮换手≥{C.TURN_GATE_PCT:g}% 不足 "
                     f"{C.TURN_GATE_DAYS} 天 · 仅参考，不占名额）")
        for r in gated_out:
            lines.append(f"  · {r['code']} {r['name']:<8} {r['label']}"
                         f"(晋{r['B'] + 1})  高换手 {r.get('turn_hi')}/"
                         f"{r.get('turn_days')} 天"
                         + (f"（{r['turn_miss']} 天缺数据）" if r.get("turn_miss") else ""))
    if bench:
        lines.append("")
        lines.append("▎落选观察（已入围但名额已满）")
        for r in bench[:6]:
            lines.append(f"  · {r['code']} {r['name']:<8} {r['label']}"
                         f"(晋{r['B'] + 1})  封成比{_fmt_seal(r.get('seal_ratio'))}")
        if len(bench) > 6:
            lines.append(f"  …另有 {len(bench) - 6} 只")
    # premium11 影子对照（只读 result 内字段；无影子结果则整节省略）
    ps = result.get("premium_shadow")
    if ps:
        layer = "SCREENING(proxy open-open)" if ps.get("screening") else ps.get("layer")
        lines.append("")
        lines.append(f"▎溢价影子（premium11 · 不切生产）· 层 {layer} · 状态 {ps.get('status')}")
        a_s = ", ".join(ps.get("A_top3") or []) or "无可用模型分"
        b1_s = ", ".join(ps.get("B1_top3") or [])
        b0_s = ", ".join(ps.get("B0_top3") or [])
        lines.append(f"  A(新溢价) {a_s}｜B1(旧晋级) {b1_s}｜B0(启发式) {b0_s}"
                     f"｜重合 A·B1 {ps.get('overlap_A_B1', 0)}｜B2 等权 {ps.get('B2_n', 0)} 只")
    lines += _shadow_lines(result.get("turnfuse"))
    ladder = result.get("ladder") or {}
    if ladder:
        lad_s = "｜".join(f"{b}板×{n}" for b, n in ladder.items())
        lines.append("")
        lines.append("▎高标梯队（本轮板数≥2，主板）  " + lad_s)
    miss = result.get("miss_days") or []
    if miss:
        lines.append(f"⚠ 窗口内 {len(miss)} 天涨停池拉取失败"
                     f"（{','.join(m[5:] for m in miss[:4])}...），板数可能被低估")
    s = LG.summary()
    if s.get("n"):
        lines.append("")
        lines.append(f"台账累计：晋级 {s['promoted']}/{s['n']}"
                     f"（{s['promote_rate']:.0f}%，{s['n_days']} 个交易日）"
                     + (f" · 次日均幅 {s['next_pct_mean']:+.2f}%"
                        if s.get("next_pct_mean") is not None else ""))
    lines.append("")
    lines.append("提示：情绪风向标为观察口径（空间/分歧锚点），不构成买入指令。")
    txt = "\n".join(lines) + "\n"
    fstore.write_text(C.REPORT_TXT, txt)    # 原子写：报告可重生成，仍防半截文件
    return txt
