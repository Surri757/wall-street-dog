# -*- coding: utf-8 -*-
"""换手融合影子榜（2026-12-02，用户选 C：门槛不占名额进生产，换手融合只做影子）。

━━━ 是什么 ━━━
把「换手对晋级概率的贡献」作为 logit 调整加到模型分上，得到一个与生产并排的影子排序：
    融合分 = model_score（校准后的 logit）+ 换手贡献
换手贡献 = 统计模型路线（out/research/vane/turn_adapt/models/）里 M1 的线性预测中
只保留换手列与「换手 × 市值」交互列的部分；参数件 turnfuse_params.json 由全样本
（778 行）拟合导出，与回测系数逐项对账一致。

━━━ 为什么只做影子 ━━━
前向回测（research_log 五AF）：融合对纯第一层第 1 名晋级率 +2.6pp [−2.0, +7.9]、
闭环 +0.27pp [−0.35, +0.96]，都不显著；换手的信息与形态特征耦合，不是独立的第二层。
每天与生产名单并排留痕（turnfuse_shadow.csv），攒够样本再决定是否切生产。

━━━ 口径 ━━━
特征全部 T 收盘可知：当日换手率 hs、本轮相对自身常态 rel_hs_round（本轮日均换手 ÷
首板前 20 个交易日均换手）、当日成交额 amt_yi、量比 vr5（当日量 ÷ 前 5 日均量）、
hs_last_ratio（当日 ÷ 本轮上一涨停日）、death_turn（当日换手 >25% 且本轮有断板日）、
流通市值。取不到的特征按训练中位数填补（≈ 标准化空间 0，即不加分不扣分）。

━━━ 程序化接口 ━━━
    turnfuse.shadow(rows, prod_key, trade_date)   # daily_sync 调用：与生产并排留痕
    turnfuse.contrib(features)                    # 换手对晋级 logit 的贡献
    turnfuse.report(today)                        # 结算并汇总：python -m vane.turnfuse report
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import math
from pathlib import Path

import fstore

from . import config as C
from .engine import sort_key

RAW_FEATS = ("hs", "rel_hs_round", "amt_yi", "vr5", "hs_last_ratio")
RAW_LOG = (("hs", "l_hs"), ("rel_hs_round", "l_rel"), ("amt_yi", "l_amt"),
           ("vr5", "l_vr5"), ("hs_last_ratio", "l_hlr"))
INTER_BASE = ("l_hs", "l_rel", "l_amt", "l_vr5", "l_hlr")
SHADOW_COLS = ["date", "code", "name", "B", "seat_tier", "n_seats", "hot_n", "crowd",
               "model_score", "turn_contrib", "fuse_score", "prod_rank", "fuse_rank",
               "hs", "rel_hs_round", "amt_yi", "vr5", "hs_last_ratio", "death_turn",
               "float_cap_yi", "hs_base20", "ret1", "promoted", "impossible"]
BASE_TD = 20            # 首板前多少个交易日的均换手作「自身常态」
BASE_MIN_VALID = 10     # 其中有换手数据的天数不足此数就当取不到
DEATH_PCT = 25.0
SHADOW_MIN_DAYS = 30    # 已结算交易日达到这个数，影子和生产的差别才值得判读

_PARAMS: dict | None = None
_LOADED = False


def load_params() -> dict | None:
    """参数件（缺了就返回 None——影子榜整节省略，不影响生产）。"""
    global _PARAMS, _LOADED
    if not _LOADED:
        _PARAMS = fstore.read_json(C.TURNSHADOW_PARAMS, default=None)
        _LOADED = True
    return _PARAMS


# ---------------------------------------------------------------- 换手贡献
def contrib(feats: dict) -> float:
    """换手对晋级 logit 的贡献（纯函数）。缺失或非正的原始特征按训练中位数填补。"""
    p = load_params()
    if not p:
        return 0.0
    raw = {}
    for k in RAW_FEATS:
        v = feats.get(k)
        v = p["raw_median"][k] if v is None or not v > 0 else v
        raw[k] = min(max(v, p["q01"][k]), p["q99"][k])
    z = {dst: (math.log(raw[src]) - p["mu"][dst]) / p["sd"][dst] for src, dst in RAW_LOG}
    z["death_turn"] = ((feats.get("death_turn") or 0) - p["mu"]["death_turn"]) / p["sd"]["death_turn"]
    cap = feats.get("float_cap_yi")
    z_lcap = (math.log(cap) - p["lc_mean"]) / p["lc_sd"] if cap and cap > 0 else 0.0
    for b in INTER_BASE:
        k = b + "_x_zlcap"
        z[k] = (z[b] * z_lcap - p["mu"][k]) / p["sd"][k]
    return sum(p["coef"][k] * z[k] for k in z)


# ---------------------------------------------------------------- 特征
def _cal_iso(trade_date: dt.date) -> list[str]:
    from data_source import trade_calendar
    out = []
    for d in trade_calendar():
        iso = d.isoformat() if hasattr(d, "isoformat") else str(d)[:10]
        if iso <= trade_date.isoformat():
            out.append(iso)
    return out


def _base20(code: str, cal: list[str], i0: int) -> float | None:
    """首板前 BASE_TD 个交易日的日均换手（本地换手库优先，多源互备）。"""
    if i0 < BASE_TD:
        return None
    from . import turnover as VT
    got = VT.daily_turnover(code, dt.date.fromisoformat(cal[i0 - BASE_TD]),
                            dt.date.fromisoformat(cal[i0 - 1]))
    vals = [v for d, v in got.items() if cal[i0 - BASE_TD] <= d <= cal[i0 - 1] and v > 0]
    return sum(vals) / len(vals) if len(vals) >= BASE_MIN_VALID else None


def _vr5(code: str, trade_date: dt.date, today: str) -> float | None:
    """当日成交量 ÷ 之前 5 个交易日均量（日K：东财 → 腾讯 → 新浪）。"""
    from data_source import fetch_daily
    bars = fetch_daily(code, trade_date)
    if bars is None or len(bars) < 6 or "volume" not in bars.columns:
        return None
    dates = [str(x)[:10] for x in bars["date"]]
    vol = [float(x) for x in bars["volume"]]
    j = next((i for i in reversed(range(len(dates))) if dates[i] <= today), None)
    if j is None or j < 5 or not vol[j] > 0:
        return None
    base = sum(vol[j - 5:j]) / 5.0
    return vol[j] / base if base > 0 else None


def features(row: dict, cal: list[str], today: str, fetch: bool = True) -> dict:
    """一只 4板/5板候选行的换手特征（全 T 收盘可知）。取不到的留 None。"""
    rd = list(row.get("round_dates") or [])
    out = {k: None for k in ("hs", "rel_hs_round", "amt_yi", "vr5", "hs_last_ratio",
                             "death_turn", "float_cap_yi", "hs_base20")}
    out["death_turn"] = 0
    if not rd or rd[0] not in cal or today not in cal:
        return out
    days = cal[cal.index(rd[0]):cal.index(today) + 1]
    seq = str(row.get("turn_seq") or "").split("|")
    vals = [float(x) if x not in ("", "—") and x == x else None for x in seq[:len(days)]]
    known = [v for v in vals if v is not None and v > 0]
    hs = vals[-1] if vals and vals[-1] and vals[-1] > 0 else None
    turn_mean = sum(known) / len(known) if known else None
    if hs is not None and len(rd) >= 2 and rd[-2] in days:
        prev = vals[days.index(rd[-2])]
        if prev and prev > 0:
            out["hs_last_ratio"] = hs / prev
    amt = row.get("amount")
    if amt and amt > 0:
        out["amt_yi"] = float(amt) / 1e8
    ltsz = row.get("ltsz")
    if ltsz and ltsz > 0:
        out["float_cap_yi"] = float(ltsz) / 1e8
    out["hs"] = hs
    if hs is not None and hs > DEATH_PCT and int(row.get("span") or 0) - int(row["B"]) > 0:
        out["death_turn"] = 1
    if not fetch or turn_mean is None:
        return out
    code = str(row["code"])
    try:
        out["hs_base20"] = _base20(code, cal, cal.index(rd[0]))
    except Exception:                              # noqa: BLE001 影子榜取不到就留空
        out["hs_base20"] = None
    if out["hs_base20"]:
        out["rel_hs_round"] = turn_mean / out["hs_base20"]
    try:
        out["vr5"] = _vr5(code, dt.date.fromisoformat(today), today)
    except Exception:                              # noqa: BLE001
        out["vr5"] = None
    return out


def fuse_key(r: dict) -> tuple:
    """影子排序键：与生产同构（席位结构主力分优先），只把模型分换成融合分。"""
    return (-(r.get("seat_tier") or 0), -r["fuse_score"], sort_key(r))


# ---------------------------------------------------------------- 留痕
def _read() -> list[dict]:
    if not Path(C.TURNSHADOW_CSV).exists():
        return []
    return list(csv.DictReader(io.StringIO(Path(C.TURNSHADOW_CSV).read_text(encoding="utf-8-sig"))))


def shadow(rows: list[dict], prod_key, trade_date: dt.date) -> dict:
    """与生产并排：给每只 4板/5板候选算换手贡献与融合分，整日替换留痕，返回摘要。"""
    if not load_params():
        return {"status": "no_params"}
    today = trade_date.isoformat()
    in_range = [r for r in rows if int(r.get("B") or 0) in C.BOARD_RANGE]
    cand = [r for r in in_range if r.get("model_score") is not None]
    if not in_range:
        return {"status": "no_candidates"}
    if not cand:
        return {"status": "no_model"}
    cal = _cal_iso(trade_date)
    for r in cand:
        f = features(r, cal, today)
        r["turn_contrib"] = contrib(f)
        r["fuse_score"] = r["model_score"] + r["turn_contrib"]
        r["turnfuse_feats"] = f
    prod_order = sorted(cand, key=prod_key or sort_key)
    fuse_order = sorted(cand, key=fuse_key)
    for i, r in enumerate(prod_order, 1):
        r["prod_rank"] = i
    for i, r in enumerate(fuse_order, 1):
        r["fuse_rank"] = i
    prev_rows = {x["code"]: x for x in _read() if x["date"] == today}   # 同日重跑保留已结算结果
    old = [x for x in _read() if x["date"] != today]
    fstore.write_csv(
        C.TURNSHADOW_CSV, SHADOW_COLS,
        sorted(old + [_row_of(today, r, prev_rows.get(r["code"])) for r in cand],
               key=lambda x: (x["date"], x["code"])),
        quoting=csv.QUOTE_NONNUMERIC)
    top = C.TOP_N
    p3 = {r["code"] for r in prod_order[:top]}
    f3 = {r["code"] for r in fuse_order[:top]}
    return {"status": "ok", "n": len(cand),
            "fuse_top": [[r["code"], r["name"]] for r in fuse_order[:top]],
            "overlap": len(p3 & f3),
            "contrib": {r["code"]: round(r["turn_contrib"], 3) for r in cand}}


def _num(v):
    return "" if v is None else v


def _row_of(day: str, r: dict, prev: dict | None = None) -> dict:
    f = r.get("turnfuse_feats") or {}
    prev = prev or {}
    return {"date": day, "code": r["code"], "name": r.get("name", ""), "B": r["B"],
            "seat_tier": _num(r.get("seat_tier")), "n_seats": _num(r.get("n_seats")),
            "hot_n": _num(r.get("hot_n")), "crowd": _num(int(bool(r.get("crowd")))),
            "model_score": round(r["model_score"], 4),
            "turn_contrib": round(r["turn_contrib"], 4),
            "fuse_score": round(r["fuse_score"], 4),
            "prod_rank": r["prod_rank"], "fuse_rank": r["fuse_rank"],
            **{k: _num(None if f.get(k) is None else round(f[k], 4))
               for k in ("hs", "rel_hs_round", "amt_yi", "vr5", "hs_last_ratio",
                         "death_turn", "float_cap_yi", "hs_base20")},
            "ret1": prev.get("ret1", ""), "promoted": prev.get("promoted", ""),
            "impossible": prev.get("impossible", r.get("loop_open_impossible", ""))}


def mark_lines(tf: dict | None) -> list[str]:
    """主报告区块用的一行（零网络；只读 daily_sync 留在 last_scan 里的摘要）。"""
    import termstyle as T

    if not tf or tf.get("status") != "ok":
        return []
    top = " ｜ ".join(f"#{i + 1} {c} {n}" for i, (c, n) in enumerate(tf.get("fuse_top") or []))
    return [T.dim(f"  换手融合影子（不切生产）：{top or '无'}"
                  f"｜与生产重合 {tf.get('overlap')}/{C.TOP_N}")]


# ---------------------------------------------------------------- 结算与汇总
def settle(today: dt.date | None = None) -> int:
    """给还没结果的影子行补「次日晋级」与「T+1 是否一字」。返回补了几行。

    一字判定：T+1 开盘 ≥ T 收盘 × (1 + 晋级阈值) 且 T+1 最高≈最低（全天一字）。
    该字段只作强度记录，**不参与候选过滤或排序**——用户明确要求一字板也要看强度、看合力。
    """
    from data_source import fetch_daily
    today = today or dt.date.today()
    rows = _read()
    changed = 0
    bars_cache: dict = {}
    for r in rows:
        if r["date"] >= today.isoformat():
            continue
        need_p = r.get("promoted") in ("", None)
        need_i = r.get("impossible") in ("", None)
        if not need_p and not need_i:
            continue
        if r["code"] not in bars_cache:
            bars_cache[r["code"]] = fetch_daily(r["code"], today)
        bars = bars_cache[r["code"]]
        if bars is None or len(bars) < 2:
            continue
        dates = [str(x)[:10] for x in bars["date"]]
        j = next((i for i, d in enumerate(dates) if d > r["date"]), None)
        if j is None or j < 1:
            continue                              # T+1 日K未就绪，下次再结算
        c0, c1 = float(bars["close"].iloc[j - 1]), float(bars["close"].iloc[j])
        if not c0:
            continue
        touched = False
        if need_p:
            ret = c1 / c0 - 1.0
            r["ret1"], r["promoted"] = round(ret, 4), int(ret >= C.PROMOTE_APPROX)
            touched = True
        if need_i and {"open", "high", "low"}.issubset(bars.columns):
            o1 = float(bars["open"].iloc[j])
            h1, l1 = float(bars["high"].iloc[j]), float(bars["low"].iloc[j])
            r["impossible"] = int(o1 >= c0 * (1.0 + C.PROMOTE_APPROX)
                                  and l1 > 0 and h1 <= l1 * 1.0005)
            touched = True
        changed += int(touched)
    if changed:
        fstore.write_csv(C.TURNSHADOW_CSV, SHADOW_COLS, rows, quoting=csv.QUOTE_NONNUMERIC)
    return changed


def report(today: dt.date | None = None) -> str:
    """结算并汇总：生产第 1 名 vs 融合第 1 名的次日晋级率，以及强度/合力分组。

    一字板不剔除、不顺延——用户明确要求看强度、看合力。`impossible` 只记录，不参与过滤。
    """
    today = today or dt.date.today()
    n_set = settle(today)
    rows = _read()
    by_day: dict = {}
    settled = []
    for r in rows:
        if r.get("promoted") in ("", None):
            continue
        settled.append(r)
        by_day.setdefault(r["date"], []).append(r)
    both = []
    for day, xs in sorted(by_day.items()):
        p1 = next((x for x in xs if x["prod_rank"] == "1"), None)
        f1 = next((x for x in xs if x["fuse_rank"] == "1"), None)
        if p1 and f1:
            both.append((day, int(p1["promoted"]), int(f1["promoted"]), p1["code"] == f1["code"]))
    if not both:
        return f"换手融合影子：已结算 {n_set} 行，暂无可对比的交易日（攒够样本再看）"

    n = len(both)
    pr = sum(b[1] for b in both) / n
    fr = sum(b[2] for b in both) / n
    same = sum(1 for b in both if b[3])
    out = [f"换手融合影子（不切生产）：{n} 个已结算交易日（{both[0][0]} ~ {both[-1][0]}）",
           f"  第 1 名晋级率  生产 {pr:.1%} ｜ 融合 {fr:.1%}（差 {100 * (fr - pr):+.1f}pp）",
           f"  两边第 1 名相同 {same}/{n} 天｜一字板不剔除、不顺延，只看强度与合力"]

    def _num(r, key, default=0):
        try:
            return int(r.get(key, default))
        except (TypeError, ValueError):
            return default

    # 强度/合力：全部已结算候选按席位主力分、合力档分组（不是只看第 1 名）
    tier_of = lambda r: _num(r, "seat_tier", 0)          # noqa: E731
    join_of = lambda r: _num(r, "n_seats", 0) >= 8       # noqa: E731
    for title, fn in (("席位主力分", tier_of), ("合力档（买入榜≥8家）", join_of)):
        groups: dict = {}
        for r in settled:
            groups.setdefault(fn(r), []).append(int(r["promoted"]))
        if not groups:
            continue
        out.append(f"  {title}（全部已结算候选）：")
        for k in sorted(groups, key=lambda x: str(x)):
            xs = groups[k]
            label = ("合力" if k else "非合力") if isinstance(k, bool) else f"{k:+d}"
            out.append(f"    {label:<6} n={len(xs):>4}  晋级率 {sum(xs) / len(xs):.1%}")
    out.append(f"  样本门 ≥{SHADOW_MIN_DAYS} 个交易日才值得判读；一字flag只记录、不过滤")
    return "\n".join(out)


if __name__ == "__main__":
    print(report())
