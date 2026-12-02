# -*- coding: utf-8 -*-
"""带节奏席位榜（hotseats）——给情绪风向标 vane 的 4板/5板晋级候选做「主力」筛选。

━━━ 用户定向（2026-12-01）━━━
- 市场不一定跟着紫阳转：这是全市场的席位榜，不锚定任何席位。
- 要的是「谁出手后票的溢价率最高、谁最会引导市场带节奏」，超短口径。
- 在 vane 里**席位结构做主力、原来的模型排序降为辅助**（不是抛弃）：同分之内仍按原键。
- 买卖闭环：T 日盘后出候选池 → T+1 盘中任意时点必买一只 → T+2 开盘后 20~30 分钟内
  必卖 → 循环。所以候选池**永远不能空**：席位结构是排序主力，不是准入门槛。

━━━ 按闭环口径的前向检验（out/research/fusion/leader_proto*.py，2026-08-31~11-26）━━━
- 席位战绩必须在**涨停票**上算：按全部买入算溢价选出的席位，48 个评审日买的 52 只票
  没有一只当日涨停；拿去筛 4板/5板 永远为空（真实候选池 29 只、命中 0 只）。
- 连板且上龙虎榜的票，买在 T+1 均价、卖在 T+2 开盘（n=113）：基准 −0.43%、红盘 46%
  ——这个闭环本身是负期望，筛选必须明显跑赢它。
  买入榜 8 家以上（n=65）：+0.16%、红盘 51%、盘中高于买价 83%；4~7 家（n=44）：
  −1.31%、39%。→「合力」是主力信号。
  涨停口径当红席位在场（n=10）：+1.50%、50%。→ 加分项（样本小）。
  散户簇在场（n=16）：−1.22%、38%。→ 减分项（样本小）。
  核心席位在不在场：无差别。
- ⚠ 以上样本都小（58 个交易日），阈值是初版，靠 tags.csv 的留痕随样本重校。

━━━ 主力分（seat_tier）━━━
    tier = (2 if 买入榜席位 ≥ TIER_JOIN_N else 0) + (1 if 当红席位在场 else 0)
           − (1 if 散户簇在场 else 0)
  当日龙虎榜未发布 → 候选行的席位字段全部未知（None），排序整体退回原键。
  vane 的排序键 = (−tier, 原键)：tier 高者先，同 tier 内按原模型/启发式。

━━━ 口径 ━━━
当红席位 = 观察窗（10 个交易日）内买入**当日涨停股**后隔日溢价最高的 5 席（≥ MIN_BUYS 次
才参评，按向基准收缩后的均值排序——首版实测 2 次全中的席位刷屏，多为运气）。
隔日溢价 = 上榜后 1 日涨跌幅。聚合通道账户（深股通/沪股通/机构专用）不计；仅主板。
数据：东财「每日营业部上榜」(ak.stock_lhb_hyyyb_em，每交易日一次调用) +
「龙虎榜每日明细」(ak.stock_lhb_detail_em，取代码/涨跌幅/上榜后1日)。按日落缓存，只补缺失日。

━━━ 程序化接口 ━━━
    hotseats.daily_sync(trade_date, calendar)   # -> str  重算榜单（主链旁路同步，先于 vane）
    hotseats.annotate(rows, iso)                 # 给 vane 候选行算席位结构并留痕 tags.csv
    hotseats.main_key(old_key)                   # vane select 的排序键：席位结构主力 + 原键辅助
    hotseats.section_lines(trade_date)           # -> list[str] 主报告独立区块（零网络）
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import os
import re
import time
from pathlib import Path

import fstore
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
HOT_DIR = os.path.join(ROOT, "out", "research", "hotseats")
DAY_CACHE = os.path.join(HOT_DIR, "seat_days.json")        # {days: {iso: [[席位, 代码, [股名]]]}, name_code}
STATE_JSON = os.path.join(HOT_DIR, "hotseats.json")        # 最近一次榜单
HISTORY_JSON = os.path.join(HOT_DIR, "members_history.json")   # {iso: [成员]}，回填留痕用
TAGS_CSV = os.path.join(HOT_DIR, "tags.csv")               # 候选池席位结构留痕（先标签后计分）
TAG_COLS = ["date", "code", "name", "B", "n_seats", "hot_n", "hot_seats", "crowd", "seat_tier"]

WINDOW_TD = 10          # 观察窗（交易日）
MIN_BUYS = 3            # 窗内至少买过几次涨停票才参评（2 次全中多半是运气：首版实测前五全是 n=2）
SHRINK = 3              # 向涨停票基准收缩的强度（相当于 3 个基准样本），防小样本状元
TOP_N = 5               # 当红席位数
LIMIT_PCT = 9.5         # 「当日涨停」阈值（%）
TIER_JOIN_N = 8         # 合力：买入榜席位达到这么多家 → 主力分 +2
TIER_JOIN = 2
TIER_HOT = 1            # 当红席位在场 → +1
TIER_CROWD = 1          # 散户簇在场 → −1
KEEP_TD = 30            # 日缓存保留的交易日数
MB = ("600", "601", "603", "605", "000", "001", "002", "003")
CHANNELS = ("深股通", "沪股通", "机构专用")
CROWD = ("东方财富拉萨", "东方财富山南", "东方财富昌都",
         "国信证券股份有限公司浙江互联网分公司")          # 量化散户跟随簇（名称前缀）
_SPLIT = re.compile(r"证券(?:股份)?(?:有限责任|有限)?公司")   # 股份有限公司/有限责任公司/有限公司/公司


# ---------------------------------------------------------------- 可替换触点
def _fetch_day(iso: str) -> list:
    """某交易日的营业部上榜：[[席位, 代码, [当日买入的股票名]]]；未发布/失败返回 []。"""
    import akshare as ak
    import io as _io
    from contextlib import redirect_stderr
    try:
        with redirect_stderr(_io.StringIO()):
            df = ak.stock_lhb_hyyyb_em(start_date=iso.replace("-", ""),
                                       end_date=iso.replace("-", ""))
    except Exception:                          # noqa: BLE001 取数失败按未发布处理
        return []
    if df is None or not len(df):
        return []
    return [[str(r.营业部名称).strip(), str(r.营业部代码), str(r.买入股票).split()]
            for r in df.itertuples(index=False)]


def _fetch_detail(start_iso: str, end_iso: str) -> tuple[dict, dict, dict]:
    """(股名→代码, {(iso, 股名): 上榜后1日或None}, {(iso, 股名): 当日涨跌幅或None})。"""
    import akshare as ak
    import io as _io
    from contextlib import redirect_stderr
    with redirect_stderr(_io.StringIO()):
        det = ak.stock_lhb_detail_em(start_date=start_iso.replace("-", ""),
                                     end_date=end_iso.replace("-", ""))

    def col(name):
        return [None if v != v else float(v)
                for v in pd.to_numeric(det[name], errors="coerce")]
    name_code = dict(zip(det["名称"].astype(str), det["代码"].astype(str).str.zfill(6)))
    days = [str(d)[:10] for d in det["上榜日"]]
    names = list(det["名称"].astype(str))
    return name_code, dict(zip(zip(days, names), col("上榜后1日"))), dict(zip(zip(days, names), col("涨跌幅")))


def _sleep() -> None:
    time.sleep(0.5)


# ---------------------------------------------------------------- 小工具
def _short(full: str) -> str:
    parts = _SPLIT.split(full, maxsplit=1)
    if len(parts) == 2:
        return (parts[0] + parts[1].replace("证券营业部", ""))[:18]
    return full.replace("证券营业部", "")[:18]


def _ymd(d) -> str:
    """交易日历元素（date 或 YYYYMMDD 字符串）→ YYYY-MM-DD；模块内部统一用 ISO 日。"""
    if hasattr(d, "isoformat"):
        return d.isoformat()
    s = str(d).replace("-", "")
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}" if len(s) == 8 and s.isdigit() else str(d)


def _known_days(calendar, asof_iso: str) -> list[str]:
    """观察窗交易日（旧→新，含 asof）：≤ asof 的最近 WINDOW_TD 个。"""
    days = sorted(_ymd(d) for d in (calendar or []) if _ymd(d) <= asof_iso)
    return days[-WINDOW_TD:]


def _load(path: str, default):
    return fstore.read_json(path, default=default)


def _tag_rows() -> list[dict]:
    if not os.path.exists(TAGS_CSV):
        return []
    return list(csv.DictReader(io.StringIO(Path(TAGS_CSV).read_text(encoding="utf-8-sig"))))


def _write_tags(rows: list[dict]) -> None:
    fstore.write_csv(TAGS_CSV, TAG_COLS, sorted(rows, key=lambda r: (r["date"], r["code"])),
                     quoting=csv.QUOTE_NONNUMERIC)


def _cal(calendar) -> list:
    """交易日历：入口层给了就用（免重复下载），否则走 data_source 门面自取。"""
    if calendar:
        return list(calendar)
    from data_source import trade_calendar
    return list(trade_calendar())


# ---------------------------------------------------------------- 数据
def ensure_days(calendar, asof_iso: str) -> dict:
    """补齐观察窗各交易日的营业部上榜缓存，返回 days 字典。只请求缺失日。"""
    os.makedirs(HOT_DIR, exist_ok=True)
    cache = _load(DAY_CACHE, {}) or {}
    days = dict(cache.get("days") or {})
    dirty = False
    for iso in _known_days(calendar, asof_iso):
        if iso in days:
            continue
        rows = _fetch_day(iso)
        if rows:
            days[iso] = rows
            dirty = True
        elif iso != asof_iso:
            days[iso] = []                  # 历史日为空：记空，不再反复请求
            dirty = True
        _sleep()
    keep = set(sorted(days)[-KEEP_TD:])
    if set(days) - keep:
        days = {k: v for k, v in days.items() if k in keep}
        dirty = True
    if dirty:
        fstore.write_json(DAY_CACHE, {"days": days, "name_code": cache.get("name_code") or {}})
    return days


def _events(day_rows: dict, days: list[str], name_code: dict) -> tuple[dict, dict]:
    """({(iso, 股名): set(席位)}, {席位: 代码})——仅主板、不含聚合通道账户。"""
    ev, code_of = {}, {}
    for iso in days:
        for seat, code, names in day_rows.get(iso) or []:
            if any(c in seat for c in CHANNELS):
                continue
            code_of[seat] = code
            for n in names:
                c = name_code.get(n)
                if c and c[:3] in MB:
                    ev.setdefault((iso, n), set()).add(seat)
    return ev, code_of


def rank(events: dict, r1: dict, pct: dict, known_days: list[str]) -> dict:
    """纯函数：已完成（隔日已走完）的**涨停票**事件上，各席位的隔日溢价战绩。

    排序用收缩均值 shrunk = (Σ溢价 + SHRINK×基准) ÷ (n + SHRINK)：n=3 全中 +10% 的席位
    不至于压过出手更多、战绩扎实的席位；mean 保留原始均值供展示。"""
    acc: dict[str, list] = {}
    base = []
    for (iso, name), seats in events.items():
        if iso not in known_days:
            continue
        p, v = pct.get((iso, name)), r1.get((iso, name))
        if v is None or p is None or p < LIMIT_PCT:
            continue
        base.append(v)
        for s in seats:
            acc.setdefault(s, []).append(v)
    mu0 = (sum(base) / len(base)) if base else 0.0
    rows = [{"seat": s, "short": _short(s), "n": len(v), "mean": sum(v) / len(v),
             "shrunk": (sum(v) + SHRINK * mu0) / (len(v) + SHRINK),
             "win": sum(1 for x in v if x > 0) / len(v)}
            for s, v in acc.items() if len(v) >= MIN_BUYS]
    rows.sort(key=lambda r: (-r["shrunk"], -r["n"], r["seat"]))
    return {"baseline": (sum(base) / len(base)) if base else None, "baseline_n": len(base),
            "seats": rows}


def compute(calendar, asof_iso: str) -> dict:
    """重算榜单：补缓存 → 取隔日溢价 → 排名 → 落 state 与 history。"""
    day_rows = ensure_days(calendar, asof_iso)
    need = _known_days(calendar, asof_iso)
    name_code, r1, pct = _fetch_detail(need[0], asof_iso)
    fstore.write_json(DAY_CACHE, {"days": day_rows, "name_code": name_code})
    ev, code_of = _events(day_rows, need, name_code)
    res = rank(ev, r1, pct, need[:-1])            # 当日事件的隔日还没走完，不进战绩
    members = res["seats"][:TOP_N]
    for m in members:
        m["code"] = code_of.get(m["seat"], "")
        m["today"] = sorted({name for (iso, name), seats in ev.items()
                             if iso == asof_iso and m["seat"] in seats})
    state = {"date": asof_iso, "window": [need[0], asof_iso], "top_n": TOP_N,
             "min_buys": MIN_BUYS, "baseline": res["baseline"],
             "baseline_n": res["baseline_n"], "n_cand": len(res["seats"]),
             "lhb_published": asof_iso in day_rows, "members": members,
             "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    fstore.write_json(STATE_JSON, state)
    hist = _load(HISTORY_JSON, {}) or {}
    hist[asof_iso] = [{k: m[k] for k in ("seat", "short", "n", "mean", "shrunk")} for m in members]
    fstore.write_json(HISTORY_JSON, dict(sorted(hist.items())[-KEEP_TD:]))
    return state


def members_asof(iso: str) -> list | None:
    """某日的当红席位（history 里有就用；没有且不是当日则无法重算，返回 None）。"""
    hist = _load(HISTORY_JSON, {}) or {}
    if iso in hist:
        return hist[iso]
    st = _load(STATE_JSON, {}) or {}
    if st.get("date") == iso:
        return [{k: m[k] for k in ("seat", "short", "n", "mean", "shrunk")} for m in st.get("members") or []]
    return None


def seats_of(code: str, iso: str) -> list | None:
    """某日龙虎榜买入榜上买了 code 的席位（短名）；当日榜单未发布返回 None。"""
    cache = _load(DAY_CACHE, {}) or {}
    days = cache.get("days") or {}
    if iso not in days:
        return None
    names = {n for n, c in (cache.get("name_code") or {}).items() if c == code}
    return sorted({_short(seat) for seat, _code, ns in days.get(iso) or []
                   if names & set(ns)})


def hits(code: str, iso: str) -> tuple[int, list] | None:
    """某日哪些当红席位买入了 code → (人数, [短名])；当日榜单未发布或当日没有榜单记录返回 None。"""
    members = members_asof(iso)
    if not members or iso not in ((_load(DAY_CACHE, {}) or {}).get("days") or {}):
        return None
    seats = seats_of(code, iso)
    if seats is None:
        return None
    got = sorted(set(seats) & {m["short"] for m in members})
    return len(got), got


def tier_of(n_seats, hot_n, crowd) -> int | None:
    """主力分（纯函数）。任一输入未知 → None（排序退回原键）。"""
    if n_seats is None or hot_n is None or crowd is None:
        return None
    return ((TIER_JOIN if n_seats >= TIER_JOIN_N else 0)
            + (TIER_HOT if hot_n > 0 else 0) - (TIER_CROWD if crowd else 0))


def annotate(rows: list[dict], iso: str) -> int:
    """给候选行算席位结构（n_seats / hot_n / hot_seats / crowd / seat_tier）并留痕。

    当日龙虎榜未发布 → 全部未知（None ≠ 0），不留痕；同日重跑整日替换。返回有当红命中的行数。"""
    by_code = {str(r.get("code")): r for r in rows}
    members = members_asof(iso)
    seats = {c: seats_of(c, iso) for c in by_code}
    if members is None or all(v is None for v in seats.values()):   # 没榜单或没当日榜单记录
        for r in rows:
            r.update(n_seats=None, hot_n=None, hot_seats=[], crowd=None, seat_tier=None)
        return 0
    mset = {m["short"] for m in members}
    for c, r in by_code.items():
        ss = seats[c] or []                       # 已发布但不在买入榜 = 0 家
        hot = sorted(set(ss) & mset)
        r.update(n_seats=len(ss), hot_n=len(hot), hot_seats=hot,
                 crowd=any(any(x.startswith(p) for p in CROWD) for x in ss))
        r["seat_tier"] = tier_of(r["n_seats"], r["hot_n"], r["crowd"])
    _write_tags([t for t in _tag_rows() if t["date"] != iso] + [
        {"date": iso, "code": c, "name": r.get("name", ""), "B": r.get("B", ""),
         "n_seats": "" if r["n_seats"] is None else r["n_seats"],
         "hot_n": "" if r["hot_n"] is None else r["hot_n"],
         "hot_seats": "|".join(r["hot_seats"]),
         "crowd": "" if r["crowd"] is None else int(bool(r["crowd"])),
         "seat_tier": "" if r["seat_tier"] is None else r["seat_tier"]}
        for c, r in by_code.items()])
    return sum(1 for r in by_code.values() if r["hot_n"])


def main_key(old_key=None):
    """vane select 的排序键：席位结构做主力（tier 高者先），原键做辅助（同 tier 内）。

    old_key=None 表示 vane 没有模型分（启发式排序），这里取 vane.engine.sort_key。
    行上没有席位信息（未发布/未打标）→ tier 记 0，排序自然退回原键。"""
    if old_key is None:
        from vane.engine import sort_key as old_key  # noqa: N813  延迟导入防循环

    def key(r):
        return (-(r.get("seat_tier") or 0), old_key(r))
    return key


def backfill_prev(calendar, asof_iso: str) -> str:
    """前一交易日的候选池留痕若因龙虎榜未发布而缺失，用 vane 台账里的当日名额补上。"""
    prev = [d for d in sorted(_ymd(x) for x in (calendar or [])) if d < asof_iso]
    if not prev:
        return ""
    iso = prev[-1]
    if members_asof(iso) is None or any(t["date"] == iso for t in _tag_rows()):
        return ""
    try:
        from vane import ledger as VL
        rows = VL.rows_for(dt.date.fromisoformat(iso))
    except Exception:                          # noqa: BLE001 vane 台账不可用不阻断
        return ""
    if not rows:
        return ""
    before = sum(1 for t in _tag_rows() if t["date"] == iso)
    annotate(rows, iso)
    n_tag = sum(1 for t in _tag_rows() if t["date"] == iso) - before
    return f"｜回填 {iso[5:]} 留痕 {n_tag} 条" if n_tag else ""


# ---------------------------------------------------------------- 入口
def daily_sync(trade_date: dt.date, calendar: list | None = None) -> str:
    """主链旁路同步挂点：重算榜单（幂等）+ 回填前一日留痕。"""
    iso = _ymd(trade_date)
    if trade_date == dt.date.today() and dt.datetime.now().time() < dt.time(15, 5):
        return "带节奏席位跳过（盘中，收盘后运行）"
    cal = _cal(calendar)
    try:
        st = compute(cal, iso)
    except Exception as e:                     # noqa: BLE001 榜单失败不阻断主链
        return f"带节奏席位：重算失败（{type(e).__name__}: {e}），沿用上次榜单"
    top = "、".join(m["short"] for m in st["members"]) or "无"
    base = (f"{st['baseline']:+.2f}%" if st["baseline"] is not None else "—")
    pub = "" if st["lhb_published"] else "｜⚠当日龙虎榜未发布（候选席位结构待晚间重跑回填）"
    return (f"带节奏席位：当红前{TOP_N} {top}｜涨停票基准隔日溢价 {base}"
            f"（n={st['baseline_n']}）{pub}{backfill_prev(cal, iso)}")


def section_lines(trade_date: dt.date) -> list[str]:
    """主报告独立区块（零网络只读 state）：当日没算过 → []，整节省略。"""
    import termstyle as T

    iso = _ymd(trade_date)
    st = _load(STATE_JSON, {}) or {}
    if not st or st.get("date") != iso or not st.get("members"):
        return []
    lines = [T.bold(f"▎带节奏席位（近 {WINDOW_TD} 日买涨停票后隔日溢价前 {TOP_N} · 风向标主力）"),
             "─" * 78]
    lines.append(f"  {'席位':<18}{'买涨停':>6}{'隔日溢价':>9}{'红盘':>6}   今日出手")
    for m in st["members"]:
        today = "、".join(m["today"][:6]) + ("…" if len(m["today"]) > 6 else "")
        lines.append(f"  {T.cyan(m['short']):<18}{m['n']:>6}{m['mean']:>+9.2f}%"
                     f"{m['win']:>6.0%}   {today or '—'}")
    base = st.get("baseline")
    lines.append(T.dim(f"  基准：同期全部涨停龙虎榜事件隔日溢价 {base:+.2f}%（n={st.get('baseline_n')}）"
                       f"；参评须买涨停票 ≥{MIN_BUYS} 次，排序用向基准收缩后的均值"
                       if base is not None else "  基准：—"))
    if not st.get("lhb_published"):
        lines.append(T.dim("  ⚠ 当日龙虎榜未发布：今日出手为空，风向标候选的席位结构待晚间重跑回填"))
    lines.append(T.dim(f"  风向标主力分 = 买入榜席位≥{TIER_JOIN_N}家 +{TIER_JOIN} ｜ 当红在场 +{TIER_HOT}"
                       f" ｜ 散户簇在场 −{TIER_CROWD}；同分内按原模型排序"))
    lines.append("")
    return lines


def tag_summary(iso: str) -> dict:
    """某日候选池的席位结构留痕（vane 区块用）：{code: {n_seats, hot_n, hot_seats, tier}}。"""
    out = {}
    for t in _tag_rows():
        if t["date"] == iso and str(t.get("seat_tier", "")).strip() not in ("", "None"):
            out[t["code"]] = {"n_seats": int(t["n_seats"]), "hot_n": int(t["hot_n"] or 0),
                              "hot_seats": [x for x in (t.get("hot_seats") or "").split("|") if x],
                              "crowd": t.get("crowd") == "1", "tier": int(t["seat_tier"])}
    return out
