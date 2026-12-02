# -*- coding: utf-8 -*-
"""军团自动进化引擎（2026-11-22 用户定向：内置自动化学习更新迭代优化；
2026-12-01 用户定向：每 3 个交易日洗牌重选 + 三处失真一并修正）。

━━━ 现行规则（2026-12-01）━━━
- **节奏**：距上次评审满 3 个交易日，在 daily_sync（work 拉数）里自动重选一次。
  旧版按月——用户认为不确定性太大（一个月内名单可能早已过期）。
- **重选**：在任与挑战者同台，每届从头选，没有在任稳定条款、置换上限、在任加成。
  尺子由前向回测定（out/research/fusion/legion_calib.py，2026-12-01）：按近因加权
  共击次数排序，并要求近因加权共击率 ≥ MIN_SHARE——纯次数让「无处不在」的席位稀释
  先验（锐度 13.6→7.9），纯共击率会把出手多但共击最多的席位挤掉；两者合用是拐点
  （召回 65.6%、锐度 10.9）。半衰期保持 45 天：回测里加快遗忘只增加换血、不增加
  命中——「动态」来自每 3 天重选，不来自快速遗忘。
- **每日**：证据分与 per-seat 质量权重每天重算落盘。旧版只在评审时算，评审之间
  冻结（说明文字却写「日」），两次评审之间共振建议层用的是过期权重。

━━━ 候选池纪律 ━━━
- **不按身份剔除任何具名席位**（2026-12-01 用户定向）：游资、量化、外资一视同仁，
  谁进军团只看共击战绩。旧版把「总部/高盛/自贸区/拉萨/互联网分公司」整类挡在门外，
  而当时国泰海通总部 90 日共击 10 次、证据分 5.998 高过半数在任——纯属身份偏见。
  仍挡在外面的只有聚合通道账户（深股通/沪股通/机构专用），理由见 POLICY_EXCLUDE。
- **战绩门槛对所有人一样**：90 日内至少 MIN_CO_N90 次共击、且共击率 ≥ MIN_SHARE。
- 席位身份 = yyb 代码，同码即同席。relay 原始数据用全名、成员册用短名，旧版建池只按
  短名排除在任 → 现任以全名混进挑战者池，排在前面的「挑战者」其实是现任自己。
- 探码有预算、失败有记忆：每届最多 PROBE_BUDGET 次，失败 PROBE_RETRY_DAYS 内不重试
  （旧版每届重复探同一批，而多数真正的外部候选永远没有码、分数恒为 0）。
- 池子自动补充：每届把紫阳新近净买事件当日同榜席位增量并入（_relay_pool_raw.json，
  只增），不再依赖手动的季度重发现——那个自 11-22 起没再跑过。

━━━ 评分消费约定 ━━━
- squad20 已拟合系数（+1.10）语义不动：仍为二值特征，成员清单由
  fusion.squad_csv_paths() 从 legion.json 动态读取；
- per-seat 质量权重只进 fusion 共振**建议层**（不动主甄选冻结口径）；
  样本 <MIN_QUAL_N 时不计质量（先标签后计分纪律），权重回 1.0。
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import time
from pathlib import Path

import fstore
import pandas as pd

from . import config as C
from .seatdata import probe_yyb_code
from syncmsg import SyncMsg


def legion_json() -> str:
    """军团状态档路径（运行时取 config，--out 变更即时生效）。"""
    return os.path.join(C.FUSION_DIR, "legion.json")


def relay_raw() -> str:
    return os.path.join(C.FUSION_DIR, "_relay_fresh_raw.json")


def relay_pool_raw() -> str:
    return os.path.join(C.FUSION_DIR, "_relay_pool_raw.json")

MEMBER_N = 5              # 军团定额
EVIDENCE_WINDOW = 90      # 证据回看（自然日）
HALF_LIFE = 45.0          # 近因半衰期（天）
MIN_QUAL_N = 10           # 质量权重起计的最小共击样本（先标签后计分）
REVIEW_EVERY_TD = 3       # 每 3 个交易日从头重选一次
PROBE_BUDGET = 20         # 每届探码上限（次）
CSV_BUDGET = 3            # 每届新席位明细拉取上限（个）
RELAY_BUDGET = 24         # 每届增量重发现请求上限（次）
PROBE_RETRY_DAYS = 30     # 探码失败后隔多少天再试
REVIEW_TIME_CAP = 150     # 每届网络段墙钟上限（秒）——work 是交互式入口，不能久等
MIN_CO_N90 = 3            # 入团战绩门槛①：90 日内至少 3 次共击（对所有席位一视同仁）
MIN_SHARE = 0.03          # 入团战绩门槛②：共击率（共击÷自己的出手）不低于 3%
RANK_BY = "count"         # 排序尺子：count=近因加权共击次数；share=近因加权共击率
# 聚合通道账户不是单一席位的资金，且几乎出现在每张机构榜上——共击次数反映的是
# 「无处不在」而非「选择性点火」，当盟友测不准，所以不入团。这是测量口径，不是
# 对资金的偏见：具名席位（游资/量化/外资，含总部/分公司）一律凭战绩参选。
CHANNELS = ("深股通", "沪股通", "机构专用")
POLICY_EXCLUDE: tuple[str, ...] = ()     # 2026-12-01 起不再按身份剔除任何具名席位

# 已知盟友全名↔短名对照（relay raw 用全名、成员册用短名；防名异码同）
KNOWN_FULL = {
    "开源证券股份有限公司西安西大街证券营业部": "开源西大街",
    "国新证券股份有限公司北京分公司": "国新北京",
    "国泰海通证券股份有限公司北京知春路证券营业部": "知春路",
    "国泰海通证券股份有限公司上海长宁区江苏路证券营业部": "江苏路",
    "开源证券股份有限公司西安太华路证券营业部": "开源太华路",
    "国泰海通证券股份有限公司湛江万豪世家证券营业部": "万豪世家",
    "国信证券股份有限公司浙江互联网分公司": "国信浙江互联网",
}

_SPLIT = re.compile(r"证券(?:股份)?(?:有限责任|有限)?公司")   # 股份有限公司/有限责任公司/有限公司/公司
_EMPTY_EV = {"co_n90": 0, "co_n_total": 0, "score": 0.0, "share": 0.0, "own_n90": 0,
             "d1_med": None, "last_co": None}


# ---------------------------------------------------------------- 可替换触点
# 文件/网络/日历只经这些小函数进出，离线测试逐个打桩。
def _trade_cal() -> dict | None:
    """{iso日: 是否交易日}；日历不可用返回 None（评审节奏退回自然日）。"""
    try:
        from .seatdata import _trade_cal
        return _trade_cal()
    except Exception:                          # noqa: BLE001 日历拿不到不阻断评审
        return None


def _zy_ignitions() -> pd.DataFrame:
    """紫阳点火 (日,股) + 次日涨幅（证据 join 右表；复用 fusion 口径）。"""
    from .fusion import _zy_ignitions as _ig
    return _ig()


def _seat_events(code: str, ign: pd.DataFrame) -> tuple[set, list] | None:
    """某席位（按 yyb 代码）的 (紫阳点火同日共击事件集合, 自己的主板净买事件日期)。

    西大街（10046745）走 kaiyuan 专属档；其余在 partner_trades/。无档/坏档返回 None。
    """
    csv = _csv_path(code)
    if not os.path.exists(csv):
        return None
    from .fusion import _dedupe_net_buys
    try:
        ev = _dedupe_net_buys(csv)
    except Exception:                      # noqa: BLE001 坏档=无证据
        return None
    ig_pairs = {(r.交易日期, r.股票代码) for r in ign.itertuples(index=False)}
    dates, codes = list(ev["交易日期"]), list(ev["股票代码"])
    return {(d, s) for d, s in zip(dates, codes) if (d, s) in ig_pairs}, dates


def _csv_path(code: str) -> str:
    """席位明细 CSV 路径（西大街走 kaiyuan 专属档）。"""
    if code == "10046745":
        return C.KAIYUAN_TRADES_CSV
    return os.path.join(C.FUSION_PARTNER_DIR, f"{code}.csv")


def _has_csv(code: str) -> bool:
    return os.path.exists(_csv_path(code))


def _pull_csv(code: str) -> bool:
    """席位明细 CSV 就位（无则拉全量；空/失败不落盘）。"""
    path = _csv_path(code)
    if os.path.exists(path):
        return True
    try:
        import akshare as ak
        import io as _io
        from contextlib import redirect_stderr
        buf = _io.StringIO()
        with redirect_stderr(buf):
            df = ak.stock_lhb_yyb_detail_em(symbol=code)
        if df is None or not len(df):
            return False
        fstore.write_dataframe_csv(path, df)
        return True
    except Exception:                      # noqa: BLE001 拉取失败下届重试
        return False


def _probe(name: str, stock_code: str, day: str) -> str | None:
    return probe_yyb_code(name, stock_code, day)


def _lhb_buy(code: str, day: str) -> dict | None:
    """某股某日买入榜 {席位名: 买入额}；无榜返回 {}，请求失败返回 None。"""
    import akshare as ak
    import io as _io
    from contextlib import redirect_stderr
    buf = _io.StringIO()
    try:
        with redirect_stderr(buf):
            df = ak.stock_lhb_stock_detail_em(symbol=code, date=day, flag="买入")
    except Exception:                      # noqa: BLE001
        return None
    if df is None or not len(df):
        return {}
    col_name = next(c for c in df.columns if "营业部" in c)
    col_buy = next(c for c in df.columns if "买入" in c)
    out = {}
    for _, r in df.iterrows():
        n = str(r[col_name]).strip()
        v = pd.to_numeric(r.get(col_buy), errors="coerce")
        out[n] = max(out.get(n, 0), 0 if pd.isna(v) else float(v))
    return out


def _load_raw() -> pd.DataFrame:
    """两份 relay 原始数据合并（调研存档 + 引擎增量）；都没有返回空表。"""
    frames = []
    for path in (relay_raw(), relay_pool_raw()):
        if os.path.exists(path):
            df = pd.read_json(path, convert_dates=False)
            if len(df) and "partner" in df:
                frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["seat", "code", "day", "tag", "partner", "amt"])
    df = pd.concat(frames, ignore_index=True)
    df["code"] = df["code"].astype(str).str.zfill(6)
    return df


def _zy_events_since(last_day: str | None) -> list[tuple[str, str]]:
    """紫阳净买事件（主板、(日,股) 去重）中晚于 last_day 的，按日升序 [(代码, iso日)]。"""
    if not os.path.exists(C.SEAT_TRADES_CSV):
        return []
    from .fusion import _dedupe_net_buys
    ev = _dedupe_net_buys(C.SEAT_TRADES_CSV)
    if last_day:
        lo = dt.date.fromisoformat(str(last_day)[:10])
        ev = ev[ev["交易日期"] > lo]
    pairs = sorted({(str(c).zfill(6), d.isoformat()) for c, d in
                    zip(ev["股票代码"], ev["交易日期"])}, key=lambda x: (x[1], x[0]))
    return pairs


# ---------------------------------------------------------------- 证据
def _evidence(cofires: set[tuple], own_dates: list, ign: pd.DataFrame,
              asof: dt.date) -> dict:
    """滚动证据（近因指数衰减，半衰期 HALF_LIFE）。

    score = Σ 共击权重（近因加权共击次数）；share = Σ 共击权重 ÷ Σ 自己出手的权重
    （近因加权共击率：出手 100 次里有多少次跟紫阳同日打同一只票）。两者一起用是
    回测（legion_calib.py，2026-12-01）的结论：纯次数让「无处不在」的席位稀释
    先验，纯共击率会把出手多但共击最多的席位挤掉。质量项（共击日点火股 d1 中位）
    样本达 MIN_QUAL_N 才在权重里生效——先标签后计分。在任与挑战者同口径，无加成。"""
    if not cofires:
        return dict(_EMPTY_EV)
    d1_map = {(r.交易日期, r.股票代码): r.d1 for r in ign.itertuples(index=False)
              if r.d1 == r.d1}
    lo = asof - dt.timedelta(days=EVIDENCE_WINDOW)

    def wt(d: dt.date) -> float:
        return math.pow(0.5, (asof - d).days / HALF_LIFE)

    inwin = [(d, s) for d, s in cofires if lo <= d <= asof]
    score = sum(wt(d) for d, _ in inwin)
    own_in = [d for d in own_dates if lo <= d <= asof]
    own_w = sum(wt(d) for d in own_in)
    recent = sorted(float(d1_map[p]) for p in inwin if p in d1_map)
    return {"co_n90": len(inwin), "co_n_total": len(cofires), "score": round(score, 3),
            "share": round(score / own_w, 4) if own_w else 0.0, "own_n90": len(own_in),
            "d1_med": round(recent[len(recent) // 2], 2) if recent else None,
            "last_co": max((d for d, _ in inwin), default=None)}


def _refresh_evidence(pool: dict[str, dict], ign: pd.DataFrame,
                      asof: dt.date) -> None:
    """池内每个有码席位重算证据（无明细档 = 无证据）。评审日与非评审日共用。"""
    for rec in pool.values():
        got = _seat_events(rec["code"], ign)
        rec["evidence"] = _evidence(got[0], got[1], ign, asof) if got else dict(_EMPTY_EV)


# ---------------------------------------------------------------- 状态
def load_state() -> dict:
    """读军团状态。损坏文件先隔离为 .corrupt 再按空起步。

    直接「按空起步」随后 `_save_state` 覆写，会把评审留痕（reviews）连同成员
    名单一起抹掉，事后无从追查。占用类读失败（OSError）照常抛出——调用方按
    「进化失败、沿用现有名单」处理，不得在没读到旧状态时回写。
    """
    lj = legion_json()
    if os.path.exists(lj):
        try:
            return json.loads(Path(lj).read_text(encoding="utf-8"))
        except ValueError as e:            # JSON 解析/解码失败 = 内容坏了
            try:
                os.replace(lj, lj + ".corrupt")
            except OSError:
                pass
            print(f"[军团] legion.json 损坏（{type(e).__name__}），已隔离为 "
                  ".corrupt，按空起步（现役回退 DEFAULT_SQUAD）")
    return {"schema": 6, "members": {}, "challengers": {}, "reviews": [],
            "last_review": "", "degraded": []}


def _save_state(state: dict) -> None:
    state["schema"] = 6
    state["updated_at"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    fstore.write_text(legion_json(),
                      json.dumps(state, ensure_ascii=False, indent=2, default=str))


# ---------------------------------------------------------------- 降级台账（2026-12-02 复审）
def _degraded_key(seat: str, kind: str) -> tuple[str, str]:
    return (str(seat or ""), str(kind or ""))


def _kind_from_reason(reason: str) -> str:
    if "探码" in reason:
        return "probe"
    if "csv" in reason.lower():
        return "csv"
    return "unknown"


def _migrate_degraded(state: dict) -> list[dict]:
    """v5 → v6：从旧 reviews 留痕恢复最后一次评审的未解决降级。"""
    try:
        reviews = [r for r in (state.get("reviews") or []) if isinstance(r, dict)]
        if not reviews:
            return []
        last_date = max(str(r.get("date") or "") for r in reviews)
        out, seen = [], set()
        for r in reviews:
            date = str(r.get("date") or "")
            if date and date != last_date:
                continue
            if not r.get("degraded"):
                continue
            seat = str(r.get("seat") or "")
            if not seat:
                continue
            kind = str(r.get("kind") or _kind_from_reason(str(r.get("reason") or "")))
            key = _degraded_key(seat, kind)
            if key in seen:
                continue
            seen.add(key)
            out.append({"date": date, "month": date[:7],
                        "action": r.get("action") or "skip", "seat": seat,
                        "kind": kind, "reason": r.get("reason") or "",
                        "degraded": True, "migrated": True})
        return out
    except Exception:                    # noqa: BLE001 迁移失败不得崩掉旧状态
        return []


def _effective_degraded(state: dict) -> tuple[list[dict], bool]:
    raw = state.get("degraded")
    if isinstance(raw, list):
        return list(raw), False
    return _migrate_degraded(state), True


def _degrade_into(deg: dict, seat: str, kind: str, reason: str,
                  today: dt.date) -> None:
    key = _degraded_key(seat, kind)
    if key in deg and not deg[key].get("carried_over"):
        return
    deg[key] = {"date": today.isoformat(), "month": today.strftime("%Y-%m"),
                "action": "skip", "seat": seat, "kind": kind,
                "reason": reason, "degraded": True}


def _resolve_into(deg: dict, seat: str, kind: str | None = None) -> None:
    for k in [k for k in deg if k[0] == seat and (kind is None or k[1] == kind)]:
        deg.pop(k, None)


# ---------------------------------------------------------------- 池
def _excluded(name: str) -> bool:
    """只有聚合通道账户被挡在外面；具名席位一律凭战绩参选。"""
    return (any(c in name for c in CHANNELS)
            or any(p in name for p in POLICY_EXCLUDE))


def _eligible(rec: dict) -> bool:
    """可评 = 明细档就位 + 两道战绩门槛（90 日共击 ≥ MIN_CO_N90、共击率 ≥ MIN_SHARE）。
    门槛对游资/量化/外资一视同仁：挡的不是身份，是「只撞上过一两次」和「到处都在」。"""
    ev = rec.get("evidence") or {}
    return (_has_csv(rec["code"]) and ev.get("co_n90", 0) >= MIN_CO_N90
            and ev.get("share", 0.0) >= MIN_SHARE)


def _rank_key(rec: dict) -> tuple:
    """排序：按 RANK_BY 选定的尺子降序，共击次数次之，名字兜底（确定性）。"""
    ev = rec["evidence"]
    return (-ev["share"] if RANK_BY == "share" else -ev["score"], -ev["co_n90"], rec["name"])


def _short_name(full: str, code: str, taken: set) -> str:
    """全名→短名。已知盟友查表；其余「公司名 + 营业部/分公司名」（例：平安证券股份
    有限公司浙江分公司 → 平安浙江分公司）。截断后撞名以代码尾号区分。"""
    if full in KNOWN_FULL:
        return KNOWN_FULL[full]
    parts = _SPLIT.split(full, maxsplit=1)
    if len(parts) == 2:
        name = parts[0] + parts[1].replace("证券营业部", "")
    else:
        name = full.replace("证券营业部", "")
    name = name[:24]
    return name if name not in taken else f"{name[:19]}#{str(code)[-4:]}"


def _build_pool(state: dict) -> tuple[dict[str, dict], dict[str, dict], dict[str, str]]:
    """成员与挑战者按 yyb 代码归并。

    返回 (pool, codeless, aliases)：pool={code: {name, role, relay_n, evidence}}，
    codeless={名: {relay_n, probe_tried}}，aliases={全名: 代码}（探码得到的身份，
    防止下届播种时把已入池席位的全名再当成新席位）。同码异名只留一条、在任短名
    为准；聚合通道账户就地清除；已知盟友的全名（席位已在册）不必再探码。
    """
    pool: dict[str, dict] = {}
    codeless: dict[str, dict] = {}
    aliases: dict[str, str] = dict(state.get("aliases") or {})
    for role, section in (("member", state.get("members") or {}),
                          ("challenger", state.get("challengers") or {})):
        for name, rec in (section or {}).items():
            rec = rec or {}
            if _excluded(name):
                continue
            code, relay_n = rec.get("code"), int(rec.get("relay_n") or 0)
            if not code:
                codeless[name] = {"relay_n": relay_n, "probe_tried": rec.get("probe_tried")}
                continue
            cur = pool.get(code)
            if cur is None:
                pool[code] = {"code": code, "name": KNOWN_FULL.get(name, name),
                              "role": role, "relay_n": relay_n, "evidence": rec.get("evidence")}
            else:                           # 名异码同：合并；在任短名为准，其余取短名
                cur["relay_n"] = max(cur["relay_n"], relay_n)
                alias = KNOWN_FULL.get(name, name)
                if role == "member":
                    cur["role"], cur["name"] = "member", alias
                elif len(alias) < len(cur["name"]):
                    cur["name"] = alias
    taken: set = set()
    for rec in pool.values():              # 仍在册的全名（探到码的挑战者）派生短名
        if len(rec["name"]) > 10 or "证券" in rec["name"]:
            rec["name"] = _short_name(rec["name"], rec["code"], taken)
        taken.add(rec["name"])
    named = taken
    for name in list(codeless):
        if KNOWN_FULL.get(name) in named:
            del codeless[name]             # 已知盟友的全名：席位已在册
    return pool, codeless, aliases


def _seed(pool: dict[str, dict], codeless: dict[str, dict],
          aliases: dict[str, str]) -> int:
    """relay 原始数据里紫阳同日榜的伙伴并入池（已在册的只累计 relay_n）。返回新入池数。"""
    raw = _load_raw()
    if raw.empty:
        return 0
    z = raw[(raw["seat"] == "ziyang") & (raw["tag"] == "cur") & (raw["partner"] != C.SEAT_NAME)]
    by_name = {r["name"]: r for r in pool.values()}
    n = 0
    for full, cnt in sorted(z["partner"].value_counts().items(), key=lambda kv: -kv[1]):
        if _excluded(full):
            continue
        hit = pool.get(aliases.get(full))          # 探过码的席位：按身份找，不再当新人
        if hit is None:
            key = KNOWN_FULL.get(full, full)
            hit = by_name.get(key)
        if hit is not None:
            hit["relay_n"] = max(hit["relay_n"], int(cnt))
        elif full in codeless:
            codeless[full]["relay_n"] = max(codeless[full]["relay_n"], int(cnt))
        else:
            codeless[full] = {"relay_n": int(cnt), "probe_tried": None}
            n += 1
    return n


def _sample_for(name: str, raw: pd.DataFrame) -> tuple[str, str]:
    """该席位与紫阳同榜的一个 (股票代码, YYYYMMDD) 样本（探码入参）；没有返回空串。"""
    if raw.empty:
        return "", ""
    hit = raw[(raw["partner"] == name) & (raw["seat"] == "ziyang") & (raw["tag"] == "cur")]
    if not len(hit):
        return "", ""
    row = hit.iloc[0]
    return row["code"], str(row["day"]).replace("-", "")


def _extend_pool(state: dict, deadline: float) -> int:
    """增量重发现：紫阳净买事件日晚于 pool_raw_last_day 的，拉当日买入榜，把同榜
    席位并入 _relay_pool_raw.json（只增；relay_map_fresh 等调研存档不动）。

    按事件日成批推进：预算或时限用尽就停在最后一个完整处理的事件日，下届接着来。
    返回本次处理的请求数。"""
    last = state.get("pool_raw_last_day")
    if not last:                            # 旧档案：从调研存档覆盖到的那天起
        raw = _load_raw()
        z = raw[(raw["seat"] == "ziyang") & (raw["tag"] == "cur")] if len(raw) else raw
        last = str(z["day"].max()) if len(z) else None
    by_day: dict[str, list[str]] = {}
    for code, day in _zy_events_since(last):
        by_day.setdefault(day, []).append(code)
    if not by_day:
        return 0
    rows, used, last_done = [], 0, last
    for day in sorted(by_day):
        if used and (used + len(by_day[day]) > RELAY_BUDGET
                     or time.monotonic() > deadline):
            break                           # 当天一开始就检查，保证事件日整日处理
        for code in by_day[day]:
            bl = _lhb_buy(code, day.replace("-", ""))
            used += 1
            time.sleep(C.FETCH_SLEEP)
            for name, amt in (bl or {}).items():
                if name != C.SEAT_NAME and not _excluded(name):
                    rows.append({"seat": "ziyang", "code": code, "day": day,
                                 "tag": "cur", "partner": name, "amt": amt})
        last_done = day
    if last_done != last:
        old = fstore.read_json(relay_pool_raw(), default=[]) or []
        fstore.write_json(relay_pool_raw(), list(old) + rows)
        state["pool_raw_last_day"] = last_done
    return used


def _probe_codeless(pool: dict[str, dict], codeless: dict[str, dict],
                    aliases: dict[str, str], today: dt.date, deadline: float,
                    degraded: dict | None = None) -> int:
    """无码席位探码（预算内，relay 频次高者优先）。成功入池并记下「全名→代码」；
    失败记日，PROBE_RETRY_DAYS 内不再试。返回探码次数。"""
    raw = _load_raw()
    due = []
    for name, rec in codeless.items():
        tried = rec.get("probe_tried")
        fresh = bool(tried) and (today - dt.date.fromisoformat(str(tried)[:10])).days < PROBE_RETRY_DAYS
        if not fresh:
            due.append((name, rec))
    due.sort(key=lambda kv: (-kv[1]["relay_n"], kv[0]))
    taken = {r["name"] for r in pool.values()}
    n = 0
    for name, rec in due:
        if n >= PROBE_BUDGET or time.monotonic() > deadline:
            break
        rec["probe_tried"] = today.isoformat()
        n += 1
        stock, day = _sample_for(name, raw)
        code = _probe(name, stock, day) if stock and day else None
        if not code:
            if degraded is not None:
                _degrade_into(degraded, name, "probe", "探码失败，留池待下届", today)
            continue
        if degraded is not None:
            _resolve_into(degraded, name, "probe")
        codeless.pop(name, None)
        aliases[name] = code
        cur = pool.get(code)
        if cur is not None:                 # 名异码同：席位已在册（多半是现任）
            cur["relay_n"] = max(cur["relay_n"], rec["relay_n"])
            continue
        pool[code] = {"code": code, "name": _short_name(name, code, taken),
                      "role": "challenger", "relay_n": rec["relay_n"], "evidence": None}
        taken.add(pool[code]["name"])
    return n


def _fill_csv(pool: dict[str, dict], deadline: float,
              degraded: dict | None = None, today: dt.date | None = None) -> int:
    """有码无档的席位拉明细（在任优先，挑战者按 relay 频次；预算内）。返回尝试数。"""
    order = sorted((r for r in pool.values() if not _has_csv(r["code"])),
                   key=lambda r: (r["role"] != "member", -r["relay_n"], r["name"]))
    n = 0
    for rec in order:
        if n >= CSV_BUDGET or time.monotonic() > deadline:
            break
        n += 1
        ok = _pull_csv(rec["code"])
        if degraded is not None and today is not None:
            if ok:
                _resolve_into(degraded, rec["name"], "csv")
            else:
                _degrade_into(degraded, rec["name"], "csv", "CSV 拉取失败，留池待下届", today)
    return n


def _sections(pool: dict[str, dict], codeless: dict[str, dict],
              member_names: set) -> tuple[dict, dict]:
    members = {r["name"]: {"code": r["code"], "evidence": r["evidence"]}
               for r in pool.values() if r["name"] in member_names}
    challengers = {n: {"code": None, "relay_n": c["relay_n"],
                       "probe_tried": c.get("probe_tried")}
                   for n, c in codeless.items()}
    challengers.update(
        {r["name"]: {"code": r["code"], "relay_n": r["relay_n"], "evidence": r["evidence"]}
         for r in pool.values() if r["name"] not in member_names})
    return members, challengers


# ---------------------------------------------------------------- 节奏
def _td_since(last, today: dt.date) -> int:
    """(last, today] 内的交易日数。last 为空或旧版月份串（如 "2026-11"）→ 视为
    已到期；日历不可用或不覆盖 today → 退回自然日。"""
    if not last:
        return REVIEW_EVERY_TD
    try:
        d0 = dt.date.fromisoformat(str(last)[:10])
    except ValueError:
        return REVIEW_EVERY_TD
    cal = _trade_cal()
    if not cal or today.isoformat() not in cal:
        return (today - d0).days
    lo, hi = d0.isoformat(), today.isoformat()
    return sum(1 for iso, ok in cal.items() if ok and lo < iso <= hi)


def _td_until_due(last, today: dt.date) -> int:
    return max(0, REVIEW_EVERY_TD - _td_since(last, today))


# ---------------------------------------------------------------- 评审
def review(force: bool = False, today: dt.date | None = None) -> SyncMsg:
    """每 3 个交易日一次的从头重选（daily_sync 自动触发；force=True 手动）。

    在任与挑战者按同一把滚动证据分排序，取前 MEMBER_N 席；可评 = 明细档就位
    且 90 日共击 ≥ MIN_CO_N90、共击率 ≥ MIN_SHARE（游资/量化/外资一视同仁）。
    探码/明细拉取失败进入持久化降级台账，重跑不会把未解决降级洗成成功。
    """
    today = today or dt.date.today()
    state = load_state()
    prior, legacy = _effective_degraded(state)
    left = _td_until_due(state.get("last_review"), today)
    if not force and left > 0:
        if prior:
            if legacy:
                state["degraded"] = prior
                _save_state(state)
            reasons = "；".join(f"{d.get('seat')}：{d.get('reason')}" for d in prior)
            return SyncMsg(f"军团重选：距下次评审还有 {left} 个交易日（降级未解决）",
                           ok=False, error=reasons)
        if legacy:
            return SyncMsg(f"军团重选：距下次评审还有 {left} 个交易日（旧版台账待确认）",
                           ok=False, error="军团状态为旧版（缺少降级台账），请强制重评重建")
        return SyncMsg(f"军团重选：距下次评审还有 {left} 个交易日"
                       f"（每 {REVIEW_EVERY_TD} 个交易日一次）", ok=True)

    deadline = time.monotonic() + REVIEW_TIME_CAP
    ign = _zy_ignitions()
    old_names = set(state.get("members") or {})
    degraded: dict[tuple[str, str], dict] = {}
    for rec in prior:
        seat = str(rec.get("seat") or "")
        if seat:
            carried = dict(rec)
            carried["carried_over"] = True
            degraded[_degraded_key(seat, str(rec.get("kind") or ""))] = carried
    pool, codeless, aliases = _build_pool(state)
    if not pool and not codeless:           # 首次建档：兜底名单入册
        from .fusion import DEFAULT_SQUAD
        for n, v in DEFAULT_SQUAD.items():
            pool[v["code"]] = {"code": v["code"], "name": n, "role": "member",
                               "relay_n": 0, "evidence": None}
    _seed(pool, codeless, aliases)
    n_ev = _extend_pool(state, deadline)
    if n_ev:
        _seed(pool, codeless, aliases)
    n_probe = _probe_codeless(pool, codeless, aliases, today, deadline, degraded)
    n_csv = _fill_csv(pool, deadline, degraded, today)
    _refresh_evidence(pool, ign, today)

    eligible = sorted((r for r in pool.values() if _eligible(r)), key=_rank_key)
    chosen = eligible[:MEMBER_N]
    names = {r["name"] for r in chosen}
    promoted = sorted(names - old_names)
    demoted = sorted(old_names - names)

    new = {"members": None, "challengers": None,
           "last_review": today.isoformat(), "member_n": MEMBER_N,
           "pool_raw_last_day": state.get("pool_raw_last_day"),
           "aliases": aliases,
           "degraded": list(degraded.values()),
           "policy": {"half_life_days": HALF_LIFE, "evidence_window_days": EVIDENCE_WINDOW,
                      "review_every_trading_days": REVIEW_EVERY_TD,
                      "reselect_from_scratch": True, "rank_by": RANK_BY,
                      "min_co_n90": MIN_CO_N90, "min_share": MIN_SHARE},
           "reviews": (state.get("reviews") or [])[-59:]}
    new["members"], new["challengers"] = _sections(pool, codeless, names)
    new["reviews"].append({
        "date": today.isoformat(), "action": "reselect", "in": promoted, "out": demoted,
        "n_eligible": len(eligible), "n_coded": len(pool), "n_codeless": len(codeless),
        "new_events": n_ev, "probed": n_probe, "csv_pulled": n_csv,
        "ranked": [[r["name"], r["evidence"]["score"], r["evidence"]["share"]]
                   for r in eligible[:MEMBER_N + 3]],
        "reason": (f"每{REVIEW_EVERY_TD}个交易日从头重选：可评席位 {len(eligible)} 个，"
                   f"取前 {min(MEMBER_N, len(eligible))}")})
    _save_state(new)

    pm = "、".join(promoted) or "无"
    dm = "、".join(demoted) or "无"
    summary = (f"军团重选[{today}]：进 {pm}｜出 {dm}｜"
               f"可评 {len(eligible)}/{len(pool) + len(codeless)}｜"
               f"探码 {n_probe}｜新档 {n_csv}｜新增事件 {n_ev}")
    fails = [f"{d.get('seat')}：{d.get('reason')}" for d in degraded.values()]
    return SyncMsg(summary, ok=not fails, error="；".join(fails) if fails else None)


def daily_tick(today: dt.date | None = None) -> SyncMsg:
    """daily_sync 挂点：到期就重选；未到期的日子证据分与质量权重照样重算落盘。"""
    today = today or dt.date.today()
    state = load_state()
    left = _td_until_due(state.get("last_review"), today)
    if left <= 0:
        r = review(today=today)
        return SyncMsg(f"军团tick：{r}", ok=bool(getattr(r, "ok", True)),
                       error=getattr(r, "error", None))
    pool, codeless, aliases = _build_pool(state)
    if pool:
        _refresh_evidence(pool, _zy_ignitions(), today)
    keep = {r["name"] for r in pool.values() if r["role"] == "member"}
    state["members"], state["challengers"] = _sections(pool, codeless, keep)
    state["aliases"] = aliases
    _save_state(state)
    top = "、".join(sorted(keep)) or "无"
    prior, legacy = _effective_degraded(state)
    if prior:
        reasons = "；".join(f"{d.get('seat')}：{d.get('reason')}" for d in prior)
        return SyncMsg(f"军团tick：证据与权重已刷新（现役 {top}），距下次重选还有 {left} 个交易日",
                       ok=False, error=reasons)
    if legacy:
        return SyncMsg(f"军团tick：证据与权重已刷新（现役 {top}），距下次重选还有 {left} 个交易日",
                       ok=False, error="军团状态为旧版（缺少降级台账），请强制重评重建")
    return SyncMsg(f"军团tick：证据与权重已刷新（现役 {top}），"
                   f"距下次重选还有 {left} 个交易日", ok=True)


# ---------------------------------------------------------------- 消费接口
def active_squad() -> dict[str, dict]:
    """现役军团（legion.json 为准；无档案回退 DEFAULT_SQUAD 兜底）。

    返回与 fusion.DEFAULT_SQUAD 同形：{席位名: {"code":…, "csv":…}}——消费方
    （ensure_partner_trades/squad_keys/co_attack_stats）零改动换源。
    """
    state = load_state()
    members = state.get("members") or {}
    if members:
        # 有档案即用现役成员（哪怕暂缺 1 席——回退陈旧兜底反而失真）
        from .fusion import DEFAULT_SQUAD
        out = {}
        for n, m in members.items():
            code = m.get("code")
            if code == "10046745":          # 西大街走 kaiyuan 专属档
                out[n] = {"code": code, "csv": None}
                continue
            csv = os.path.join(C.FUSION_PARTNER_DIR, f"{code}.csv")
            out[n] = {"code": code,
                      "csv": (f"{code}.csv" if os.path.exists(csv) else None)}
        return out
    from .fusion import DEFAULT_SQUAD
    return DEFAULT_SQUAD


def seat_weights() -> dict[str, float]:
    """per-seat 质量权重（共振建议层用；样本 <MIN_QUAL_N 回 1.0）。"""
    state = load_state()
    weights = {}
    for n, m in (state.get("members") or {}).items():
        e = m.get("evidence") or {}
        d1, n90 = e.get("d1_med"), e.get("co_n90") or 0
        if d1 is not None and n90 >= MIN_QUAL_N:
            weights[n] = round(max(0.5, min(1.5, 0.75 + d1 / 4.0)), 2)
        else:
            weights[n] = 1.0
    return weights


def report() -> str:
    """军团现状（成员证据表 + 最近几届重选留痕）。"""
    st = load_state()
    ch = st.get("challengers") or {}
    coded = sum(1 for c in ch.values() if c.get("code"))
    lines = [f"现役军团（{len(st.get('members') or {})}/{MEMBER_N}）；上次重选 "
             f"{st.get('last_review') or '—'}，每 {REVIEW_EVERY_TD} 个交易日从头重选一次"]
    for n, m in sorted((st.get("members") or {}).items(),
                       key=lambda kv: -((kv[1].get("evidence") or {}).get("score") or 0)):
        e = m.get("evidence") or {}
        lines.append(f"  {n}({m.get('code')}) 90日共击{e.get('co_n90', 0)}/{e.get('own_n90', 0)}"
                     f"｜共击率{e.get('share', 0):.1%}｜证据分{e.get('score')}｜"
                     f"d1中位{e.get('d1_med')}%｜最近共击{e.get('last_co')}")
    lines.append(f"挑战者池 {len(ch)}：有码 {coded}、无码待探 {len(ch) - coded}")
    deg, _legacy = _effective_degraded(st)
    if deg:
        lines.append(f"未解决降级（{len(deg)}）："
                     + "、".join(f"{d.get('seat')}（{d.get('reason')}）" for d in deg))
    for d in (st.get("reviews") or [])[-6:]:
        lines.append(f"  [{d.get('date')}] {d.get('action')} "
                     f"进={d.get('in', d.get('seat'))} 出={d.get('out', '')} "
                     f"({str(d.get('reason', ''))[:60]})")
    return "\n".join(lines)
