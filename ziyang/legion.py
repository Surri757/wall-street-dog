# -*- coding: utf-8 -*-
"""军团自动进化引擎（2026-11-22 用户定向：内置自动化学习更新迭代优化）。

━━━ 调研结论（relay_map_fresh 月度稳定性视图，8~11月）━━━
盟友关系**非稳态**——静态名单必然过期：
- 开源太华路 ×8 全在 8 月，9/10/11 月共击 0（代表性已过期，首月重排即降出）；
- 万豪世家 2/2/2/2 月月稳定；国信浙江互联网 11 月突现 ×5（量化散户跟随）；
- 江苏路 11 月走强 ×4；国新北京 2/7/0/6 活跃但波动。
→ 成员资格由**滚动证据分**近因指数衰减自动重排，不靠人工拍板。

━━━ 自动闭环（随 daily_sync 自驱，评审段全程离线）━━━
1. 日：伙伴 CSV 保鲜（daily_sync 既有）→ 共击证据重算（离线 join）→
   fusion 共击画像刷新 → per-seat 质量权重更新
2. 月：每月首个 daily_sync 触发 review()——90 日滚动证据分（近因半衰期
   45d）→ **在任稳定条款**：挑战者分 > 在任分 × 1.5 才换血（防成员震荡，
   换血成本=squad20 先验的统计噪声）→ 产出 legion.json（成员/证据/决策
   留痕，审计可查）；新成员无明细 CSV 时按名探码（seatdata.probe_yyb_code）
   并自动拉取
3. 季：全量 relay 重发现（网络重，relay_fresh.py 手动/定期）→ 新盟友进入
   挑战者池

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

import fstore
import pandas as pd
from syncmsg import SyncMsg

from . import config as C
from .seatdata import probe_yyb_code

def legion_json() -> str:
    """军团状态档路径（**运行时**取 config，--out 变更即时生效）。

    复审 B-4：此前硬编码 <ROOT>/out/research/fusion，--out 时军团状态仍写进
    默认目录，与融合画像/紫阳画像分家成两棵树。
    """
    return os.path.join(C.FUSION_DIR, "legion.json")


def relay_raw() -> str:
    """relay 原始档路径（运行时取，--out 变更即时生效）。"""
    return os.path.join(C.FUSION_DIR, "_relay_fresh_raw.json")

MEMBER_N = 5              # 军团定额
EVIDENCE_WINDOW = 90      # 证据回看（自然日）
HALF_LIFE = 45.0          # 近因半衰期（天）
HYSTERESIS = 1.5          # 在任稳定条款：挑战者分 > 在任分 × 此倍数才换血
MIN_QUAL_N = 10           # 质量权重起计的最小共击样本（先标签后计分）
CHANNELS = ("深股通", "沪股通", "机构专用")
# 政策性剔除（2026-09-20 relay 研究定性 + 用户确认）：总部/高盛/自贸区=通道型
# 被动承接；拉萨/互联网分公司=量化散户跟随——均无预测信息。注意国新北京
# 虽是分公司但为游资型主力（不在剔除列）。
POLICY_EXCLUDE = ("总部", "高盛", "自贸试验区", "拉萨", "互联网分公司")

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
            with open(lj, encoding="utf-8") as f:
                return json.load(f)
        except ValueError as e:            # JSON 解析/解码失败 = 内容坏了
            try:
                os.replace(lj, lj + ".corrupt")
            except OSError:
                pass
            print(f"[军团] legion.json 损坏（{type(e).__name__}），已隔离为 "
                  ".corrupt，按空起步（现役回退 DEFAULT_SQUAD）")
    return {"members": {}, "challengers": {}, "reviews": [],
            "last_review": "", "degraded": []}


def _save_state(state: dict) -> None:
    state["updated_at"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    fstore.write_text(legion_json(),
                      json.dumps(state, ensure_ascii=False, indent=2, default=str))


# ---------------------------------------------------------------- 状态迁移
def _degraded_key(seat: str, kind: str) -> tuple[str, str]:
    """降级台账去重键：（席位, 原因类型）。"""
    return (str(seat or ""), str(kind or ""))


def _kind_from_reason(reason: str) -> str:
    """从旧版留痕的原因文本反推原因类型（v5 记录没有 kind 字段）。"""
    if "探码" in reason:
        return "probe"
    if "csv" in reason.lower():
        return "csv"
    return "unknown"


def _migrate_degraded(state: dict) -> list[dict]:
    """v5 → v6 状态迁移：从旧 reviews 留痕恢复未解决降级（补顶层 degraded 台账）。

    v5（第四轮 P2 修复前）失败评审只往 reviews 留痕写 degraded:true 记录，
    **没有顶层 degraded 台账**；v6 加载旧文件后原样返回，同月非强制早退只读
    不存在的顶层字段 → 直接 ok=True：部署新 head 后，旧降级信号全丢。

    还原口径：reviews 留痕按轮次追加，取「留痕里最后一次评审日」的那一块
    （同日多轮合并）中的 degraded:true 记录 = 该轮未解决的降级；更早轮次的
    失败已被后续评审覆盖，不重复计入（否则陈年失败永久挂着）。无日期的留痕
    按「轮次未知」保守计入。

    v5 记录没有 kind 字段：按 reason 文本归类（探码失败→probe、CSV 拉取失败
    →csv），其余归 unknown；补 month 字段，migrated=True 标记来源为迁移而
    非本轮实测。迁移不得因旧文件崩掉（异常一律降级为空台账）。
    """
    try:
        reviews = [r for r in (state.get("reviews") or []) if isinstance(r, dict)]
        if not reviews:
            return []
        last_date = max(str(r.get("date") or "") for r in reviews)
        out: list[dict] = []
        seen: set[tuple[str, str]] = set()
        for r in reviews:
            date = str(r.get("date") or "")
            if date and date != last_date:
                continue                  # 更早轮次：已被后续评审覆盖
            if not r.get("degraded"):
                continue
            seat = str(r.get("seat") or "")
            if not seat:
                continue
            kind = str(r.get("kind")
                       or _kind_from_reason(str(r.get("reason") or "")))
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
    """当前状态的未解决降级台账 + 是否旧版（缺顶层台账）。

    返回 (台账, legacy)。legacy=True = 状态文件是 v5 旧形状（只有 last_review
    + reviews 留痕，没有顶层 degraded 字段），此时台账由旧留痕迁移还原
    （见 _migrate_degraded）。
    """
    raw = state.get("degraded")
    if isinstance(raw, list):
        return list(raw), False
    return _migrate_degraded(state), True


# ---------------------------------------------------------------- 证据
def _zy_ignitions() -> pd.DataFrame:
    """紫阳点火 (日,股) + 次日涨幅（证据 join 右表；复用 fusion 口径）。"""
    from .fusion import _zy_ignitions as _ig
    return _ig()


def _seat_cofires(code: str, ign: pd.DataFrame) -> set[tuple]:
    """某席位（按 yyb 代码）的紫阳点火同日共击事件集合（离线 join）。

    西大街（10046745）走 kaiyuan 专属档；其余在 partner_trades/。
    """
    csv = (C.KAIYUAN_TRADES_CSV
           if code == "10046745"
           else os.path.join(C.FUSION_PARTNER_DIR, f"{code}.csv"))
    if not os.path.exists(csv):
        return set()
    from .fusion import _dedupe_net_buys
    try:
        ev = _dedupe_net_buys(csv)
    except Exception:                      # noqa: BLE001 坏档=无证据
        return set()
    ig_pairs = {(r.交易日期, r.股票代码) for r in ign.itertuples(index=False)}
    return {(d, s) for d, s in zip(ev["交易日期"], ev["股票代码"])
            if (d, s) in ig_pairs}


def _evidence(cofires: set[tuple], ign: pd.DataFrame, asof: dt.date,
              incumbent: bool) -> dict:
    """滚动证据分：近因指数衰减为主项（调研实证：月度分布漂移是成员过期的
    首要信号）；质量项（共击日点火股 d1 中位）样本达 MIN_QUAL_N 才呈现——
    先标签后计分，不早进评分。在任者 +0.75 稳定加成（抗证据噪声）。"""
    d1_map = {(r.交易日期, r.股票代码): r.d1 for r in ign.itertuples(index=False)
              if r.d1 == r.d1}
    lo = asof - dt.timedelta(days=EVIDENCE_WINDOW)
    score = 0.0
    recent, n90 = [], 0
    for d, s in cofires:
        if not (lo <= d <= asof):
            continue
        age = (asof - d).days
        score += math.pow(0.5, age / HALF_LIFE)
        n90 += 1
        v = d1_map.get((d, s))
        if v is not None:
            recent.append(float(v))
    recent.sort()
    d1_med = round(recent[len(recent) // 2], 2) if recent else None
    return {"co_n90": n90, "co_n_total": len(cofires),
            "score": round(score + (0.75 if incumbent else 0.0), 3),
            "raw_score": round(score, 3),
            "d1_med": d1_med,
            "last_co": (max((d for d, _ in cofires if lo <= d <= asof),
                            default=None))}


# ---------------------------------------------------------------- 拉取
def _ensure_member_csv(code: str) -> bool:
    """成员明细 CSV 就位（无则拉全量；与 fusion 拉取同纪律：空/失败不落盘）。"""
    path = os.path.join(C.FUSION_PARTNER_DIR, f"{code}.csv")
    if os.path.exists(path):
        return True
    try:
        import akshare as ak
        df = ak.stock_lhb_yyb_detail_em(symbol=code)
        if df is None or not len(df):
            return False
        fstore.write_dataframe_csv(path, df)
        return True
    except Exception:                      # noqa: BLE001 拉取失败下月重试
        return False


# ---------------------------------------------------------------- 评审
def review(force: bool = False, today: dt.date | None = None) -> SyncMsg:
    """月度军团重排（每月首个 daily_sync 自动触发；force=True 手动）。

    在任 5 席 + 挑战者池（relay raw 非通道席位，yyb 探码入池）统一按滚动
    证据分排序；在任稳定条款（HYSTERESIS）防换血震荡；决策与依据全量留痕。

    返回 SyncMsg（复审#5）：探码/明细拉取失败被记 skip 后评审照常完成，此前
    只返回普通摘要串 → daily_sync 无从得知，整体仍记 ok:true。

    第四轮 P2（维护者 2026-12-02 复审，两项合并前必修）：
    - P2-1 预取失败进降级清单：Top-10 挑战者预取（探码 + 明细 CSV）此前**完全
      忽略 `_ensure_member_csv()` 的返回值**——成员已满、`_admit()` 根本不会被
      调用时，失败不进 decisions → fails 为空 → review()/daily_tick() 返回
      ok=True；缺失明细还让挑战者证据分归零、悄悄改变换血判断。现在预取失败
      与 `_admit()` 失败共用同一去重台账（按（席位, 原因类型）只记一条）。
    - P2-2 未解决的降级在重跑后仍可观测：降级原因持久化进 legion.json 的
      `degraded`，同月重跑的早退分支据此继续返回 ok=False，不再改记成功；
      下次评审无失败即清空，早退分支才回到 ok=True。

    第五轮 P1（维护者 2026-12-02 复审）：
    - P1-1 完整重跑不再清空「未复验」的旧降级：台账从持久化状态**继承**，不是
      每轮从空 dict 开始无条件覆盖。只有本轮**实际复验**成功/恢复的条目才清
      除；本轮既没预取也没入册（席位已跌出 Top-10 且成员已满）的旧降级原样
      保留，评审继续返回 ok=False。
    - P1-2 v5 → v6 状态迁移：旧状态（只有 last_review + reviews[].degraded，
      没有顶层 degraded 台账）加载后由 `_migrate_degraded()` 还原未解决降级；
      缺少顶层台账时的早退分支**保守返回失败**，不把旧降级洗成成功。
    """
    today = today or dt.date.today()
    state = load_state()
    month = today.strftime("%Y-%m")
    prior, legacy = _effective_degraded(state)   # 旧版状态在此迁移还原台账
    if not force and state.get("last_review") == month:
        # 第四轮 P2-2 + 第五轮 P1-2：上轮评审留下**未解决的降级**时，早退不得
        # 改记成功——否则同月/同日重跑会把 ok=False 洗成 ok=True，紫阳 degraded
        # 不再包含军团问题，sync_status.json 被覆盖成成功（降级就此消失）。
        if prior:
            reasons = "；".join(f"{d.get('seat')}：{d.get('reason')}" for d in prior)
            if legacy:
                # 迁移落盘：台账补成 v6 形状，后续早退直接读台账（仍 ok=False）
                state["degraded"] = prior
                _save_state(state)
            return SyncMsg(f"军团评审：{month} 已评审（降级未解决）", ok=False,
                           error=reasons)
        if legacy:
            # 旧版状态且留痕里也还原不出降级：**无法确认**上轮是否降级 → 保守
            # 返回失败。这里刻意**不**落盘空台账：落盘后下次早退会按「v6 空台账」
            # 放行，把「无法确认」洗成成功（旧降级信号就此消失）。等下一次完整
            # 评审/强制重评重建台账后再回到正常早退。
            return SyncMsg(f"军团评审：{month} 已评审（旧版台账待确认）", ok=False,
                           error=("军团状态为旧版（缺少降级台账），无法确认上轮"
                                  "是否降级；请强制重评以重建台账"))
        return SyncMsg(f"军团评审：{month} 已完成（跳过）", ok=True)

    ign = _zy_ignitions()
    members = dict(state.get("members") or {})
    challengers = dict(state.get("challengers") or {})
    if not members:                        # 首次建档：兜底名单入册
        from .fusion import DEFAULT_SQUAD
        members = {n: {"code": v["code"]} for n, v in DEFAULT_SQUAD.items()}
    if not challengers:                    # 挑战者池种子：relay raw 非通道席位
        challengers = _seed_challengers(exclude=set(members))
    # 决策与降级台账（第四轮 P2-1）：预取与 _admit() 共用同一台账，按
    # （席位, 原因类型）去重——同一席位的同一失败只记一条，不重复计数。
    decisions: list[dict] = []
    degraded: dict[tuple[str, str], dict] = {}
    # 第五轮 P1-1：**继承**上一轮未解决的降级台账。完整重跑不得从空 dict 开始
    # 无条件覆盖持久化台账——否则「本轮未实际复验」的旧降级被静默清空并返回
    # ok=True（如某席位已跌出 Top-10 且成员已满，本轮既不预取也不 _admit()）。
    # 只有本轮真正复验成功/恢复的条目才由 _resolve() 清除。
    for rec in prior:
        seat = str(rec.get("seat") or "")
        if not seat:
            continue
        key = _degraded_key(seat, str(rec.get("kind") or ""))
        carried = dict(rec)
        carried["carried_over"] = True
        degraded[key] = carried

    def _degrade(seat: str, kind: str, reason: str) -> None:
        """登记一条降级（预取失败 / 入册前置失败共用；同席位同原因只记一次）。

        本轮再次失败 = 旧降级被**实际复验为仍然存在** → 用本轮记录覆盖继承来
        的旧记录（日期推进到本轮），并写入本轮留痕；本轮同席位同原因重复触发
        则去重（只记一条）。
        """
        key = _degraded_key(seat, kind)
        if key in degraded and not degraded[key].get("carried_over"):
            return
        rec = {"date": today.isoformat(), "month": month, "action": "skip",
               "seat": seat, "kind": kind, "reason": reason, "degraded": True}
        degraded[key] = rec
        decisions.append(rec)

    def _resolve(seat: str, kind: str | None = None) -> None:
        """该席位的降级本轮已恢复（实际复验成功）→ 从未解决降级清单移除。

        kind=None 表示该席位的全部原因类型均已恢复（入册成功）；给出 kind 时
        只清该类型（探码成功只清 probe，明细就位只清 csv）——第五轮非阻塞项：
        探码恢复后不得让同一席位同时挂着 probe 与 csv 两条原因。
        """
        for k in [k for k in degraded
                  if k[0] == seat and (kind is None or k[1] == kind)]:
            degraded.pop(k, None)

    # 挑战者证据就位：按 relay 频次 Top-10 探码+拉明细（一次性，结果持久化；
    # 无码/无档的挑战者证据分记 0，不参与换血判定——不 network 轰炸）
    #
    # 第四轮 P2-1：预取失败此前**完全被忽略**（_ensure_member_csv() 的返回值直接
    # 丢弃）——成员已满时 _admit() 不会被调用，失败不进 decisions → fails 为空
    # → review()/daily_tick() 返回 ok=True；缺失明细还会让挑战者证据分归零、
    # 悄悄改变换血判断。现在预取失败与 _admit() 失败同样进结构化降级清单。
    top_c = sorted(challengers.items(),
                   key=lambda kv: -kv[1].get("relay_n", 0))[:10]
    for n, c in top_c:
        if not c.get("code"):
            c["code"] = probe_yyb_code(n, *_probe_sample(n))
            if not c.get("code"):
                _degrade(n, "probe", "探码失败，留池待下月")
                continue
        # 已有/刚取到 yyb 码 → 探码类降级已恢复（只清 probe，不动 csv）
        _resolve(n, "probe")
        if not _ensure_member_csv(c["code"]):
            _degrade(n, "csv", "CSV 拉取失败，留池待下月")
        else:
            _resolve(n, "csv")            # 明细就位 → csv 类降级已恢复

    def _ev(code: str | None, incumbent: bool) -> dict:
        cofires = _seat_cofires(code, ign) if code else set()
        return _evidence(cofires, ign, today, incumbent) | {"code": code}

    ev_m = {n: _ev(m.get("code"), True) for n, m in members.items()}
    ev_c = {n: _ev(c.get("code"), False) for n, c in challengers.items()}

    def key(kv):
        return (-kv[1]["score"], -kv[1]["co_n90"], kv[0])

    ranked_m = sorted(ev_m.items(), key=key)
    ranked_c = sorted(ev_c.items(), key=key)

    demoted, promoted = [], []

    def _admit(name, e):
        """挑战者入册前置：探码（无码）+ 查重（名异码同防重复入册）+ 拉明细。"""
        code = e.get("code")
        if not code:
            code = probe_yyb_code(name, *_probe_sample(name))
            if code:
                _resolve(name, "probe")   # 探码成功 → probe 类降级已恢复
        if not code:
            _degrade(name, "probe", "探码失败，留池待下月")
            return None
        if code in {m.get("code") for m in members.values()}:
            decisions.append({"date": today.isoformat(), "action": "skip",
                              "seat": name, "reason": "名异码同（已是成员）"})
            return None
        if any(p in name for p in POLICY_EXCLUDE):
            decisions.append({"date": today.isoformat(), "action": "skip",
                              "seat": name, "reason": "通道型/量化散户，政策剔除"})
            return None
        if not _ensure_member_csv(code):
            _degrade(name, "csv", "CSV 拉取失败，留池待下月")
            return None
        _resolve(name)                 # 预取失败本轮已恢复 → 不算未解决降级
        return code

    # ① 空位补齐：成员不足定额时按证据分直接晋升（补位≠置换，无稳定条款）
    need = MEMBER_N - len(ranked_m)
    pool = list(ranked_c)
    while need > 0 and pool:
        name, e = pool.pop(0)
        code = _admit(name, e)
        if not code:
            continue
        short = KNOWN_FULL.get(name, name)      # 已知盟友以短名入册
        promoted.append((short, code))
        decisions.append({"date": today.isoformat(), "action": "promote",
                          "seat": short, "code": code, "score": e["score"],
                          "reason": (f"空位补齐：90日证据分 {e['score']}"
                                     f"（共击 {e['co_n90']}）")})
        need -= 1

    # ② 置换换血：在任末位被最强挑战者以 HYSTERESIS 倍压制 → 1:1 末位置换
    #（每届最多 2 次，防成员剧烈震荡；换血成本=squad20 先验的统计噪声）
    pool = list(ranked_c)
    swaps = 0
    while pool and swaps < 2:
        bottom = ranked_m[len(ranked_m) - 1 - swaps]
        best = pool[0]
        if best[1]["score"] <= bottom[1]["score"] * HYSTERESIS:
            break                          # 稳定条款：不足倍差不强拆在任
        code = _admit(best[0], best[1])
        if not code:
            pool.pop(0)
            continue
        demoted.append(bottom[0])
        in_short = KNOWN_FULL.get(best[0], best[0])
        promoted.append((in_short, code))
        decisions.append({"date": today.isoformat(), "action": "swap",
                          "out": bottom[0], "out_score": bottom[1]["score"],
                          "in": in_short, "in_code": code,
                          "in_score": best[1]["score"],
                          "reason": (f"90日证据分 {best[1]['score']} > "
                                     f"{bottom[1]['score']}×{HYSTERESIS}"
                                     "（近因半衰期45d，末位置换）")})
        pool.pop(0)
        swaps += 1
    if not swaps and need <= 0:
        decisions.append({"date": today.isoformat(), "action": "hold",
                          "seat": "—",
                          "reason": (f"挑战者最强 {ranked_c[0][1]['score'] if ranked_c else '—'} "
                                     f"未达在任末位 {ranked_m[-1][1]['score'] if ranked_m else '—'} "
                                     f"的 {HYSTERESIS}×，名单维持")})

    for name in demoted:
        challengers[name] = {"code": members.pop(name)["code"]}
    for name, code in promoted:
        members[name] = {"code": code}

    # 全量证据入档（成员与挑战者统一口径）
    for n, m in members.items():
        m["evidence"] = _ev(m["code"], True)
    for n, c in challengers.items():
        c["evidence"] = _ev(c.get("code"), False)

    # 未解决降级清单（第四轮 P2-2）：持久化进 legion.json，重跑后仍可观测；
    # 本轮无失败即清空（降级已恢复 → 早退分支可回到 ok=True）。
    fails = [f"{d.get('seat')}：{d.get('reason')}" for d in degraded.values()]
    state.update({"members": members, "challengers": challengers,
                  "last_review": month, "member_n": MEMBER_N,
                  "degraded": list(degraded.values()),
                  "policy": {"half_life_days": HALF_LIFE,
                             "hysteresis": HYSTERESIS,
                             "evidence_window_days": EVIDENCE_WINDOW}})
    state["reviews"] = (state.get("reviews") or [])[-23:] + decisions
    _save_state(state)

    pm = "、".join(n for n, _ in promoted) or "无"
    dm = "、".join(demoted) or "无"
    summary = f"军团重排[{month}]：晋升 {pm}｜降出 {dm}｜成员 {len(members)}/{MEMBER_N}"
    if fails:
        return SyncMsg(summary, ok=False, error="；".join(fails))
    return SyncMsg(summary, ok=True)


def _probe_sample(name: str) -> tuple[str, str]:
    """从 relay raw 取该席位的一个 (股票代码, 日期) 样本（探码入参）。"""
    if not os.path.exists(relay_raw()):
        return "", ""
    df = pd.read_json(relay_raw(), convert_dates=False)
    df["code"] = df["code"].astype(str).str.zfill(6)
    hit = df[df["partner"] == name]
    if not len(hit):
        return "", ""
    row = hit.iloc[0]
    return row["code"], str(row["day"]).replace("-", "")


def _seed_challengers(exclude: set[str]) -> dict[str, dict]:
    """挑战者池种子：relay raw 同日榜非通道席位（剔除在任），探码入池。"""
    out: dict[str, dict] = {}
    if not os.path.exists(relay_raw()):
        return out
    df = pd.read_json(relay_raw(), convert_dates=False)
    df["code"] = df["code"].astype(str).str.zfill(6)
    z = df[(df["seat"] == "ziyang") & (df["tag"] == "cur")
           & ~df["partner"].apply(lambda n: any(c in n for c in CHANNELS))
           & ~df["partner"].apply(lambda n: any(p in n for p in POLICY_EXCLUDE))]
    known_full = set(KNOWN_FULL.values())
    for name, cnt in z["partner"].value_counts().items():
        if name in exclude or name in known_full:
            continue                       # 在任（短名）或已知盟友（另有短名条目）
        out[name] = {"code": None, "relay_n": int(cnt)}
    return out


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


def daily_tick() -> SyncMsg:
    """daily_sync 挂点：月边界自动评审（当月已评即跳过）；其余日只读。

    评审内部的降级（探码/明细拉取失败）随 SyncMsg 外传，不再被摘要串吞掉。
    """
    r = review()
    return SyncMsg(f"军团tick：{r}", ok=bool(getattr(r, "ok", True)),
                   error=getattr(r, "error", None))


def report() -> str:
    """军团进化现状（成员证据表 + 评审决策留痕）。"""
    st = load_state()
    lines = [f"成员（{len(st.get('members') or {})}/{MEMBER_N}）："]
    for n, m in (st.get("members") or {}).items():
        e = m.get("evidence") or {}
        lines.append(f"  {n}({m.get('code')}) 90日共击{e.get('co_n90', 0)}｜"
                     f"证据分{e.get('score')}｜d1中位{e.get('d1_med')}%｜"
                     f"最近共击{e.get('last_co')}")
    ch = st.get("challengers") or {}
    if ch:
        lines.append(f"挑战者池（{len(ch)}）："
                     + "、".join(sorted(ch)[:6]) + ("…" if len(ch) > 6 else ""))
    deg, _legacy = _effective_degraded(st)   # 未解决降级（旧版状态按迁移口径还原）
    if deg:
        lines.append(f"未解决降级（{len(deg)}）："
                     + "、".join(f"{d.get('seat')}（{d.get('reason')}）"
                                for d in deg))
    for d in (st.get("reviews") or [])[-6:]:
        lines.append(f"  [{d.get('date')}] {d.get('action')} {d.get('seat')} "
                     f"({str(d.get('reason', ''))[:44]})")
    return "\n".join(lines)
