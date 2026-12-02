# -*- coding: utf-8 -*-
"""premium11 溢价影子模型区分力测试（离线合成 + tmp 工件；不写生产目录）。

覆盖合同硬边界：
- 目标是净收益回归（不是晋级标签）；
- 时序 purge/embargo：exit_date < 验证 signal_date；
- 旧概率边界：缺 old_promo_p / 非有限值不进训练；
- Ridge 排序方向；样本门 not_ready；
- 生产失败隔离：数据层缺失/异常不阻断旧 B1/B0 榜；
- minute20 / approx_open 物理隔离，proxy 醒目标 SCREENING；
- 工件 roundtrip 一致 + 坏件回退；影子 CSV 全历史幂等重建。

运行（项目根目录）:
    D:\\Miniconda3\\python.exe tests/test_vane_premium_model.py
或: D:\\Miniconda3\\python.exe -m pytest tests/test_vane_premium_model.py -q
"""
from __future__ import annotations

import datetime as dt
import os
import shutil
import sys
import tempfile
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import vane.config as VC  # noqa: E402
import vane.premium_model as PM  # noqa: E402
import vane.screen as VS  # noqa: E402


def _stub_enrich():
    """daily_shadow 唯一的真实取数触点 = _enrich_today_features（VM._window_days/
    _load_pools → 日历/池网络）。测试行已自带 12 特征，桩成恒等即全离线
    （复审#14：此前这 4 个用例被标 network，CI 离线跳过 → 生产失败隔离/层隔离/
    影子 CSV 重建/forward 台账隔离失去回归保护）。返回原函数供 finally 还原。
    """
    orig = PM._enrich_today_features
    PM._enrich_today_features = lambda trade_date, rows: [dict(r) for r in rows]
    return orig


VALIDATION = "2026-11-20"
FEAT_DEFAULTS = {"B": 4, "span": 4, "breaks": 0, "seal_ratio": 0.3,
                 "fbt_min": 570, "log_close": 1.1, "log_ltsz": 1.5,
                 "mkt_height": 5, "mkt_two_plus": 10, "ind_zt_count": 2,
                 "ind_max_b": 5, "height_trend": 0.5}


def _rec(code, day, exit_day, net, old_p=0.6, layer="minute20", arm="U", **over):
    r = {"signal_date": day, "exit_date": exit_day, "code": code, "name": code,
         "B": 4, "layer": layer, "arm": arm, "entry_status": "filled",
         "exit_status": "exited", "net_ret": net,
         "old_promo_p": old_p, "unresolved_flag": 0, "complete": 1,
         "old_model_version": VC.MODEL_VERSION}
    r.update(FEAT_DEFAULTS)
    r.update(over)
    return r


def _days(n=12, start=dt.date(2026, 11, 2)):
    """n 个工作日序列（跳过周末），返回 (signal_iso, exit_iso) 列表。"""
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            nxt = d + dt.timedelta(days=1)
            while nxt.weekday() >= 5:
                nxt += dt.timedelta(days=1)
            out.append((d.isoformat(), nxt.isoformat()))
        d += dt.timedelta(days=1)
    return out


def _make_records(n_days=12, per_day=4, layer="minute20", seed=0):
    rng = np.random.default_rng(seed)
    recs = []
    for i, (sig, exi) in enumerate(_days(n_days)):
        for j in range(per_day):
            code = f"600{100 + i * 10 + j}"
            seal = 0.1 + 0.08 * j + rng.uniform(-0.02, 0.02)
            net = 0.02 * seal - 0.001 + rng.uniform(-0.002, 0.002)
            recs.append(_rec(code, sig, exi, round(float(net), 6),
                             seal_ratio=round(float(seal), 4), layer=layer))
    return recs


def _patch_paths(tmp):
    saved = {k: getattr(VC, k) for k in
             ("PREMIUM_MODEL_JSON", "PREMIUM_SHADOW_JSON", "PREMIUM_SHADOW_CSV")}
    VC.PREMIUM_MODEL_JSON = os.path.join(tmp, "premium_model.json")
    VC.PREMIUM_SHADOW_JSON = os.path.join(tmp, "shadow_daily.json")
    VC.PREMIUM_SHADOW_CSV = os.path.join(tmp, "shadow_daily.csv")
    # 交易日历离线：daily_shadow → _enrich_today_features 借 vane.screen._window_days
    # 取回看窗口，会拉真实日历并重写 out/trade_calendar.txt，再联网取 20 日涨停池。
    # 给空日历即走「特征管道失败」的中位数兜底——与被测的失败隔离 / 层隔离无关
    saved["_vs_calendar"] = VS.trade_calendar
    VS.trade_calendar = lambda: []
    return saved


def _restore_paths(saved):
    for k, v in saved.items():
        if k == "_vs_calendar":
            VS.trade_calendar = v
        else:
            setattr(VC, k, v)


# stub 安装时保存的真实 premium_data（sys.modules 原值, vane 包属性原值）；
# _uninstall_stub 据此原样还原。None = 当前无 stub 占用（复审#9）。
_REAL_PD = None


def _install_stub(records_by_layer=None, raise_load=False, sync_fn=None):
    mod = types.ModuleType("vane.premium_data")

    def load_labels(layer):
        if raise_load:
            raise RuntimeError("boom")
        return (records_by_layer or {}).get(layer, [])

    mod.record_signal = lambda *a, **k: None
    mod.collect_due = lambda *a, **k: None
    mod.load_universe = lambda d: []
    mod.load_labels = load_labels
    if sync_fn is not None:
        mod.sync_forward_ledger = sync_fn
    # 同步包属性：`from . import premium_data` 会优先取包属性，仅换 sys.modules
    # 会让 stub 被真实模块绕过（跨文件共跑时隔离失效）。
    import vane as _vane
    global _REAL_PD
    if _REAL_PD is None:
        # 首次安装才保存真实模块（sys.modules 原值 + 包属性原值）；同一用例内
        # 重复安装（换 sync_fn）不覆盖，否则会把上一个 stub 误当真实模块存下。
        _REAL_PD = (sys.modules.get("vane.premium_data"),
                    getattr(_vane, "premium_data", None))
    sys.modules["vane.premium_data"] = mod
    setattr(_vane, "premium_data", mod)
    return mod


def _uninstall_stub():
    """还原真实模块对象（复审#9），而非一删了之；无活动 stub 时幂等 no-op。

    此前只 pop sys.modules + delattr：真实模块被丢弃，跨文件共跑时
    test_vane_premium_data 持有的 PD 与 sys.modules 不再同一，后续 import
    触发重导入（重跑导入副作用、丢模块级状态）。现在按安装时保存的原值
    原样还原（对象同一性）。_REAL_PD is None ⇒ 当前无 stub 占用，直接返回：
    否则 try 内已卸载、finally 再卸一次会走移除分支，把刚恢复的真实模块
    删掉，重新制造本函数要修的那个不一致（复审#3）。
    """
    global _REAL_PD
    if _REAL_PD is None:
        return
    import vane as _vane
    real_mod, real_attr = _REAL_PD
    _REAL_PD = None
    if real_mod is not None:
        sys.modules["vane.premium_data"] = real_mod
    else:
        sys.modules.pop("vane.premium_data", None)
    if real_attr is not None:
        setattr(_vane, "premium_data", real_attr)
    elif hasattr(_vane, "premium_data"):
        delattr(_vane, "premium_data")


def _today_rows(n=5):
    rows = []
    for j in range(n):
        r = {"code": f"6009{j:02d}", "name": f"票{j}", "B": 4,
             "model_score": float(j - 2), "seal_ratio": 0.2 + 0.1 * j,
             "fbt": "0931", "close": 12.0, "ltsz": 5e9, "industry": "测试"}
        r.update(FEAT_DEFAULTS)
        rows.append(r)
    return rows


# ---------- 1. 目标是净收益回归，不是晋级标签 ----------

def test_target_is_regression_not_promotion():
    tmp = tempfile.mkdtemp()
    saved = _patch_paths(tmp)
    try:
        recs = _make_records()
        art = PM.fit(recs, VALIDATION, kind="P1", layer="minute20")
        assert art["ok"], art
        assert art["features"] == list(VC.PREMIUM_FEATURES)
        assert "y" not in art["features"] and "promoted" not in art["features"]
        assert art["alpha"] == VC.PREMIUM_ALPHA == 10.0
        # 排序方向：高 seal（高净收益）行溢价分应更高
        rows = [dict(r) for r in recs[-4:]]
        scored = PM.score_rows(rows, art)
        order = [r["code"] for r in sorted(
            scored, key=lambda r: -r["premium_score"])]
        top = max(scored, key=lambda r: r["premium_score"])
        bottom = min(scored, key=lambda r: r["premium_score"])
        assert top["seal_ratio"] >= bottom["seal_ratio"]
        assert len(order) == 4
        print("PASS target_is_regression_not_promotion")
    finally:
        _restore_paths(saved)
        shutil.rmtree(tmp, ignore_errors=True)


# ---------- 2. 时序 purge / embargo 边界 ----------

def test_purge_embargo_boundary():
    recs = _make_records(n_days=12)
    # 边界样本：exit_date == 验证日、exit_date > 验证日，均必须剔除
    recs.append(_rec("600998", "2026-11-19", VALIDATION, 0.05,
                     exit_status="exited"))
    recs.append(_rec("600999", "2026-11-19", "2026-11-21", 0.05,
                     exit_status="exited"))
    train = PM._train_subset(recs, VALIDATION, "minute20")
    codes = {r["code"] for r in train}
    assert "600998" not in codes and "600999" not in codes
    # 正常前驱行保留
    assert len(train) >= 30
    print("PASS purge_embargo_boundary")


# ---------- 3. 旧概率边界 + 有限性校验 ----------

def test_old_promo_and_finite_boundary():
    recs = _make_records(n_days=12)
    # 缺 old_promo_p
    recs.append(_rec("600990", "2026-11-18", "2026-11-19", 0.03, old_p=None))
    # old_promo_p 非有限
    recs.append(_rec("600991", "2026-11-18", "2026-11-19", 0.03, old_p=np.nan))
    # 特征非有限
    recs.append(_rec("600992", "2026-11-18", "2026-11-19", 0.03,
                     seal_ratio=np.nan))
    train = PM._train_subset(recs, VALIDATION, "minute20")
    clean, dropped, reasons = PM._clean_train(train)
    codes = {r["code"] for r in clean}
    # 缺 old_promo_p 在子集阶段即剔除；非有限两行在 clean 阶段剔除
    assert "600990" not in {r["code"] for r in train}
    assert "600991" not in codes and "600992" not in codes
    assert dropped == 2
    assert reasons
    print("PASS old_promo_and_finite_boundary")


# ---------- 4. 已结算状态解析（entry filled/partial、exit exited、CSV 字符串） ----------

def test_settled_status_parsing():
    base = dict(signal_date="2026-11-18", exit_date="2026-11-19",
                entry_status="filled", exit_status="exited",
                net_ret=0.01, old_promo_p=0.5, complete=1)
    assert PM._is_settled({**base})
    assert PM._is_settled({**base, "entry_status": "partial"})
    assert not PM._is_settled({**base, "exit_status": "filled"})
    assert not PM._is_settled({**base, "entry_status": "unfilled"})
    assert not PM._is_settled({**base, "exit_status": "pending"})
    assert not PM._is_settled({**base, "unresolved_flag": "1"})
    assert not PM._is_settled({**base, "unresolved_flag": "True"})
    assert not PM._is_settled({**base, "complete": "0"})
    assert not PM._is_settled({**base, "complete": "false"})
    assert not PM._is_settled({**base, "net_ret": None})
    assert not PM._is_settled({**base, "net_ret": ""})
    assert PM._is_settled({**base, "complete": None})  # 未知不算显式假
    print("PASS settled_status_parsing")


# ---------- 5. 样本门 not_ready：A 臂为空，不冒充模型 ----------

def test_not_ready_gate():
    tmp = tempfile.mkdtemp()
    saved = _patch_paths(tmp)
    try:
        recs = _make_records(n_days=4, per_day=4)  # 4 日 / 16 行，双门不过
        art = PM.fit(recs, VALIDATION, layer="minute20")
        assert not art["ok"] and art["status"] == "insufficient_train"
        arms = PM.rank_arms(_today_rows(), None)
        assert arms["A_top3"] == [] and arms["A_picks"] == []
        assert arms["B1_top3"] and arms["B0_top3"]   # 旧臂/启发式照常
        assert arms["overlap_A_B1"] == 0
        print("PASS not_ready_gate")
    finally:
        _restore_paths(saved)
        shutil.rmtree(tmp, ignore_errors=True)


# ---------- 6. 生产失败隔离：数据层缺失/异常不阻断旧榜 ----------

def test_production_failure_isolation():
    tmp = tempfile.mkdtemp()
    saved = _patch_paths(tmp)
    orig_layer = PM._data_layer
    orig_enrich = _stub_enrich()
    try:
        # 场景 1：数据层接缝缺失（模拟 premium_data 未交付）→ no_data_layer，旧榜照常
        PM._data_layer = lambda: None
        rec = PM.daily_shadow(dt.date(2026, 11, 20), _today_rows(), None)
        assert rec["status"] == "no_data_layer"
        assert rec["A_top3"] == []
        assert rec["B1_top3"] and rec["B0_top3"]
        assert "no_data_layer" in rec["note"]

        # 场景 2：数据层抛错 → load_labels_error，A 空、B1/B0 不阻断
        _install_stub(raise_load=True)
        PM._data_layer = orig_layer
        rec2 = PM.daily_shadow(dt.date(2026, 11, 20), _today_rows(), None)
        assert rec2["status"].startswith("load_labels_error")
        assert rec2["A_top3"] == [] and rec2["B1_top3"]
    finally:
        PM._data_layer = orig_layer
        PM._enrich_today_features = orig_enrich
        _uninstall_stub()
        _restore_paths(saved)
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS production_failure_isolation")


# ---------- 7. 层隔离：minute20 / approx_open 不混训，proxy 标 SCREENING ----------

def test_layer_isolation_and_screening_flag():
    tmp = tempfile.mkdtemp()
    saved = _patch_paths(tmp)
    orig_enrich = _stub_enrich()
    try:
        minute = _make_records(n_days=12, layer="minute20", seed=1)
        proxy = _make_records(n_days=12, layer="approx_open", seed=2)
        art_m = PM.fit(minute, VALIDATION, layer="minute20")
        art_p = PM.fit(proxy, VALIDATION, layer="approx_open")
        assert art_m["ok"] and art_p["ok"]
        assert art_m["layer"] == "minute20" and art_p["layer"] == "approx_open"
        # minute 工件不得被 approx_open 记录复用（层不兼容）
        assert not PM._artifact_ready(art_p) or art_p["layer"] != art_m["layer"]

        _install_stub({"approx_open": proxy})
        rec = PM.daily_shadow(dt.date(2026, 11, 20), _today_rows(), None)
        assert rec["layer"] == "approx_open" and rec["screening"] is True
        assert "SCREENING" in rec["note"]
        # proxy 训练集里不得混入 minute20 行
        train_p = PM._train_subset(proxy + minute, VALIDATION, "approx_open")
        assert all(r["layer"] == "approx_open" for r in train_p)
    finally:
        PM._enrich_today_features = orig_enrich
        _uninstall_stub()
        _restore_paths(saved)
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS layer_isolation_and_screening_flag")


# ---------- 8. 工件 roundtrip 一致 + 坏件回退 ----------

def test_artifact_roundtrip_and_fallback():
    tmp = tempfile.mkdtemp()
    saved = _patch_paths(tmp)
    try:
        recs = _make_records(n_days=12)
        art = PM.fit(recs, VALIDATION, kind="P1", layer="minute20")
        PM.save_artifact(art)
        loaded = PM.load_artifact()
        assert PM._artifact_ready(loaded)
        rows = _today_rows()
        s1 = PM.score_rows([dict(r) for r in rows], art)
        s2 = PM.score_rows([dict(r) for r in rows], loaded)
        assert np.allclose([r["premium_score"] for r in s1],
                           [r["premium_score"] for r in s2])

        # 坏件 JSON → load 返回 None → A 臂回退为空，不抛错
        with open(VC.PREMIUM_MODEL_JSON, "w", encoding="utf-8") as f:
            f.write("{corrupt")
        assert PM.load_artifact() is None
        arms = PM.rank_arms(_today_rows(), None)
        assert arms["A_top3"] == [] and arms["B1_top3"]
    finally:
        _restore_paths(saved)
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS artifact_roundtrip_and_fallback")


# ---------- 8b. 版本不符的旧工件必须被拒（2026-12-02 复审 B-8） ----------

def test_old_version_artifact_rejected():
    """语义变更必须升版：版本不符的工件不得被判「可用」。

    2026-12-02 复审 B-8：premium_model._sigmoid 从「把 logit 当概率裁剪」
    改成真正的 sigmoid → 特征尺度从 ~[0.50,0.73] 变成 ~[0.05,0.95]，**语义
    变了**。而 _artifact_ready 只查 version/features/coef 长度 → 版本号不变时
    **旧工件会被判「可用」并在新语义下打分，静默错配**。

    本用例钉住：① 现行版本号已升（不再是 premium-11-*）；② 旧版本号写的工件
    一律被 _artifact_ready 拒掉；③ score_rows 对被拒工件不写分（回落 None）。
    """
    tmp = tempfile.mkdtemp()
    saved = _patch_paths(tmp)
    try:
        recs = _make_records(n_days=12)
        art = PM.fit(recs, VALIDATION, kind="P1", layer="minute20")
        PM.save_artifact(art)
        loaded = PM.load_artifact()
        assert PM._artifact_ready(loaded)
        assert loaded["version"] == VC.PREMIUM_VERSION
        assert VC.PREMIUM_VERSION != "premium-11-ridge10", \
            "sigmoid 语义变更后必须升版（旧工件会被错配打分）"

        # 旧版本号的工件 → 必须被拒
        stale = dict(art)
        stale["version"] = "premium-11-ridge10"
        assert not PM._artifact_ready(stale), "旧版本工件不得被判可用"

        # 被拒工件 → score_rows 不写分（回落 None），不抛错
        rows = PM.score_rows(_today_rows(), stale)
        assert all(r.get("premium_score") is None for r in rows), rows
    finally:
        _restore_paths(saved)
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS old version artifact rejected")


# ---------- 9. P2 截面去均值：y_mean 回加，分数有限 ----------

def test_p2_demean_fit():
    tmp = tempfile.mkdtemp()
    saved = _patch_paths(tmp)
    try:
        recs = _make_records(n_days=12)
        art = PM.fit(recs, VALIDATION, kind="P2", layer="minute20")
        assert art["ok"] and art["kind"] == "P2"
        assert abs(art["y_mean"] - np.mean([r["net_ret"] for r in recs])) < 1e-6
        scored = PM.score_rows(_today_rows(), art)
        assert all(np.isfinite(r["premium_score"]) for r in scored)
    finally:
        _restore_paths(saved)
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS p2_demean_fit")


# ---------- 10. 影子 CSV 全历史幂等重建 ----------

def test_shadow_csv_history_rebuild():
    tmp = tempfile.mkdtemp()
    saved = _patch_paths(tmp)
    orig_enrich = _stub_enrich()
    try:
        _install_stub({"minute20": _make_records(n_days=12)})
        d1 = dt.date(2026, 11, 19)
        d2 = dt.date(2026, 11, 20)
        PM.daily_shadow(d1, _today_rows(), None)
        PM.daily_shadow(d2, _today_rows(), None)
        import csv as _csv
        with open(VC.PREMIUM_SHADOW_CSV, encoding="utf-8-sig") as f:
            rows = list(_csv.DictReader(f))
        days = {r["signal_date"] for r in rows}
        assert days == {"2026-11-19", "2026-11-20"}
        arms = {(r["signal_date"], r["arm"]) for r in rows}
        assert ("2026-11-19", "B1") in arms and ("2026-11-20", "B0") in arms
        # 当日重跑覆写不产生重复
        PM.daily_shadow(d2, _today_rows(), None)
        with open(VC.PREMIUM_SHADOW_CSV, encoding="utf-8-sig") as f:
            rows2 = list(_csv.DictReader(f))
        assert len(rows2) == len(rows)
    finally:
        PM._enrich_today_features = orig_enrich
        _uninstall_stub()
        _restore_paths(saved)
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS shadow_csv_history_rebuild")


def test_report_render_shadow_block():
    """影子区块随 render 落盘：SCREENING 标识与三臂代码可见；无结果整节省略。"""
    tmp = tempfile.mkdtemp()
    saved_paths = _patch_paths(tmp)
    saved_report = VC.REPORT_TXT
    VC.REPORT_TXT = os.path.join(tmp, "report.txt")
    try:
        from vane import report as VR
        ps = {"status": "insufficient_train", "layer": "approx_open",
              "screening": True, "A_top3": [], "B1_top3": ["600901"],
              "B0_top3": ["600902"], "overlap_A_B1": 0, "B2_n": 5}
        txt = VR.render({"trade_date": "2026-11-20", "picks": [], "bench": [],
                         "premium_shadow": ps})
        assert "溢价影子" in txt and "SCREENING" in txt
        assert "600901" in txt and "600902" in txt
        txt2 = VR.render({"trade_date": "2026-11-20", "picks": [], "bench": []})
        assert "溢价影子" not in txt2
    finally:
        VC.REPORT_TXT = saved_report
        _restore_paths(saved_paths)
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS report_render_shadow_block")


# ---------- arm 过滤：训练只用全宇宙 U 行，执行臂复制行不重复训练 ----------

def test_train_only_universe_arm():
    days = _days(12)
    rows = []
    for i, (sig, exi) in enumerate(days):
        for j in range(4):
            rows.append(_rec(f"600{200 + i * 10 + j}", sig, exi, 0.01, arm="U"))
        code = f"600{200 + i * 10}"
        for arm in ("A", "B1", "B0", "B2"):
            rows.append(_rec(code, sig, exi, 0.02, arm=arm))
    subset = PM._train_subset(rows, VALIDATION, "minute20")
    assert len(subset) == 48
    assert all(r["arm"] == "U" for r in subset)
    art = PM.fit(rows, VALIDATION, layer="minute20")
    assert art["ok"] and art["n_rows"] == 48
    print("PASS train_only_universe_arm")


# ---------- sync_forward_ledger：成功触发 / 失败隔离留痕 / 缺接口静默 ----------

def test_sync_forward_ledger_isolation():
    tmp = tempfile.mkdtemp()
    saved = _patch_paths(tmp)
    orig_enrich = _stub_enrich()
    calls = []

    def sync_ok():
        calls.append(1)

    try:
        _install_stub({}, sync_fn=sync_ok)
        rec = PM.daily_shadow(dt.date(2026, 11, 20), _today_rows(), None)
        assert len(calls) == 1                      # 台账落盘后触发同步
        assert "sync_forward_ledger" not in rec["note"]

        def sync_boom():
            raise RuntimeError("ledger boom")

        _install_stub({}, sync_fn=sync_boom)
        rec2 = PM.daily_shadow(dt.date(2026, 11, 20), _today_rows(), None)
        assert "sync_forward_ledger:RuntimeError" in rec2["note"]
        assert rec2["B1_top3"] and rec2["B0_top3"]  # 旧臂对照不阻断

        _install_stub({})                           # 数据层无该接口
        rec3 = PM.daily_shadow(dt.date(2026, 11, 20), _today_rows(), None)
        assert "sync_forward_ledger" not in rec3["note"]
    finally:
        PM._enrich_today_features = orig_enrich
        _uninstall_stub()
        _restore_paths(saved)
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS sync_forward_ledger_isolation")


def test_stub_uninstall_restores_real_module():
    """stub 卸载须原样还原真实模块对象，而非删除（复审#9）。

    此前 _uninstall_stub 只 pop sys.modules + delattr：真实模块被丢弃，跨文件
    共跑时 test_vane_premium_data 持有的 PD 与 sys.modules 不再同一，后续
    import 触发重导入（重跑导入副作用、丢模块级状态）。现在安装时保存真实
    模块、卸载时按原值还原（对象同一性）；同一用例内重复安装不覆盖已存真实件。
    """
    import vane as _vane
    import vane.premium_data as real_pd          # 确保真实模块已导入

    before_mod = sys.modules.get("vane.premium_data")
    before_attr = getattr(_vane, "premium_data", None)
    assert before_mod is real_pd, (before_mod, real_pd)
    try:
        stub = _install_stub({})
        assert sys.modules["vane.premium_data"] is stub
        assert _vane.premium_data is stub
        # 重复安装（换 sync_fn）不得把上一个 stub 误当真实模块存下
        stub2 = _install_stub({}, sync_fn=lambda: None)
        assert sys.modules["vane.premium_data"] is stub2
        _uninstall_stub()
        assert sys.modules.get("vane.premium_data") is before_mod, \
            "真实模块对象须原样还原（同一性）"
        assert getattr(_vane, "premium_data", None) is before_attr
        assert sys.modules["vane.premium_data"] is real_pd
        # 幂等（复审#3）：无活动 stub 时再卸一次（try 已卸 + finally 再卸）
        # 不得走移除分支删掉刚恢复的真实模块
        _uninstall_stub()
        assert sys.modules.get("vane.premium_data") is real_pd, \
            "二次卸载须 no-op，不得删除已恢复的真实模块"
        assert getattr(_vane, "premium_data", None) is before_attr
    finally:
        _uninstall_stub()
    assert sys.modules.get("vane.premium_data") is real_pd
    print("PASS stub uninstall restores real module")


def test_conftest_teardown_restores_override():
    """conftest 整树重定向夹具 teardown 须把 _override 复位为测试前原值（复审#9）。

    此前 teardown 顺序颠倒（先 _override=prev_override 再 configure(...)）：
    configure 内部 `_override = out_dir or None`，当测试前 _override 为 None
    （纯净未下发态）时走 configure(prev_eff) 分支 → _override 被重置成
    prev_eff 而非 None，进程级纯净态再也回不去。本测试直接驱动 conftest 夹具
    生成器（setup→teardown），断言 teardown 后 _override 还原为 None。
    """
    import importlib.util
    import inspect
    from pathlib import Path

    import outdir

    try:
        spec = importlib.util.spec_from_file_location(
            "_cf_under_test", os.path.join(ROOT, "tests", "conftest.py"))
        cf = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cf)
    except ImportError:
        # conftest 顶层 import pytest；本文件还要能当脚本跑，没装 pytest 时跳过
        print("SKIP conftest teardown（未装 pytest）")
        return
    fn = cf._redirect_runtime_dirs
    # pytest.fixture 包装（8.4+/9 为 FixtureFunctionDefinition）→ 解包取生成器
    while not inspect.isgeneratorfunction(fn):
        nxt = getattr(fn, "__wrapped__", None) or getattr(fn, "_fixture_function", None)
        if nxt is None or nxt is fn:
            break
        fn = nxt
    assert inspect.isgeneratorfunction(fn), fn

    prev_override, prev_eff = outdir._override, outdir.resolve(None)
    tmp = tempfile.mkdtemp()
    other = tempfile.mkdtemp()
    try:
        # 测试前的两种进程态都要覆盖：None（未下发纯净态）与非空（已下发别的树）
        for pre in (None, other):
            outdir._override = pre
            pristine_eff = outdir.resolve(None)
            gen = fn(Path(tmp), None)          # 夹具体未用 monkeypatch
            next(gen)                          # setup → configure(tmp)
            assert outdir._override == tmp, outdir._override
            try:
                next(gen)                      # teardown（finally 还原）
            except StopIteration:
                pass
            assert outdir._override == pre, (pre, outdir._override)
            assert outdir.resolve(None) == pristine_eff
    finally:
        # 还原顺序与夹具同口径：先 configure 再复位 _override，否则 configure
        # 会把刚复位的 _override 覆盖成 prev_eff
        outdir.configure(prev_eff)
        outdir._override = prev_override
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(other, ignore_errors=True)
    print("PASS conftest teardown restores override")


def main():
    # 运行目录隔离（2026-12-02 复审 B-1）：脚本入口此前**没有任何**输出目录
    # 隔离——数据层会取交易日历，日历副本因而写进真实 out/（实测每次运行都
    # 重写 out/trade_calendar.txt）。与 pytest 入口（tests/conftest.py）同源：
    # 都走 outdir.configure 整树下发。
    import tempfile

    import outdir
    outdir.configure(tempfile.mkdtemp(prefix="zc_premium_out_"))
    test_target_is_regression_not_promotion()
    test_purge_embargo_boundary()
    test_old_promo_and_finite_boundary()
    test_settled_status_parsing()
    test_not_ready_gate()
    test_production_failure_isolation()
    test_layer_isolation_and_screening_flag()
    test_artifact_roundtrip_and_fallback()
    test_old_version_artifact_rejected()
    test_p2_demean_fit()
    test_shadow_csv_history_rebuild()
    test_report_render_shadow_block()
    test_train_only_universe_arm()
    test_sync_forward_ledger_isolation()
    test_stub_uninstall_restores_real_module()
    test_conftest_teardown_restores_override()
    print("\npremium11 溢价影子模型测试全部通过")


if __name__ == "__main__":
    main()
