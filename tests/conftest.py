# -*- coding: utf-8 -*-
"""pytest 全局钩子：网络用例的隔离开关 + 运行目录隔离。

这个项目的测试绝大多数是离线合成数据，但有一小撮会真的访问东财/新浪
（vane 的断板日换手补取、premium 影子模型的数据层）。它们离线时不会断言失败，
只是每条 6 秒超时 × 多源重取——CI 上白白拖掉几分钟，网络半通时还会挂住。
设 WSD_OFFLINE=1 即跳过这些标了 network 的用例（.github/workflows/ci.yml 就这么跑）；
本机要跑全量就别设它。

标记由 tests/*.py 里的 _network 装饰器挂上，而不是直接写 @pytest.mark.network：
那两个测试文件还要能当脚本直接跑（python tests/test_logic.py），顶层 import
pytest 会让没装 pytest 的环境直接 ImportError。

运行目录隔离（_redirect_runtime_dirs，2026-12-02 复审 B-1）见该夹具 docstring。
"""
from __future__ import annotations

import os

import pytest

SKIP_REASON = "WSD_OFFLINE=1：该用例需要外网（东财/新浪/akshare/baostock），离线/CI 跳过"


def pytest_collection_modifyitems(config, items):
    """WSD_OFFLINE=1 时把 network 用例标记为 skip（默认什么都不做）。"""
    if not os.environ.get("WSD_OFFLINE"):
        return
    skip = pytest.mark.skip(reason=SKIP_REASON)
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _redirect_runtime_dirs(tmp_path, monkeypatch):
    """测试不得写真实运行目录：整个输出树重定向到 tmp_path（2026-12-02 复审 B-1）。

    背景（此前两轮漏改，第三次才补齐）：

    ① 换手库（2026-12-01）：多个用例经 vane.screen.build_rows / scan →
       turnover.record() 把**假换手率**（500.0 等）写进真实运行目录 ——
       真实复盘会读到假换手（如 600004 某日 500%）。out/ 是 gitignore 的运行时
       目录，但里面 600001~600008 / 300006 的行可判定 100% 是测试产物。

    ② 池存档（2026-12-02）：此前**只重定向了 TURNOVER_DIR**，POOL_ARCHIVE 没
       管——脚本入口（python tests/test_logic.py）两者都重定向，pytest 入口只
       重定向一个 → 两种入口隔离强度不一致。池存档是「**只增不减**」的长期资产
       （out/archive/pools）：被测试写入一次的部分池会被后续生产运行合并进正式
       结果，**不可回退**。

    ③ 台账与状态文件（2026-12-02 复审 B-1，**P0**）：夹具此前**只**改了
       TURNOVER_DIR 与 POOL_ARCHIVE，漏了 vane 的**台账**（VC.LEDGER_CSV）、
       状态文件（VC.LAST_SCAN_JSON）、报告（VC.REPORT_TXT）、模型/影子工件
       （VC.MODEL_* / VC.PREMIUM_*）、竞价台账（AC.LEDGER_DIR / AC.MINUTE_DIR）
       与紫阳的全部落盘（ZC.LEDGER_CSV / PROFILE_JSON / SEAT_TRADES_CSV /
       BARS_CACHE_PKL / FUSION_DIR / ARCHIVE_DIR …），以及交易日历副本
       （CAL.CALENDAR_FILE——实测每次 pytest 都会重写 out/trade_calendar.txt）。
       后果：新用例 `VL.register(...)` 把一行**合成数据**（"600001"/"甲一"）
       写进真实台账 out/research/vane/ledger.csv → vane/ledger.verify() 会在
       T+1 拿真实行情核验这条假行 → 写 promoted=Y/N → **永久污染「累计晋级率」
       观测指标**（该指标在主报告渲染）。而 vane/screen.py 的纪律是「台账一经
       写入不得改写」→ 这不只是脏数据，还会让不可改写的台账带上一条永远无法
       纠正的假记录。

    本夹具改为**整树重定向**：走 outdir.configure(tmp_path) 一处下发，覆盖
    outdir._TARGETS 里的全部模块（池存档 / 日历副本 / vane / auction / ziyang /
    research_scan）+ 由 vane.config、ziyang.config 派生的工件目录
    （vane/premium_data 的 premium11 训练数据、ziyang/fusion|legion|scorer|
    themed|profile 的融合/军团/题材/画像落盘——它们现在都从 config 运行时取
    路径，见复审 B-4）。

    隔离强度与入口一致：脚本入口在 __main__ 里自行重定向（见 tests/test_logic.py
    末尾），两处保持一致。

    还原：teardown 时把输出目录下发回测试前的生效值（outdir.configure(prev)），
    避免本夹具把进程级状态永久改成临时目录。
    """
    import outdir

    prev_override = outdir._override          # 进程内下发值（None = 未下发）
    prev_eff = outdir.resolve(None)            # 测试前生效的输出目录
    outdir.configure(str(tmp_path))
    try:
        yield
    finally:
        # 还原顺序（复审#9）：先 configure(prev_eff) 把各目标模块路径下发回
        # 测试前的生效目录，**再**把 _override 复位为测试前的原值。此前顺序
        # 颠倒（先 _override=prev_override 再 configure(...)）：configure 内部
        # 会 `_override = out_dir or None`，当 prev_override 为 None 时走
        # configure(prev_eff) 分支 → _override 被重置成 prev_eff 而非 None，
        # 进程级「未下发」纯净态再也回不去（后续 resolve 语义被永久改写）。
        outdir.configure(prev_eff)
        outdir._override = prev_override
