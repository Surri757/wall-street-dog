# -*- coding: utf-8 -*-
"""pytest 全会话的离线隔离——与 tests/test_logic.py 的 __main__ 入口同款。

直接运行 `python tests/test_logic.py` 时，隔离写在它的 __main__ 块里；pytest 不走
__main__，那一层形同虚设。2026-12-01 pytest 就把测试假数据写进了真实目录：
out/archive/pools/zt_20260901.json（假涨停股）与 out/research/vane/turnover/ 11 月
上旬各日（假换手率）。两处隔离改一处时记得同步另一处。

交易日历同理隔离（同日晚补）：test_production_failure_isolation 经
_enrich_today_features → vane.screen._window_days 触达真实拉取，联网并重写了
out/trade_calendar.txt。副本指到临时目录后，哪个测试忘了打桩也写不到真实副本；
_fetch 置空后不再联网——需要日历的测试自己打桩给合成日历。
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest


@pytest.fixture(scope="session", autouse=True)
def _offline_isolation():
    """池本地存档、风向标本地换手库、交易日历副本都指到临时目录；断板日换手补取
    与日历拉取不打网络。个别测试会自己再打补丁，还原时落回这里的桩。"""
    import datasources.calendar as CAL
    import datasources.pools as P
    import vane.config as VC
    import vane.screen as VS

    keep = (P.POOL_ARCHIVE, VC.TURNOVER_DIR, VS.daily_turnover,
            CAL.CALENDAR_FILE, CAL._fetch, CAL._MEMO)
    tmp_pool = tempfile.mkdtemp(prefix="zc_pool_archive_")
    tmp_turn = tempfile.mkdtemp(prefix="zc_vane_turn_")
    tmp_cal = Path(tempfile.mkdtemp(prefix="zc_calendar_")) / "trade_calendar.txt"
    P.POOL_ARCHIVE = tmp_pool
    VC.TURNOVER_DIR = tmp_turn
    VS.daily_turnover = lambda *a, **k: {}
    CAL.CALENDAR_FILE = str(tmp_cal)
    CAL._fetch = lambda: []
    CAL._MEMO = None
    yield
    (P.POOL_ARCHIVE, VC.TURNOVER_DIR, VS.daily_turnover,
     CAL.CALENDAR_FILE, CAL._fetch, CAL._MEMO) = keep
    for d in (tmp_pool, tmp_turn, tmp_cal.parent):
        shutil.rmtree(d, ignore_errors=True)
