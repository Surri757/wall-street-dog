# -*- coding: utf-8 -*-
"""交易日历落盘校验（2026-12-01）：截断 / 残缺的拉取结果不得覆盖好的本地副本。

背景：trade_calendar() 此前只要接口返回非空就落盘。哪天接口返回半截日历，好副本
就被覆盖，之后窗口滚动、周末回声判断全错，而且不自愈——副本越短，下次越容易
通过。现在落盘前先与副本比较：末日更早、或天数少超过容差，按拉取失败处理。

全部离线：_fetch 打桩、CALENDAR_FILE 指到临时目录。运行（项目根目录）：
    D:\\Miniconda3\\python.exe tests/test_calendar_guard.py
或：D:\\Miniconda3\\python.exe -m pytest tests/test_calendar_guard.py -q
"""
from __future__ import annotations

import datetime as dt
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import datasources.calendar as CAL  # noqa: E402

END = dt.date(2026, 12, 31)


def _run(days: int, end: dt.date = END) -> list[dt.date]:
    """以 end 为末日、往前数 days 个日历日（升序），形状与真实副本一致。"""
    return [end - dt.timedelta(days=i) for i in range(days)][::-1]


class _Harness:
    """临时副本 + _fetch / memo 打桩；close() 还原并清理。"""

    def __init__(self, fetched):
        self._td = tempfile.mkdtemp(prefix="zc_cal_guard_")
        self._saved = (CAL._fetch, CAL._MEMO, CAL._MEMO_DAY, CAL.CALENDAR_FILE)
        self._fetched = fetched
        self.calls = 0
        CAL.CALENDAR_FILE = str(Path(self._td) / "trade_calendar.txt")
        CAL._MEMO = None

        def _fetch():
            self.calls += 1
            out = self._fetched
            return list(out() if callable(out) else out)

        CAL._fetch = _fetch

    def seed(self, cal: list[dt.date]) -> None:
        """预先放一份「好副本」。"""
        Path(CAL.CALENDAR_FILE).write_text(
            "\n".join(f"{d:%Y-%m-%d}" for d in cal), encoding="utf-8")

    def on_disk(self) -> list[dt.date]:
        return CAL._load_copy()

    def close(self) -> None:
        (CAL._fetch, CAL._MEMO, CAL._MEMO_DAY, CAL.CALENDAR_FILE) = self._saved
        shutil.rmtree(self._td, ignore_errors=True)


def test_cut_tail_keeps_local_copy():
    """丢了未来的交易日（末日更早、天数不变）：不覆盖，返回副本，且不进 memo。"""
    good = _run(400)
    cut = _run(400, dt.date(2026, 11, 30))         # 同样 400 天，却止于一个月前
    h = _Harness(cut)
    try:
        h.seed(good)
        assert CAL.trade_calendar() == good        # 用副本，不用半截货
        assert h.on_disk() == good                 # 副本原样
        assert CAL.trade_calendar() == good
        assert h.calls == 2                        # 没进 memo：下次调用仍会重拉，网络恢复即自愈
    finally:
        h.close()


def test_cut_length_keeps_local_copy():
    """中间被挖掉一大段（末日不变、天数骤减）：同样按截断处理。"""
    good = _run(400)
    holed = good[:150] + good[300:]               # 250 天，末日相同
    h = _Harness(holed)
    try:
        h.seed(good)
        assert CAL.trade_calendar() == good
        assert h.on_disk() == good
    finally:
        h.close()


def test_small_revision_is_accepted():
    """交易所修订节假日只会动一两天：容差内的变短照常落盘，不会被卡死。"""
    good = _run(400)
    revised = good[:200] + good[203:]              # 少 3 天，末日相同
    h = _Harness(revised)
    try:
        h.seed(good)
        assert CAL.trade_calendar() == revised
        assert h.on_disk() == revised
    finally:
        h.close()


def test_longer_and_equal_are_accepted():
    """正常更新（变长、末日不变或更晚）照常落盘并进 memo。"""
    good = _run(400)
    longer = _run(430, dt.date(2027, 1, 30))
    h = _Harness(longer)
    try:
        h.seed(good)
        assert CAL.trade_calendar() == longer
        assert h.on_disk() == longer
        h._fetched = longer                        # 第二天再拉到同样结果
        CAL._MEMO = None
        assert CAL.trade_calendar() == longer and h.on_disk() == longer
    finally:
        h.close()


def test_first_copy_has_no_reference():
    """首次运行没有副本可比：非空即落盘（无从判断截断）。"""
    first = _run(30)
    h = _Harness(first)
    try:
        assert CAL.trade_calendar() == first
        assert h.on_disk() == first
    finally:
        h.close()


def test_failed_fetch_falls_back():
    """拉取失败（空）仍回退副本——原有行为不变。"""
    good = _run(400)
    h = _Harness([])
    try:
        h.seed(good)
        assert CAL.trade_calendar() == good
        assert h.on_disk() == good
    finally:
        h.close()


if __name__ == "__main__":
    test_cut_tail_keeps_local_copy()
    test_cut_length_keeps_local_copy()
    test_small_revision_is_accepted()
    test_longer_and_equal_are_accepted()
    test_first_copy_has_no_reference()
    test_failed_fetch_falls_back()
    print("交易日历落盘校验测试全部通过")
