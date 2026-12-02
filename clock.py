# -*- coding: utf-8 -*-
"""全项目时钟（北京时间）与时段守卫——零依赖叶子模块。

**为什么需要它**：主工程此前有 5 处守卫用裸 `dt.datetime.now()`（宿主机本地钟），
ziyang 侧早已改用 `now_cn()`，但主工程原样保留 → 宿主机非北京时区（如 UTC 服务器）
时，15:05 / 19:30 一类守卫**整体平移 8 小时**：

    北京时间 07:05  主工程判「今天已收盘」（实际未开盘）
    北京时间 10:00  主工程盘中保护**不触发**（应为触发）→ 盘中快照被当收盘
                    数据落盘，正是该守卫存在的目的（防 T-1 污染）
    北京时间 15:05  主工程仍判「未收盘」（实际已收盘）

只有 19:30（收盘缓冲后）两者才一致。本模块把北京时间钟提升为**根级公共叶子**：
主工程与 ziyang 都走它。ziyang 不 import 主 `config`（模块隔离是刻意的设计），
但 `clock` 是零依赖叶子模块，与 ziyang 早已 import 的 `fstore` 同级，不破坏隔离。

时区数据缺失（缺 tzdata 的 Windows 环境）时退回本地钟——行为同旧版，不静默
假装是北京时间：调用方拿到的仍是「本机钟」，但不会崩。
"""
from __future__ import annotations

import datetime as dt

# ---- 时段常量（单一事实源；config.py 与 ziyang/config.py 均从此转出） ----
AFTER_CLOSE_BUFFER_MINUTES = 5   # 收盘后 N 分钟起，当天行情视为已收盘可用
INTRADAY_GUARD_START = (9, 15)    # 盘中保护起点（实时快照已是今日盘中数据）
LHB_PUBLISH_TIME = (19, 30)       # 龙虎榜当日明细发布时刻（ziyang 核验用）

CN_TZ_NAME = "Asia/Shanghai"


def cn_tz():
    """北京时间 tzinfo；zoneinfo/tzdata 不可用时返回 None（调用方退回本地钟）。"""
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(CN_TZ_NAME)
    except Exception:                                   # noqa: BLE001 无 tz 数据
        return None


def now_cn() -> dt.datetime:
    """北京时间（naive）：全部盘中/发布守卫统一用此钟。

    此前主工程 5 处用裸 dt.datetime.now()——宿主机非北京时区（如 UTC 服务器）
    时守卫整体平移，会造成「盘中快照被当收盘数据落盘」「收盘缓冲提前触发」
    这类守卫本要防的事故。zoneinfo 不可用时退回本地钟（行为同旧版）。
    """
    tz = cn_tz()
    if tz is None:
        return dt.datetime.now()
    return dt.datetime.now(tz).replace(tzinfo=None)


def cn_today() -> dt.date:
    """北京时间的今天（不是宿主机本地日）。"""
    return now_cn().date()


def after_close_time(buffer_minutes: int | None = None) -> dt.time:
    """收盘确认时刻（15:00 + 缓冲分钟）。"""
    mins = AFTER_CLOSE_BUFFER_MINUTES if buffer_minutes is None else buffer_minutes
    return dt.time(15, mins)


def is_after_close(now: dt.datetime | None = None,
                   buffer_minutes: int | None = None) -> bool:
    """当前是否已过收盘确认时刻（可注入 now 便于测试）。"""
    now = now_cn() if now is None else now
    return now.time() >= after_close_time(buffer_minutes)


def in_intraday_window(now: dt.datetime | None = None,
                       start: tuple[int, int] | None = None,
                       buffer_minutes: int | None = None) -> bool:
    """是否处于「盘中保护」时段（默认 09:15 ~ 收盘确认时刻）。

    可注入 now 便于测试（不依赖真实时区/真实时刻）。
    """
    now = now_cn() if now is None else now
    st = INTRADAY_GUARD_START if start is None else start
    return dt.time(*st) <= now.time() < after_close_time(buffer_minutes)
