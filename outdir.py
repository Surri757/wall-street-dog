# -*- coding: utf-8 -*-
"""输出目录（--out）的统一解析与下发——零依赖叶子模块。

**为什么需要它**：入口层（main.py --out / work.py / backfill.py / calib/cli.py）
把 out_dir 参数化了，但**若干模块仍硬编码 "out"**：

    datasources/pools.py   POOL_ARCHIVE = out/archive/pools
    datasources/calendar.py CALENDAR_FILE = out/trade_calendar.txt
    vane/config.py         DATA_DIR = out/research/vane
    auction/config.py      DATA_DIR / ARCHIVE_DIR
    ziyang/config.py       DATA_DIR / FUSION_DIR / ARCHIVE_DIR
    research_scan.py       KLINES / EVENTS / WINDOW_META
    vane/turnover.py       cache_store.load("out", …)   ← 换手门槛读快照

后果不是风格问题：用 `--out D:\\foo` 运行时，主流程缓存/台账/报告落在 D:\\foo，
但风向标换手门槛读的快照仍来自默认 ./out/cache → 取不到换手 → 候选被
「缺数据」误挡在门槛外；池存档也写进另一棵树，两套池历史互相看不见。

本模块提供两个入口：
  resolve(out_dir) / current() —— 取当前生效的输出目录；
  configure(out_dir)          —— 下发到各硬编码模块（重算它们的路径常量）。

下发用「注册表 + 惰性 import」：各目标模块自己提供 `set_out_dir(out_dir)`，
由 configure() 调用；模块之间不互相 import（无循环依赖）。
"""
from __future__ import annotations

import importlib
import os

DEFAULT_OUT = "out"
ENV_VAR = "WSD_OUT_DIR"     # 环境变量优先于默认值（供定时任务/服务化部署）

_override: str | None = None

# 目标模块 → set_out_dir 函数名（惰性 import，避免与这些模块互相依赖）
_TARGETS = (
    ("datasources.pools", "set_out_dir"),
    ("datasources.calendar", "set_out_dir"),
    ("vane.config", "set_out_dir"),
    ("auction.config", "set_out_dir"),
    ("ziyang.config", "set_out_dir"),
    ("research_scan", "set_out_dir"),
)


def resolve(out_dir: str | None = None) -> str:
    """解析生效的输出目录：显式参数 > 进程内下发 > 环境变量 > 默认 "out"。"""
    if out_dir:
        return out_dir
    if _override:
        return _override
    return os.environ.get(ENV_VAR) or DEFAULT_OUT


def current() -> str:
    """当前生效的输出目录（供运行时动态取路径的调用点使用）。"""
    return resolve(None)


def configure(out_dir: str | None = None) -> str:
    """下发输出目录并重算各硬编码模块的路径常量；返回生效值。

    out_dir=None 时只按环境变量/默认值重新下发（用于测试重置）。
    """
    global _override
    _override = out_dir or None
    eff = current()
    for mod_name, fn_name in _TARGETS:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:                               # noqa: BLE001 模块不可用
            continue
        fn = getattr(mod, fn_name, None)
        if fn is None:
            continue
        try:
            fn(eff)
        except Exception as e:                          # noqa: BLE001 下发失败不阻断
            print(f"  [提示] 输出目录下发到 {mod_name} 失败（{type(e).__name__}: {e}）")
    return eff
