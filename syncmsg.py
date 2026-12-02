# -*- coding: utf-8 -*-
"""旁路模块 daily_sync 的返回值：str 契约不变，附带结构化成败状态。

为什么需要它（2026-12-02 复审#5）：vane/auction 的 daily_sync 用**普通字符串**
传达失败（「风向标：…本次筛选放弃」「竞价采集⚠ …」），而
pipeline.sync_bypass_modules 把任何正常返回都记成 ok:true —— sync_status.json
失真，主报告的失败提示永不出现，读者分不清「采集成功但无数据」与「采集失败」。

按字符串前缀判失败是脆弱的措辞耦合（改一个字就漏判）。状态必须结构化：
SyncMsg 是 str 子类，print / CLI / startswith 等既有消费方行为逐位不变；
生产方在失败时标 ok=False 并给出 error 摘要，消费方（pipeline）读属性判定，
不解析字符串。模块返回普通 str 时消费方按 ok=True 兜底（ziyang 的失败走异常）。
"""
from __future__ import annotations


class SyncMsg(str):
    """带结构化状态的 daily_sync 消息（仍是 str，显示契约不变）。"""

    __slots__ = ("ok", "error")

    def __new__(cls, text: str, ok: bool = True, error: str | None = None):
        obj = super().__new__(cls, text)
        obj.ok = bool(ok)
        obj.error = error
        return obj