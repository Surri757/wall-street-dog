# -*- coding: utf-8 -*-
"""滚动缓存：每个交易日一组缓存文件，只保留最近 N 个交易日（默认 3 天）。

目录结构（v28 起按部件分文件）:
    out/cache/20260818.pkl        当日元数据 + 结果（results/skipped/cands/ctx）
    out/cache/20260818.spot.pkl   当日全市场快照（5000 行）
    out/cache/20260818.bars.pkl   当日日K缓存

分文件的原因（2026-12-02）：此前整包一个 pkl，导致
  - save_result = load(整包) → update → 重写整包：**只改结果也要把 5000 行
    快照 + 全部日K 重写一遍**；
  - 同一次运行内同一文件被读 2~3 次（pipeline 加载当日 + 加载前日 + save 内部
    再加载 + 报告再加载），每次都是整包反序列化；
  - ledger.tracking_sections 每次报告建**两个** _SpotBook → 同一份缓存被
    反序列化两遍。
分文件后各写各的、读侧按部件 memo（进程内），读写放大消失。

旧版单文件缓存（cache_spot.pkl / cache_result.pkl，仅 2026-08 首两周存在）
如有残留由 prune 清理——其结构与现行不兼容，不做迁移。

规则:
- 同一天内重复运行直接复用，不重复拉取；
- 周末等非交易日窗口悬停，已有数据保留、不会失效；
- 新交易日到来后窗口向前滚动，窗口外的旧日期自动清除；
- **CACHE_VERSION 变更即整体作废旧缓存**：本版结构变更已升到 v29，
  旧件按未缓存处理（重新拉取），不做格式迁移。

代际一致性（v29，2026-12-02 复审#1）：分片与主文件不是同一次原子写——
两次写之间进程退出/第二次写失败时，「新主文件 + 旧分片」会被 load 合并、
被 cache_is_valid 放行 ⇒ 旧行情/旧日K 被静默当成新缓存复用。现在：
  - 每次写分片生成唯一代际号 gen，**先写分片、后写主文件**（主文件=提交点）；
  - 主文件携带 manifest（spot_gen / bars_gen），读端只认领代际号匹配的分片；
  - 主文件缺失 = 该日写入从未提交 → 孤儿分片一律按未缓存处理。
"""
from __future__ import annotations

import datetime as dt
import os
import pickle
import re
import time
import uuid
from typing import Optional

import clock
import fstore

CACHE_SUBDIR = "cache"
LEGACY_FILES = ("cache_spot.pkl", "cache_result.pkl")
CACHE_VERSION = 29  # 缓存结构版本：指标/字段变化时 +1（v29: 分片代际号 gen/manifest，见 save_spot）

# 缓存文件名形态：<YYYYMMDD>.pkl / <YYYYMMDD>.spot.pkl / <YYYYMMDD>.bars.pkl
_DATE_FILE_RE = re.compile(r"^(\d{8})(\.(?:spot|bars))?\.pkl$")

# 原子写残留的临时名：<目标>.<pid>.<hex>.tmp.<ext>（fstore._tmp_of，2026-12-02
# 起后缀唯一化）。进程被强杀时 tmp 留在盘上——它既不匹配 _DATE_FILE_RE（滚动
# 清理识别不到），也不该被当成缓存文件。prune 单独回收（复审 B-10）。
_TMP_FILE_RE = re.compile(
    r"^\d{8}(\.(?:spot|bars))?\.\d+\.[0-9a-f]{8}\.tmp\.\w+$")

# 读侧进程内 memo：(out_dir, date) → {"main":…, "spot":…, "bars":…}。
# 各部件只反序列化一次；写侧同步更新对应部件（写后立即读到新值）。
_MEMO: dict[tuple[str, dt.date], dict] = {}
_MEMO_MAX = 8          # 最多缓存 8 个 (out_dir, date) 组合（FIFO 淘汰，控内存）


def file_path(out_dir: str, date: dt.date) -> str:
    """元数据 + 结果文件（<date>.pkl）。"""
    return os.path.join(out_dir, CACHE_SUBDIR, f"{date:%Y%m%d}.pkl")


def spot_path(out_dir: str, date: dt.date) -> str:
    """快照分文件（<date>.spot.pkl）。"""
    return os.path.join(out_dir, CACHE_SUBDIR, f"{date:%Y%m%d}.spot.pkl")


def bars_path(out_dir: str, date: dt.date) -> str:
    """日K分文件（<date>.bars.pkl）。"""
    return os.path.join(out_dir, CACHE_SUBDIR, f"{date:%Y%m%d}.bars.pkl")


def _read_pkl(path: str) -> dict:
    """读缓存 pkl → dict。文件不存在 = 未缓存（静默）。

    其它失败（截断/损坏/被占用）同样按未缓存处理，但**必须留痕**：静默吞掉会让
    「为什么今天全量重拉了」无从解释，也会掩盖反复写坏缓存的真问题。
    """
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
    except FileNotFoundError:
        return {}
    except Exception as e:                                    # noqa: BLE001
        print(f"  [缓存] 读取失败，按未缓存处理（将重拉）: "
              f"{os.path.basename(path)}（{type(e).__name__}）")
        return {}
    return data if isinstance(data, dict) else {}


def _write_pkl(path: str, data: dict) -> None:
    # 原子写：此前直接覆写，中途断电/杀进程留下截断 pkl（下次 load 作废重拉，
    # 且会连带丢掉同文件里的 spot/bars）。tmp+os.replace 永无半截状态。
    fstore.write_pkl(path, data)


def _key(out_dir: str, date: dt.date) -> tuple[str, dt.date]:
    return (os.path.abspath(out_dir), date)


def _paths(out_dir: str, date: dt.date) -> dict:
    """三个部件文件的路径。"""
    return {"main": file_path(out_dir, date),
            "spot": spot_path(out_dir, date),
            "bars": bars_path(out_dir, date)}


def _mtime(path: str) -> tuple:
    """文件指纹 (mtime_ns, size, inode)；不存在 → (0, 0, 0)。用于 memo 失效判定。

    2026-12-02：此前只取 `os.path.getmtime()` 的**秒级浮点**。本机实测该文件
    系统的 mtime 粒度很粗——同一时间片内的 8 次连续写入得到**同一个**
    st_mtime_ns（见 vane/model._artifact_fingerprint 同款问题的另一处表现）。
    于是「写缓存 → 紧接着直接改写同一文件」（测试 forge 时间戳、生产里另一个
    进程写缓存）若落在同一时间片，stamp 不变 → **memo 继续吐旧内容** → 读到的
    是过期缓存（实测表现为 test_round3_cache_and_bars_guards 偶发失败）。

    改用三元指纹（同 vane/model._artifact_fingerprint 的做法）：
      - **inode**：fstore 的原子写走 os.replace → 目标文件被**新文件**替换 →
        inode 必变 → 失效判定精确，不会漏；
      - **size**：inode 不可用（部分文件系统 st_ino 恒 0）时的兜底；
      - **mtime_ns**：保留原判定维度。
    """
    try:
        st = os.stat(path)
    except OSError:
        return (0, 0, 0)
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def _stamps(out_dir: str, date: dt.date) -> dict:
    paths = _paths(out_dir, date)
    return {k: _mtime(p) for k, p in paths.items()}


def _parts(out_dir: str, date: dt.date) -> dict:
    """三部件原始内容（memo 命中即零反序列化）。

    memo 用**文件 mtime 校验**：只 cache_store 自己写这些文件时，memo 永远
    与磁盘一致；但测试/外部工具可能直接改写文件（生产里也存在「另一个进程
    写缓存」的场景），mtime 变了就重读——一次 stat 的成本远低于反序列化
    5000 行快照。
    """
    key = _key(out_dir, date)
    stamps = _stamps(out_dir, date)
    hit = _MEMO.get(key)
    if hit is not None and hit.get("_stamps") == stamps:
        return hit
    paths = _paths(out_dir, date)
    fresh = {k: _read_pkl(paths[k]) for k in paths}
    fresh["_stamps"] = stamps
    if len(_MEMO) >= _MEMO_MAX:            # FIFO 淘汰（控内存）
        _MEMO.pop(next(iter(_MEMO)))
    _MEMO[key] = fresh
    return fresh


def load(out_dir: str, date: dt.date) -> dict:
    """读取某交易日的缓存（合并三部件）；无文件或不可读 → {}（调用方按未缓存处理）。

    返回的是**合并快照的浅拷贝**：调用方改返回值不会污染 memo；memo 内部的值
    （DataFrame 等）本身共享（不复制大对象）。

    代际校验（复审#1）：主文件是提交点——缺失即该日从未提交，孤儿分片不认领；
    分片代际号与主文件 manifest 不符（两次写之间中断的产物）同样不认领，
    按未缓存处理触发重拉，杜绝「新主文件 + 旧分片」的静默复用。
    """
    parts = _parts(out_dir, date)
    main = parts["main"]
    if not main:
        return {}
    # 主文件里的 spot/bars 一律不认领：v27 及更早的单文件缓存把三者塞在一起，
    # 结构变更后它们应当整体作废（CACHE_VERSION 已升），不能被当成有效缓存
    merged = {k: v for k, v in main.items() if k not in ("spot", "bars")}
    sp, br = parts["spot"], parts["bars"]
    if sp and "spot" in sp and sp.get("gen") and sp.get("gen") == main.get("spot_gen"):
        merged["spot"] = sp["spot"]
    if br and "bars" in br and br.get("gen") and br.get("gen") == main.get("bars_gen"):
        merged["bars"] = br["bars"]
    # **ts 取主文件的 ts**：旧版单文件时 save_spot / save_result 都写同一文件，
    # ts 是「最后一次写缓存」的时刻；分文件后主文件仍由这两个写函数更新，
    # 语义逐位保持（分件自带的 ts 不参与合并，否则分件的写入时刻会盖掉主文件
    # 的判定基准）。
    return merged


def is_intraday_cache(cache: dict, trade_date: dt.date, tz=None) -> bool:
    """这份缓存是否写于复盘日盘中（时间戳落在复盘日当天、早于收盘缓冲）。

    盘中写的快照、结果、日K末根都不是收盘数据：有效性判定、日K 播种、
    末根重拼都以此为准（单一判据，此前散在各处各写一套）。

    时间戳是 UTC epoch，换算用**北京时间**（tz 默认 clock.cn_tz()）——此前用
    宿主机本地时区换算，非北京时区时判定整体平移 8 小时。
    """
    if not isinstance(cache, dict) or cache.get("date") != trade_date:
        return False
    ts = float(cache.get("ts", 0) or 0)
    if ts <= 0:
        return False
    from config import AFTER_CLOSE_BUFFER_MINUTES
    tz = clock.cn_tz() if tz is None else tz
    cached_dt = dt.datetime.fromtimestamp(ts, tz) if tz else dt.datetime.fromtimestamp(ts)
    if cached_dt.tzinfo is not None:
        cached_dt = cached_dt.replace(tzinfo=None)
    return (cached_dt.date() == trade_date
            and cached_dt.time() < dt.time(15, AFTER_CLOSE_BUFFER_MINUTES))


def save_spot(out_dir: str, date: dt.date, spot_df) -> None:
    """存当日快照。新快照落地即作废旧结果。

    results/skipped/cands/ctx 都是对着**上一份**快照算的：留着它们，分析阶段
    一旦中途崩溃（拉日K要几分钟），下一次运行会把「新时间戳 + 旧结果」当成
    完整结果直接复用——旧结果可能还是盘中的。日K bars 保留（按 code 存，与
    哪份快照无关；盘中拼的末根由 pipeline 丢弃后重拼）。

    分文件后：只写「元数据+结果」文件（清空结果）与「快照」文件——**不再
    重写日K 与旧结果**。

    写序（复审#1）：**先分片、后主文件**（主文件=提交点），分片带唯一代际号
    gen、主文件 manifest 记 spot_gen。第二次写失败/中途退出时，主文件仍是旧
    代际 → 新分片被读端拒收，不会形成「新主文件 + 旧快照」的静默复用。
    """
    ts = time.time()
    gen = uuid.uuid4().hex
    parts = _parts(out_dir, date)
    prev = parts["main"]
    spot_payload = {"date": date, "ts": ts, "version": CACHE_VERSION,
                    "gen": gen, "spot": spot_df}
    _write_pkl(spot_path(out_dir, date), spot_payload)
    meta = {"date": date, "ts": ts, "version": CACHE_VERSION, "spot_gen": gen}
    if prev.get("bars_gen"):
        meta["bars_gen"] = prev["bars_gen"]   # 日K与哪份快照无关：保留其代际
    _write_pkl(file_path(out_dir, date), meta)
    parts["main"] = dict(meta)
    parts["spot"] = dict(spot_payload)
    parts["_stamps"] = _stamps(out_dir, date)


def save_result(out_dir: str, date: dt.date,
                results, skipped, cands, bars: Optional[dict] = None,
                ctx: Optional[dict] = None) -> None:
    """存当日结果（+ 日K + 市场环境）。

    分文件后：结果写主文件、日K 写分文件——**不再读写快照**（5000 行快照
    此前每次都被整包反序列化 + 重写一遍）。

    写序（复审#1）：日K 分片先写（带代际号 gen）、主文件后写（提交点，
    manifest 记 bars_gen）；快照代际 spot_gen 从上一版主文件保留——结果
    更新不触碰快照分片，其代际必须原样延续，否则读端会把好快照拒收。
    """
    ts = time.time()
    parts = _parts(out_dir, date)
    prev = parts["main"]
    data = {
        "date": date, "ts": ts,
        "results": results, "skipped": skipped, "cands": cands,
        "version": CACHE_VERSION,
    }
    if ctx is not None:
        data["ctx"] = ctx      # 市场环境（连板梯队/晋级率/赚钱效应），复盘复用
    elif "ctx" in prev:
        # ctx 缺省时保留上一版（与旧整包语义一致：update 不覆盖未给出的键）
        data["ctx"] = prev["ctx"]
    if prev.get("spot_gen"):
        # 只继承「分片在盘且代际匹配」的 spot_gen（复审#1）：save_spot 失败/
        # 两次写中断后，旧 main 的 spot_gen 可能指向已被覆盖或缺失的分片，盲目
        # 继承会提交「新结果 + 旧/缺快照」。不匹配则不写 spot_gen，读端按缺快照
        # 作废重拉（cache_is_valid 拒绝 manifest 引用但缺失的分片）。
        sp = parts["spot"]
        if sp and "spot" in sp and sp.get("gen") == prev["spot_gen"]:
            data["spot_gen"] = prev["spot_gen"]
    bar_payload = None
    if bars is not None:
        gen = uuid.uuid4().hex
        bar_payload = {"date": date, "ts": ts, "version": CACHE_VERSION,
                       "gen": gen, "bars": bars}
        _write_pkl(bars_path(out_dir, date), bar_payload)
        data["bars_gen"] = gen
    elif prev.get("bars_gen"):
        data["bars_gen"] = prev["bars_gen"]
    _write_pkl(file_path(out_dir, date), data)
    parts["main"] = dict(data)
    if bar_payload is not None:
        parts["bars"] = dict(bar_payload)
    parts["_stamps"] = _stamps(out_dir, date)


def cached_dates(out_dir: str) -> list[dt.date]:
    """缓存目录内已有的交易日（升序）。主文件与分片文件都算（任一部件存在即
    该日有缓存）。供研究脚本按日期找最新缓存用。"""
    cache_dir = os.path.join(out_dir, CACHE_SUBDIR)
    days: set[dt.date] = set()
    try:
        names = os.listdir(cache_dir)
    except OSError:
        return []
    for f in names:
        m = _DATE_FILE_RE.match(f)
        if not m:
            continue
        try:
            days.add(dt.datetime.strptime(m.group(1), "%Y%m%d").date())
        except ValueError:
            continue
    return sorted(days)


def window_dates(calendar: list[dt.date], trade_date: dt.date,
                 keep: int = 3) -> list[dt.date]:
    """滚动窗口计算（用户口径：周内滚动，最多保留最近 keep=3 个交易日）：

    - 周一~周四：本周一至今的交易日中，取最近 keep 个（周内滚动，不跨周累积）；
      周一=[一]，周二=[一二]，周三=[一二三]，周四=[二三四]；
    - 周五：最近 keep 个交易日 = [三四五]；
    - 周末/节假日：trade_date 落在最近交易日（周五），窗口悬停不变；
    - 下周一：窗口=[周一]，上周数据全部滑出，开始新一轮。
    """
    past = sorted(d for d in calendar if d <= trade_date)
    if not past:
        return []
    wd = trade_date.weekday()  # 0=周一 ... 4=周五
    if wd == 4:
        return past[-keep:]
    monday = trade_date - dt.timedelta(days=wd)
    week_days = [d for d in past if d >= monday]
    return week_days[-keep:]


def prune(out_dir: str, calendar: list[dt.date], trade_date: dt.date,
          keep: int = 3) -> None:
    """滚动清理：只保留窗口内交易日，窗口外的缓存文件全部删除。

    分文件后一个交易日有 3 个文件（.pkl / .spot.pkl / .bars.pkl），一并删除。

    原子写残留（2026-12-02 复审 B-10）：进程被强杀会留下
    `<date>.<pid>.<hex>.tmp.pkl` 之类的半成品——它们不匹配 _DATE_FILE_RE，
    此前滚动清理识别不到 → 每次强杀都在 out/cache/ 留垃圾。本函数顺带回收
    这类临时名，但**只回收明显陈旧的**（复审#6）：main/work 的 prune 都在
    run_day 锁外，新鲜 tmp 可能属于正在写的并发进程——立即删除会让对方的
    os.replace 失败（重试也可能再被删）。龄期门槛与运行锁同款
    （fstore.LOCK_STALE_SECONDS）：长于最长复盘会话的 tmp 才可能是残留。
    """
    if not calendar:
        return
    keep_set = set(window_dates(calendar, trade_date, keep=keep))
    if not keep_set:
        return

    cache_dir = os.path.join(out_dir, CACHE_SUBDIR)
    if os.path.isdir(cache_dir):
        for f in os.listdir(cache_dir):
            # ① 原子写残留的临时文件：只回收陈旧的（新鲜的可能是并发写者正在用）
            if _TMP_FILE_RE.match(f):
                p = os.path.join(cache_dir, f)
                try:
                    age = time.time() - os.path.getmtime(p)
                except OSError:
                    continue
                if age <= fstore.LOCK_STALE_SECONDS:
                    continue
                try:
                    os.remove(p)
                    print(f"  [清理] 原子写残留临时文件已删除: {f}")
                except OSError:
                    pass
                continue
            m = _DATE_FILE_RE.match(f)
            if not m:
                continue
            try:
                d = dt.datetime.strptime(m.group(1), "%Y%m%d").date()
            except ValueError:
                continue
            # 锚点之后的文件一律不删：trade_date 来自日历，日历陈旧（如拉取
            # 失败回退到过期的本地副本）时锚点会落后于现有缓存——当日快照
            # 不可再生，删了即永久丢失
            if d <= trade_date and d not in keep_set:
                try:
                    os.remove(os.path.join(cache_dir, f))
                    print(f"  [清理] 滚动窗口外缓存已删除: {f}")
                except OSError:
                    pass
                _MEMO.pop((os.path.abspath(out_dir), d), None)

    for f in LEGACY_FILES:
        p = os.path.join(out_dir, f)
        if os.path.exists(p):
            try:
                os.remove(p)
                print(f"  [清理] 旧版单文件缓存已删除: {f}")
            except OSError:
                pass
