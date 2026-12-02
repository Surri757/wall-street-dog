# -*- coding: utf-8 -*-
"""文件仓读写助手（零依赖叶子模块）。

项目无 SQL 库，数据仓=CSV/pkl/json 文件；全量重写是最常见写模式
（台账/缓存/模型/归档）。直接覆写中途断电或杀进程会留下截断文件——
预注册台账被 csv.DictReader 静默读出半行、pkl 缓存作废重拉、模型文件
损坏。统一走「临时文件 + os.replace」：replace 在同一文件系统上是原子
操作，读者要么看到完整旧版、要么看到完整新版，永无半截状态。

**全项目落盘只走这一个模块**：业务代码不得再各写一套 tmp+replace
（2026-11-24 合并前 vane/ziyang/主干各有一份，行为已开始分叉——行尾、
扩展名保留、占用重试三处互不一致）。

write_with_bak 额外保留上一代 .bak，用于不可再生产物（模型/画像）——
save_model 直接覆盖唯一真源，坏一次全丢。
"""
from __future__ import annotations

import contextlib
import csv
import datetime as dt
import io
import json
import os
import pickle
import shutil
import time
import uuid
from pathlib import Path

LOCK_STALE_SECONDS = 1800.0   # 运行锁龄期上限：长于最长复盘会话（含 --fill）

_WRITE_ATTEMPTS = 3            # 原子写的最大尝试次数（占用/临时文件被抢走时重试）


def _tmp_of(path: Path) -> Path:
    """同目录临时名，**保留原扩展名**：xgboost.save_model 等按扩展名选格式
    的写方（.json→文本 / 其他→UBJSON 二进制）写到 `x.tmp` 会静默变成二进制
    ——2026-11-22 model_xgb.json 事故根因。命名为 `x.<pid>.<rand>.tmp.json`。

    **后缀唯一化（2026-12-02）**：此前临时名是确定性的 `x.tmp.json`。并发写
    同一目标时，一个写者的 os.replace 会把另一个的 tmp 消费掉（实测 4 线程写
    同一 target → 3 个 FileNotFoundError: 'report_latest.tmp.txt' ->
    'report_latest.txt'），更糟的是 A 的 replace 可能发布 B 写到一半的内容
    ——「原子写防半成品」的保证本身被破坏。后缀带 pid + 随机 hex 后，跨进程
    / 跨线程互不冲突；扩展名仍在最后（写方按扩展名选格式的契约不变）。
    """
    return path.with_name(f"{path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
                          f".tmp{path.suffix}")


def _cleanup(tmp: Path) -> None:
    """清理残留的临时文件（失败路径不留垃圾）。"""
    try:
        tmp.unlink()
    except OSError:
        pass


def _atomic_write(path: str, writer, backup: bool = False) -> None:
    """原子写的唯一实现：写临时文件 → os.replace 发布。

    writer(tmp_path) 负责把内容写到临时文件（自行决定序列化方式）。
    backup=True 时额外保留上一代 .bak（用于不可再生产物：模型/画像）。

    失败处理：
    - PermissionError：目标正被另一进程读写（Windows 上 os.replace 会抛）→
      短重试覆盖读写交叠窗口；
    - FileNotFoundError：临时文件被并发写者抢走或被清理 → **重写一次**
      （内容由 writer 重新生成，不会发布半成品）。
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(_WRITE_ATTEMPTS):
        tmp = _tmp_of(p)
        try:
            writer(str(tmp))
        except BaseException:
            _cleanup(tmp)
            raise
        if backup and os.path.exists(str(p)):
            # 用 copy 而非 rename：备份失败/替换失败时，旧件仍留在原位
            # （此前 rename 会先搬走原件，替换失败即等于丢了上一代）
            try:
                shutil.copy2(str(p), str(p) + ".bak")
            except OSError:
                pass                    # 旧版被占用/只读：放弃备份不阻断写入
        try:
            os.replace(str(tmp), str(p))
            return
        except PermissionError as e:
            last_err = e
            _cleanup(tmp)
        except FileNotFoundError as e:
            # 临时文件被别人抢走（并发写者/清理进程）→ 重写一次
            last_err = e
            _cleanup(tmp)
        if attempt < _WRITE_ATTEMPTS - 1:
            time.sleep(0.5 if isinstance(last_err, PermissionError) else 0.05)
    raise last_err if last_err else OSError(f"原子写失败: {path}")


# 2026-12-02 复审 B-9：删掉 `_replace(tmp_path, path)`。它是**死代码**——
# 全仓零调用点（生产与测试皆无），且其存在前提（调用方自己写好一个固定名字的
# 临时文件、再交给 fstore 发布）已被 `_tmp_of` 的「pid+随机 hex 后缀唯一化」
# 淘汰：外部调用方无法再预知临时文件名。保留它反而会让后来者以为「可以自己写
# tmp 再发布」这条老路仍然有效。需要「写方自己序列化落盘」的场合一律用
# `write_via` / `write_with_bak`（临时名由 fstore 内部生成，重试语义一致）。

def write_text(path: str, text: str, encoding: str = "utf-8") -> None:
    """原子写文本（json/txt/报告/CSV 等全量重写）。

    换行归一：文本模式写入会把 "\\n" 翻译成 os.linesep，而 csv 模块与
    DataFrame.to_csv 的输出**自带** "\\r\\n"——直接写就落成 "\\r\\r\\n"
    （2026-11-24 实测：全部台账/归档 CSV 每行多一个冗余字节 CR）。先把既有
    "\\r\\n" 归一成 "\\n" 再写：落盘后每行恰好一个行终止符（Windows=CRLF），
    纯 "\\n" 文本（报告/JSON）的字节保持不变。
    """
    payload = text.replace("\r\n", "\n")

    def _w(tmp: str) -> None:
        Path(tmp).write_text(payload, encoding=encoding)

    _atomic_write(path, _w)


def write_dataframe_csv(path: str, df) -> None:
    """原子写 DataFrame 为 CSV（utf-8-sig，与 write_csv 的读写契约一致）。

    不要再各处手写 `write_text(path, df.to_csv(index=False, encoding="utf-8-sig"))`：
    to_csv **返回字符串时 encoding 是空操作**，那句代码写出的是无 BOM 文件，
    与它自己的意图相反（2026-11-24 实测：日度信号归档无 BOM、台账有 BOM）。
    """
    write_text(path, df.to_csv(index=False), encoding="utf-8-sig")


def write_json(path: str, obj, indent: int = 1) -> None:
    """原子写 JSON（ensure_ascii=False：中文直存，台账/模型可读可 grep）。"""
    write_text(path, json.dumps(obj, ensure_ascii=False, indent=indent))


def read_json(path: str, default=None):
    """读 JSON 文件；不存在或损坏返回 default（调用方按「没有就当没有」处理）。

    需要区分「损坏」并留痕的调用方（如模型旧件归档）自行 read_text +
    json.loads 捕获原异常——这里只服务「没有就当没有」的读点。
    """
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_pkl(path: str, data) -> None:
    """原子写 pickle（滚动缓存）。"""
    def _w(tmp: str) -> None:
        Path(tmp).write_bytes(pickle.dumps(data))

    _atomic_write(path, _w)


def write_csv(path: str, cols: list, rows: list[dict],
              quoting: int = csv.QUOTE_MINIMAL) -> None:
    """原子写 CSV（台账全量重写；utf-8-sig 与项目读写契约一致）。"""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, quoting=quoting)
    w.writeheader()
    w.writerows(rows)
    write_text(path, buf.getvalue(), encoding="utf-8-sig")


def write_via(path: str, writer) -> None:
    """原子写，内容由 writer(tmp_path) 自行序列化（不保留 .bak）。

    写方按 tmp_path 落盘的场合用：DataFrame.to_csv(path)、pickle.dump 等
    不宜先整份序列化成字符串的大对象。
    """
    _atomic_write(path, writer)


def write_with_bak(path: str, writer) -> None:
    """原子写并保留上一代 .bak（不可再生产物：模型/画像）。

    writer(tmp_path) 负责把内容写到 tmp；本函数先备份旧版再 replace。
    """
    _atomic_write(path, writer, backup=True)



@contextlib.contextmanager
def run_lock(guard_dir: str, stale_seconds: float = LOCK_STALE_SECONDS):
    """复盘运行互斥守卫：定时任务（15:10）与手动 work/main 并存时，两进程
    读-改-写同一缓存 pkl 会互相吞掉对方当日结果。

    O_EXCL 锁文件 + 龄期清理：崩溃残留的锁 stale_seconds（默认 30 分钟）后
    自动失效。刻意不做 os.kill(pid,0) 存活检测——Windows 上它会直接终止
    目标进程而不是探测。
    """
    os.makedirs(guard_dir, exist_ok=True)
    lock = os.path.join(guard_dir, ".run.lock")
    acquired = False
    for _ in range(3):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as f:
                f.write(f"pid={os.getpid()} started={dt.datetime.now():%H:%M:%S}")
            acquired = True
            break
        except FileExistsError:
            try:
                age = time.time() - os.path.getmtime(lock)
            except OSError:
                age = stale_seconds + 1     # 锁文件被并发删掉 → 视为可抢
            if age > stale_seconds:
                try:
                    os.remove(lock)
                except OSError:
                    pass
                continue
            time.sleep(1.0)                 # 多数交叠在秒级收尾，短候重试
    if not acquired:
        raise RuntimeError(
            "另一复盘进程正在运行（缓存目录 .run.lock 新鲜）——两进程并发会互吞"
            "当日缓存；确认无并发后可删除该锁文件重跑")
    try:
        yield
    finally:
        if acquired:
            try:
                os.remove(lock)
            except OSError:
                pass
