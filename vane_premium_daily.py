# -*- coding: utf-8 -*-
"""vane/premium11 每日采集自动化（影子样本链；不碰生产排序、不碰部署门）。

立项原因（2026-11-28）：
    premium11 闭环是 T 日建仓、T+2 结算，而合同要求 promotion 时「任何未决头寸
    都不允许」。手动每天点一次，只要漏一天，那天的头寸就永远挂着未决，直接把
    promotion 卡死。本脚本把样本采集做成每交易日自动跑，消除该结构性缺口。

本脚本只做采集与调度：不改策略口径、不改换手门槛、不改合同、不碰部署门。
被调用的既有逻辑一律原样复用（薄封装），不重写：

    work / main → pipeline.sync_bypass_modules → vane.daily_sync
      → premium_model.daily_shadow（vane/premium_model.py:440）
          → premium_data.record_signal        （vane/premium_data.py:321，universe 快照）
          → premium_data.collect_due          （vane/premium_data.py:698，T+1/T+2 采集+结算）
          → premium_model.fit / rank_arms / _append_shadow（shadow_daily.json/csv）
          → premium_data.sync_forward_ledger  （vane/premium_data.py:448，forward_ledger）

本脚本在 main 链之后独立兜底同一组动作，并补上：
    - 交易日历守卫（data_source.trade_calendar，非交易日直接跳过并记录）
    - 盘中守卫（<15:05 不建当日 universe；结算回填仍跑，分钟截断天然自保）
    - 存在性跳过（universe / shadow_daily 已有当日记录则不重复劳动）
    - 每步单独 try/except：某步失败只记日志并继续下一步，绝不抛到外层
    - 独立日志（1MB 轮转）+ last_run.json 心跳：链有没有跑，一看便知

用法：
    python vane_premium_daily.py                  # 生产模式（work 拉数后由 pipeline.run_after_report 链跑）
    python vane_premium_daily.py --date 20261124 --verify-dir out/research/vane/automation/verify_x
                                                    # 干跑：历史日 + 隔离目录；正式工件只读
    python vane_premium_daily.py --verify-dir <目录>   # 干跑：重建全部已有正式宇宙快照

退出码：0=完成或安全跳过；1=有步骤失败（已隔离）或前置条件失败；2=用法/安全护栏拦截。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

# ---------------------------------------------------------------- 常量
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)                      # 项目所有相对路径（out/...）以仓库根为基准

AUTOMATION_DIR = ROOT / "out" / "research" / "vane" / "automation"
LOG_DIR = AUTOMATION_DIR / "logs"
LOG_FILE = LOG_DIR / "vane_premium_daily.log"      # 主日志（1MB 轮转，同 auto.log 口径）
HOOK_LOG = LOG_DIR / "run_daily_hook.log"          # run_daily.bat 追加行的 stdout 兜底
LAST_RUN_JSON = LOG_DIR / "last_run.json"          # 心跳：每次运行必写，证明链在跑
LOG_MAX_BYTES = 1024 * 1024                        # 1MB，与 run_daily.bat 轮转阈值一致
AFTER_CLOSE = dt.time(15, 5)                       # 收盘保护：与 vane.daily_sync 守卫一致
PREMIUM_DIR = ROOT / "out" / "research" / "vane" / "premium11"

LOG = logging.getLogger("vane_premium_daily")


# ---------------------------------------------------------------- 日志与心跳
def _rotate_if_big(path: Path) -> None:
    """超过 1MB 转存 .old（只保留上一份），与 run_daily.bat 的 auto.log 轮转同口径。"""
    try:
        if path.exists() and path.stat().st_size > LOG_MAX_BYTES:
            shutil.move(str(path), str(path) + ".old")
    except OSError as e:                            # noqa: BLE001 轮转失败不阻断运行
        print(f"[vane-premium-daily] 日志轮转失败（不影响本次）: {e}", file=sys.stderr)


def _cap_hook_log(path: Path) -> None:
    """hook 日志限容：run_daily.bat 的 >> 句柄在整个运行期间持有该文件，
    Windows 上 move/rename 会失败，故超 1MB 直接截断（只保留本次控制台镜像）。"""
    try:
        if path.exists() and path.stat().st_size > LOG_MAX_BYTES:
            with open(path, "w", encoding="utf-8"):
                pass
    except OSError as e:                            # noqa: BLE001
        print(f"[vane-premium-daily] hook 日志限容失败（不影响本次）: {e}", file=sys.stderr)


def _setup_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    _rotate_if_big(LOG_FILE)
    _cap_hook_log(HOOK_LOG)
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setFormatter(fmt)
    LOG.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    LOG.addHandler(sh)


def _write_heartbeat(payload: dict) -> None:
    """原子写心跳文件；tmp+replace，半截文件不会冒充完整心跳。"""
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        tmp = LAST_RUN_JSON.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        os.replace(tmp, LAST_RUN_JSON)
    except OSError as e:                            # noqa: BLE001
        LOG.error("心跳写入失败: %s", e)


# ---------------------------------------------------------------- 步骤隔离框架
class Steps:
    """每步单独 try/except：失败只记 status=error 并继续下一步，绝不抛到外层。"""

    def __init__(self) -> None:
        self.detail: dict[str, dict] = {}

    def run(self, name: str, fn) -> object:
        t0 = time.monotonic()
        try:
            result = fn()
            text = _short(result)
            self.detail[name] = {"status": "ok", "seconds": round(time.monotonic() - t0, 1),
                                 "detail": text}
            LOG.info("步骤[%s] 完成: %s", name, text)
            return result
        except Exception as e:                      # noqa: BLE001 隔离：继续后续步骤
            self.detail[name] = {"status": "error",
                                 "seconds": round(time.monotonic() - t0, 1),
                                 "error": f"{type(e).__name__}: {e}"}
            LOG.error("步骤[%s] 失败（已隔离，继续后续步骤）: %s\n%s",
                      name, e, traceback.format_exc())
            return None


def _short(obj, limit: int = 400) -> str:
    try:
        text = json.dumps(obj, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        text = str(obj)
    return text if len(text) <= limit else text[:limit] + "…"


# ---------------------------------------------------------------- 共用小工具
def _trade_calendar() -> list:
    """项目自己的交易日历（data_source.trade_calendar）；空=不可用，绝不默认今天。"""
    from data_source import trade_calendar
    return list(trade_calendar())


def _old_meta() -> dict | None:
    """当前旧晋级模型 meta（只读工件，不重训）；拿不到返回 None。"""
    try:
        from vane import model as VM
        return VM._meta_load()
    except Exception as e:                          # noqa: BLE001
        LOG.warning("旧模型 meta 读取失败（%s），按无模型处理", type(e).__name__)
        return None


def _flatten_universe_rows(rows: list[dict]) -> list[dict]:
    """把归一化宇宙行（特征嵌在 raw 里）还原成屏幕行形状（特征回顶层）。

    record_signal 只认顶层字段进 raw；不还原的话历史快照的特征列会在重写时丢失。
    """
    out = []
    for r in rows or []:
        flat = dict(r.get("raw") or {})
        flat.update({k: v for k, v in r.items() if k != "raw"})
        out.append(flat)
    return out


def _read_shadow_days() -> list[dict]:
    import fstore
    from vane import premium_data as PD
    data = fstore.read_json(str(PD.SHADOW_JSON), default=[])
    return data if isinstance(data, list) else []


# ---------------------------------------------------------------- 生产模式
def run_production(steps: Steps) -> int:
    today = dt.date.today()
    cal = _trade_calendar()
    if not cal:
        LOG.error("交易日历不可用（网络失败且无本地副本）：无法判定今天是否交易日，"
                  "本次不采集。请恢复网络后重跑，或查看 out/trade_calendar.txt")
        return 1
    if today not in cal:
        LOG.info("今天 %s 非交易日（项目交易日历）：跳过采集，不写任何工件", today)
        return 0

    now = dt.datetime.now().time()
    intraday = now < AFTER_CLOSE
    if intraday:
        LOG.warning("当前 %s 未过收盘保护 15:05：不建当日 universe；"
                    "结算回填仍执行（分钟截断的日子天然按 pending 处理）", now)

    from vane import premium_data as PD

    # ── 步骤 1：当日 universe 快照（main 链已建则跳过；盘中不建）──────────────
    def _universe():
        path = PD.UNIVERSE_DIR / f"{today:%Y%m%d}.json"
        if path.exists():
            return f"skipped: {path.name} 已存在（main 链已建或今日已跑）"
        if intraday:
            return "skipped: 盘中（<15:05），等收盘后再建当日快照"
        from vane.screen import build_rows
        built = build_rows(today)
        if built.get("error"):
            raise RuntimeError(f"build_rows: {built['error']}")
        rows = built["rows"]
        meta = _old_meta()
        if meta:
            from vane import model as VM
            rows = VM.apply_ranking(rows, today, meta)   # 不重训，只用持久化工件打分
        res = PD.record_signal(today, rows,
                               old_model_version=(meta or {}).get("version") or "")
        return f"record_signal: {res}"
    steps.run("universe", _universe)

    # ── 步骤 2：T+2 结算回填（collect_due：拉分钟 → 按合同口径结算 → labels.csv）──
    def _collect():
        stats = PD.collect_due(today)
        return f"collect_due: {stats}"
    steps.run("collect_settle", _collect)

    # ── 步骤 3：shadow_daily（main 链已生成当日记录则跳过）───────────────────
    def _shadow():
        if any(str(rec.get("signal_date")) == today.isoformat()
               for rec in _read_shadow_days()):
            return f"skipped: shadow_daily 已有 {today} 记录（main 链已生成，含 not_ready 状态）"
        rows = _flatten_universe_rows(PD.load_universe(today))
        if not rows:
            from vane.screen import build_rows
            built = build_rows(today)
            if built.get("error"):
                raise RuntimeError(f"build_rows: {built['error']}")
            rows = built["rows"]
        from vane import premium_model as PM
        rec = PM.daily_shadow(today, rows, _old_meta())
        return (f"daily_shadow: status={rec.get('status')} layer={rec.get('layer')} "
                f"note={rec.get('note')}")
    steps.run("shadow_daily", _shadow)

    # ── 步骤 4：重建 forward_ledger（幂等；让刚结算的标签反映到执行台账）───────
    def _ledger():
        res = PD.sync_forward_ledger()
        return f"sync_forward_ledger: {res}"
    steps.run("forward_ledger", _ledger)

    return 1 if any(s["status"] == "error" for s in steps.detail.values()) else 0


# ---------------------------------------------------------------- 干跑模式
def run_verify(steps: Steps, date_arg: str | None,
               verify_dir: Path, anchor_arg: str | None) -> int:
    premium = PREMIUM_DIR.resolve()
    vdir = verify_dir.resolve()
    if vdir == premium or premium in vdir.parents:
        LOG.error("安全护栏：--verify-dir 不允许指向 premium11 或其子目录（%s）", premium)
        return 2

    import fstore
    from vane import premium_data as PD

    # 先读正式工件（只读）拿历史宇宙行，再重定向落盘路径
    prod_universe = Path(PD.UNIVERSE_DIR)
    if date_arg:
        dates = [date_arg]
    else:
        dates = sorted(p.stem for p in prod_universe.glob("*.json"))
    snaps: dict[str, dict] = {}
    for d in dates:
        snap = fstore.read_json(str(prod_universe / f"{d}.json"), default=None)
        if not snap:
            LOG.warning("正式宇宙快照缺失，跳过: %s", d)
            continue
        snaps[dt.date.fromisoformat(d).isoformat()] = snap
    if not snaps:
        LOG.error("干跑无可用的正式宇宙快照（universe/*.json）")
        return 2

    anchor = (dt.datetime.strptime(anchor_arg, "%Y%m%d").date() if anchor_arg
              else dt.date.today())
    sig_max = max(dt.date.fromisoformat(d) for d in snaps)
    if anchor <= sig_max:
        LOG.warning("anchor %s 不晚于最大信号日 %s：collect_due 不会处理这些快照",
                    anchor, sig_max)

    # 重定向 premium_data 全部落盘路径（仅本进程内存，不改任何文件）
    PD.PREMIUM_DIR = vdir
    PD.UNIVERSE_DIR = vdir / "universe"
    PD.MINUTE_DIR = vdir / "minute"
    PD.LABELS_CSV = vdir / "labels.csv"
    PD.SHADOW_JSON = vdir / "shadow_daily.json"
    PD.LEDGER_JSON = vdir / "forward_ledger.json"
    PD.AUDIT_JSON = vdir / "data_audit.json"
    PD.AUDIT_LOG = vdir / "data_audit.log"
    # 顺手把 vane.config 的 premium 工件路径也切到验证目录，防止误写正式工件
    from vane import config as VC
    VC.PREMIUM_MODEL_JSON = str(vdir / "premium_model.json")
    VC.PREMIUM_SHADOW_JSON = str(vdir / "shadow_daily.json")
    VC.PREMIUM_SHADOW_CSV = str(vdir / "shadow_daily.csv")
    (vdir / "universe").mkdir(parents=True, exist_ok=True)
    (vdir / "minute").mkdir(parents=True, exist_ok=True)
    LOG.info("干跑模式：所有产物写入 %s（正式 premium11 只读，零写入）", vdir)

    # ── 步骤 V1：建 universe（历史日，写入验证目录）──────────────────────────
    def _v_universe():
        res = {}
        for iso, snap in snaps.items():
            rows = _flatten_universe_rows(snap.get("rows") or [])
            r = PD.record_signal(dt.date.fromisoformat(iso), rows,
                                 old_model_version=snap.get("old_model_version") or "")
            res[iso] = {"status": r.get("status"), "n_rows": r.get("n_rows"),
                        "prod_n_rows": snap.get("n_rows")}
        return res
    steps.run("universe", _v_universe)

    # ── 步骤 V2：T+2 结算回填（拉真实分钟，按合同口径结算，写入验证目录）──────
    def _v_collect():
        return PD.collect_due(anchor)
    steps.run("collect_settle", _v_collect)

    # ── 步骤 V3：派生 forward_ledger（验证目录内无 shadow → 仅 B2 基线行）─────
    def _v_ledger():
        return PD.sync_forward_ledger()
    steps.run("forward_ledger", _v_ledger)

    # ── 回读验证目录产物，输出可核对的结算证据 ──────────────────────────────
    def _v_report():
        rows = []
        lp = vdir / "labels.csv"
        if lp.exists():
            import csv
            with open(lp, encoding="utf-8-sig", newline="") as f:
                rows = [r for r in csv.DictReader(f) if r.get("layer") == "minute20"]
        by: dict[str, dict] = {}
        for r in rows:
            k = f"{r['signal_date']} {r['code']} {r['name']}"
            by[k] = {"entry": r["entry_status"], "exit": r["exit_status"],
                     "buy": r["buy_vwap"], "sell": r["sell_vwap_20m"],
                     "net_ret": r["net_ret"]}
        settled = [k for k, v in by.items() if v["exit"] == "exited" and v["net_ret"]]
        LOG.info("干跑结算证据（minute20 层，共 %d 行，已结算 %d 行）:", len(by), len(settled))
        for k in sorted(by):
            LOG.info("  %s -> %s", k, by[k])
        return {"minute20_rows": len(by), "settled": len(settled)}
    steps.run("verify_report", _v_report)

    return 1 if any(s["status"] == "error" for s in steps.detail.values()) else 0


# ---------------------------------------------------------------- 入口
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="vane/premium11 每日采集自动化（非交易日跳过；干跑需 --verify-dir）")
    parser.add_argument("--date", help="干跑指定的历史信号日 YYYYMMDD（必须配 --verify-dir）")
    parser.add_argument("--verify-dir",
                        help="干跑产物目录（绝不写正式 premium11；--date 必带）")
    parser.add_argument("--anchor",
                        help="干跑时 collect_due 的锚定日 YYYYMMDD（默认今天）")
    args = parser.parse_args(argv)

    _setup_logging()
    started = dt.datetime.now()
    steps = Steps()
    mode = "verify" if args.verify_dir else "production"
    hb = {"date": f"{started:%Y-%m-%d}", "mode": mode, "verify_dir": args.verify_dir,
          "started_at": f"{started:%Y-%m-%d %H:%M:%S}", "finished_at": None,
          "overall": "running", "steps": steps.detail, "exit_code": None}
    _write_heartbeat(hb)

    exit_code = 2
    try:
        if args.date and not args.verify_dir:
            LOG.error("用法拦截：--date 只允许干跑模式，必须同时给 --verify-dir，"
                      "防止误写正式工件")
        elif args.verify_dir:
            vdir = Path(args.verify_dir)
            if not vdir.is_absolute():
                vdir = ROOT / vdir
            exit_code = run_verify(steps, args.date, vdir, args.anchor)
        else:
            exit_code = run_production(steps)
    except Exception as e:                          # noqa: BLE001 顶层兜底：绝不静默
        LOG.error("未预期的顶层异常（已记录，不影响主链其余步骤）: "
                  "%s\n%s", e, traceback.format_exc())
        exit_code = 1

    if exit_code == 2:
        overall = "usage_or_guard_blocked"
    elif exit_code == 1:
        overall = "failure"
    elif mode == "production" and not steps.detail:
        overall = "skipped_non_trading_day"   # 非交易日/日历不可用之外的「一步都没跑」
    else:
        overall = "ok"
    hb.update({"finished_at": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}",
               "overall": overall, "steps": steps.detail, "exit_code": exit_code})
    _write_heartbeat(hb)
    LOG.info("运行结束: mode=%s overall=%s exit=%s 耗时 %.1fs 日志=%s",
             mode, overall, exit_code,
             (dt.datetime.now() - started).total_seconds(), LOG_FILE)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
