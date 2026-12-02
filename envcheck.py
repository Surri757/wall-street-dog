# -*- coding: utf-8 -*-
"""解释器体检：当前这个 Python 能否运行本项目（依赖是否装齐）。只用标准库。

work.bat / run_daily.bat 用它决定用哪个解释器。启动器本身只写 ASCII（cmd 在 chcp 65001
下会错切含中文的批处理行），所以面向用户的中文提示也从这里出。

用法：
    python envcheck.py          # 装齐退出 0；否则退出 1，并在 stderr 说明缺什么、怎么办
"""
from __future__ import annotations

import importlib.util
import sys

# requirements.txt 里的包名 → import 名（只有 scikit-learn 两个名字不一样）
REQUIRED = ("pandas", "numpy", "requests", "akshare", "baostock", "xgboost", "sklearn")


def missing(modules=REQUIRED) -> list:
    """返回装不上的模块名。只认「真实的模块/包」：find_spec 对同名空目录也会给出规格
    （命名空间包，origin 为 None），那不算装了——解释器根目录下残留的 xgboost\\ 目录
    就曾让半成品 .venv 被误判为齐全。"""
    out = []
    for m in modules:
        try:
            spec = importlib.util.find_spec(m)
        except ImportError:
            spec = None
        if spec is None or not spec.origin:
            out.append(m)
    return out


if __name__ == "__main__":
    # stderr 重定向到文件时默认走系统 locale（中文 Windows 是 GBK），个别字符会编码失败；
    # 这里固定 UTF-8，保证提示本身不会变成一条 traceback
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    miss = missing()
    if miss:
        print(f"[环境] 依赖不全，缺: {' '.join(miss)}\n"
              f"       解释器: {sys.executable}\n"
              f"       已有 .venv 的：删掉 .venv 文件夹后重跑会自动重装；"
              f"或手动执行 python setup_env.py",
              file=sys.stderr)
        raise SystemExit(1)
    raise SystemExit(0)
