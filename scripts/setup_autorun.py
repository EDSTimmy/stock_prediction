#!/usr/bin/env python
# coding: utf-8
"""
安装/卸载 accumulate_csv.py 的开机自启动任务（Windows 任务计划程序）

用法（管理员权限运行）：
  python scripts/setup_autorun.py install    # 安装自启动
  python scripts/setup_autorun.py remove     # 卸载自启动
  python scripts/setup_autorun.py status     # 查看状态
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "accumulate_csv.py"
WRAPPER = ROOT / "scripts" / "_autorun_wrapper.vbs"
TASK_NAME = "StockPrediction_AccumulateCSV"
PYTHON = sys.executable

# VBS 包装脚本 —— 无黑窗后台运行
VBS_CONTENT = f'''
Set WshShell = CreateObject("WScript.Shell")
WshShell.Run """{PYTHON}"" ""{SCRIPT}"" --days 5", 0, False
'''

def write_wrapper():
    WRAPPER.write_text(VBS_CONTENT.strip(), encoding="gbk")
    print(f"  VBS 包装脚本: {WRAPPER}")


def run_schtasks(args: list[str]) -> bool:
    cmd = ["schtasks"] + args
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode == 0:
        print("  ✅ 成功")
    else:
        print(f"  ❌ 失败 ({r.returncode})")
        if r.stdout.strip():
            print(r.stdout.strip())
        if r.stderr.strip():
            print(r.stderr.strip())
    return r.returncode == 0


def install():
    print("📌 安装开机自启动任务")
    write_wrapper()

    # 删除已有同名任务
    subprocess.run(["schtasks", "/Delete", "/TN", TASK_NAME, "/F"],
                   capture_output=True)

    ok = run_schtasks([
        "/Create",
        "/TN", TASK_NAME,
        "/TR", f'wscript.exe "{WRAPPER}"',
        "/SC", "ONLOGON",             # 用户登录时触发
        "/DELAY", "0002:00",          # 延迟 2 分钟（等网络就绪）
        "/RL", "HIGHEST",
        "/F",
    ])

    if ok:
        print(f"\n  任务名: {TASK_NAME}")
        print(f"  脚本:   {SCRIPT}")
        print(f"  Python: {PYTHON}")
        print(f"  日志:   {ROOT / 'logs'}")
        print(f"\n  可通过 taskschd.msc 查看或手动触发")


def remove():
    print("🗑 卸载开机自启动任务")
    run_schtasks(["/Delete", "/TN", TASK_NAME, "/F"])
    if WRAPPER.exists():
        WRAPPER.unlink()
        print(f"  已删除 {WRAPPER}")


def status():
    print(f"📋 任务: {TASK_NAME}")
    r = subprocess.run(
        ["schtasks", "/Query", "/TN", TASK_NAME, "/FO", "LIST", "/V"],
        capture_output=True, text=True
    )
    if r.returncode == 0:
        for line in r.stdout.splitlines():
            if any(k in line for k in ["TaskName", "Status", "Author", "Schedule", "Task To Run"]):
                print(f"  {line.strip()}")
    else:
        print("  ❌ 未安装")

    print(f"\n  Python: {PYTHON}")
    print(f"  脚本:   {SCRIPT}")
    print(f"  现有 CSV:")
    for f in sorted((ROOT / "stock_daily").glob("*.csv")):
        lines = sum(1 for _ in open(f, encoding="utf-8"))
        print(f"    {f.stem}: {lines - 1} 条")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "install":
        install()
    elif cmd == "remove":
        remove()
    else:
        status()
