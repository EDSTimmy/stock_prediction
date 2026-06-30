#!/usr/bin/env python
# coding: utf-8
"""
CSV 积累脚本 —— akshare 可用时拉取历史 K 线，与已有 CSV 去重合并。
每次运行叠加时间跨度，日积月累数据越来越长。

用法：
  python scripts/accumulate_csv.py                       # 更新所有已有 CSV
  python scripts/accumulate_csv.py --code 600519         # 只更新指定股票
  python scripts/accumulate_csv.py --days 10             # 往前拉 10 天
  python scripts/accumulate_csv.py --dry-run             # 只检查不下
  python scripts/accumulate_csv.py --codes stock_list.txt  # 从文件读股票列表
"""

import argparse
import datetime
import random
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from stock_prediction.app_config import AppConfig
from stock_prediction.datasource import AkshareSource

app_config = AppConfig.from_env_and_yaml(str(ROOT / "config" / "config.yaml"))
DAILY_DIR = ROOT / "stock_daily"
PERIOD = str(app_config.time_interval)

STANDARD_COLS = [
    "ts_code", "trade_date", "open", "high", "low", "close",
    "change", "pct_change", "vol", "amount", "amplitude", "exchange_rate",
]


def get_target_codes(args) -> list[str]:
    """确定要处理的股票代码列表"""
    if args.code:
        return [args.code.zfill(6)]
    if args.codes:
        p = Path(args.codes)
        if not p.exists():
            p = ROOT / args.codes
        if p.exists():
            return [line.strip().zfill(6) for line in p.read_text().splitlines() if line.strip()]
        print(f"文件不存在: {args.codes}")
        return []
    # 默认：更新 stock_daily 里已有的所有 CSV
    return sorted([p.stem for p in DAILY_DIR.glob("*.csv")])


def load_existing(code: str) -> pd.DataFrame | None:
    """加载已有 CSV，不存在返回 None"""
    p = DAILY_DIR / f"{code}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, dtype={"ts_code": str, "trade_date": str})
    return df if not df.empty else None


def save_merged(code: str, df: pd.DataFrame) -> pd.DataFrame:
    """去重排序后保存"""
    df = df.reindex(columns=[c for c in STANDARD_COLS if c in df.columns])
    df["ts_code"] = df["ts_code"].astype(str)
    df["trade_date"] = df["trade_date"].astype(str)
    df = df.drop_duplicates("trade_date", keep="first")
    df = df.sort_values("trade_date", ascending=False).reset_index(drop=True)
    df.to_csv(DAILY_DIR / f"{code}.csv", index=False)
    return df


def compute_date_range(days: int) -> tuple[str, str]:
    """根据往前天数计算起止时间"""
    end = (datetime.datetime.now() + datetime.timedelta(days=1)).strftime("%Y-%m-%d 15:00:00")
    start = (datetime.datetime.now() - datetime.timedelta(days=abs(days))).strftime("%Y-%m-%d 09:00:00")
    return start, end


def main():
    parser = argparse.ArgumentParser(description="CSV 历史数据积累（仅 akshare）")
    parser.add_argument("--code", default="", help="单只股票代码")
    parser.add_argument("--codes", default="", help="股票列表文件路径")
    parser.add_argument("--days", type=int, default=0,
                        help="往前天数（0=用 config.yaml 的 days_before）")
    parser.add_argument("--dry-run", action="store_true", help="只检查，不实际下载")
    args = parser.parse_args()

    # 检测 akshare
    akshare_src = AkshareSource()
    print("检测 akshare ...", end=" ")
    if not akshare_src.is_available():
        print("❌ 不可用（push2his.eastmoney.com 不通），退出")
        return
    print("✅ 可用")

    codes = get_target_codes(args)
    if not codes:
        print("没有要处理的股票。请用 --code 指定，或确保 stock_daily/ 中有 CSV 文件。")
        return

    days = args.days or int(getattr(app_config, "days_before", 1))
    start_date, end_date = compute_date_range(days)
    print(f"\n日期范围: {start_date} ~ {end_date}")
    print(f"股票数量: {len(codes)} | K线周期: {PERIOD}分钟")
    if args.dry_run:
        print("⚠ DRY-RUN 模式，不会实际下载\n")

    total_new = 0
    for idx, code in enumerate(codes, 1):
        code_str = str(code).zfill(6)
        existing = load_existing(code_str)

        # 已有数据的最新日期
        if existing is not None:
            old_count = len(existing)
            latest_date = existing["trade_date"].iloc[0]
            earliest_date = existing["trade_date"].iloc[-1]
            print(f"\n[{idx}/{len(codes)}] {code_str}  已有 {old_count} 条 "
                  f"({earliest_date} ~ {latest_date})")
        else:
            old_count = 0
            print(f"\n[{idx}/{len(codes)}] {code_str}  暂无历史数据")

        if args.dry_run:
            continue

        # 拉取新数据
        try:
            new_df = akshare_src.fetch_kline(code_str, start_date, end_date, PERIOD)
        except Exception as e:
            print(f"  ❌ 拉取失败: {e}")
            continue

        if new_df is None or new_df.empty:
            print(f"  ⚠ 无新数据")
            continue

        print(f"  → akshare 返回 {len(new_df)} 条", end="")

        # 合并新旧
        if existing is not None:
            merged = pd.concat([new_df, existing], ignore_index=True)
        else:
            merged = new_df

        merged = save_merged(code_str, merged)
        added = len(merged) - old_count
        total_new += max(added, 0)
        print(f" → 合并后 {len(merged)} 条 (+{max(added,0)})")

        # 礼貌延迟
        time.sleep(random.uniform(0.3, 0.8))

    if args.dry_run:
        print("\nDRY-RUN 结束，未实际下载。去掉 --dry-run 即可真正执行。")
    else:
        print(f"\n✅ 完成！共新增 {total_new} 条数据")


if __name__ == "__main__":
    main()
