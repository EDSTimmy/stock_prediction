#!/usr/bin/env python
# coding: utf-8
"""
开机自动拉取股票数据 —— 腾讯优先，akshare 兜底，每次追加不覆盖。

用法（手动测试）：
  python scripts/auto_fetch.py
  python scripts/auto_fetch.py --days 3
"""

import argparse, datetime, logging, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import pandas as pd
from stock_prediction.app_config import AppConfig
from stock_prediction.datasource import TencentSource, AkshareSource

app_config = AppConfig.from_env_and_yaml(str(ROOT / "config" / "config.yaml"))
DAILY_DIR = ROOT / "stock_daily"
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

# 日志配置
logging.basicConfig(
    filename=str(LOG_DIR / "auto_fetch.log"),
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("auto_fetch")

STANDARD_COLS = [
    "ts_code", "trade_date", "open", "high", "low", "close",
    "change", "pct_change", "vol", "amount", "amplitude", "exchange_rate",
]


def load_csv(code: str) -> pd.DataFrame | None:
    p = DAILY_DIR / f"{code}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, dtype={"ts_code": str, "trade_date": str})
    return df if not df.empty else None


def save_csv(code: str, df: pd.DataFrame) -> int:
    """去重合并保存，返回新增行数"""
    df = df.reindex(columns=[c for c in STANDARD_COLS if c in df.columns])
    df["ts_code"] = df["ts_code"].astype(str)
    df["trade_date"] = df["trade_date"].astype(str)
    old = load_csv(code)
    old_count = len(old) if old is not None else 0
    merged = pd.concat([df, old], ignore_index=True) if old is not None else df
    merged = merged.drop_duplicates("trade_date", keep="first")
    merged = merged.sort_values("trade_date", ascending=False).reset_index(drop=True)
    merged.to_csv(DAILY_DIR / f"{code}.csv", index=False)
    return len(merged) - old_count


def fetch_one(source, code: str, days: int) -> pd.DataFrame | None:
    """用指定源拉取数据"""
    end = (datetime.datetime.now() + datetime.timedelta(days=1)).strftime("%Y-%m-%d 15:00:00")
    start = (datetime.datetime.now() - datetime.timedelta(days=abs(days))).strftime("%Y-%m-%d 09:00:00")
    try:
        return source.fetch_kline(code, start, end, str(app_config.time_interval))
    except Exception as e:
        log.warning(f"{source.name} {code} 失败: {e}")
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=2, help="往前抓几天")
    args = parser.parse_args()

    codes = sorted([p.stem for p in DAILY_DIR.glob("*.csv")])
    if not codes:
        codes = ["600519", "000001", "000333"]  # 兜底

    log.info(f"开始拉取 {len(codes)} 只股票，往前 {args.days} 天")

    tencent = TencentSource()
    akshare = AkshareSource()

    total_added = 0
    for code in codes:
        code_str = str(code).zfill(6)
        existing = load_csv(code_str)
        latest = existing["trade_date"].iloc[0] if existing is not None else "无"

        # 1. 先试腾讯（免费、稳定）
        df = fetch_one(tencent, code_str, args.days)

        # 2. 腾讯不够，用 akshare 补（字段更全）
        df2 = fetch_one(akshare, code_str, args.days) if akshare.is_available() else None

        # 合并两个源的数据
        frames = [f for f in [df, df2] if f is not None and not f.empty]
        if not frames:
            log.info(f"{code_str}: 无新数据 (最新={latest})")
            continue

        combined = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
        added = save_csv(code_str, combined)
        total_added += max(added, 0)
        log.info(f"{code_str}: +{max(added,0)} 条 (共 {len(load_csv(code_str))} 条)")

        time.sleep(random.uniform(0.3, 0.7))

    log.info(f"完成，共新增 {total_added} 条")
    print(f"{datetime.datetime.now():%H:%M:%S}  auto_fetch done: +{total_added} bars")


if __name__ == "__main__":
    main()
