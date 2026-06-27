#!/usr/bin/env python
# coding: utf-8
"""
批量获取 A 股 5 分钟 K 线数据（使用腾讯 API，备用数据源）
因为东方财富 push2his API 当前不可达，改用腾讯 ifzq.gtimg.cn
"""
import json
import time
import random
from pathlib import Path

import urllib3
urllib3.disable_warnings()

# ========== 配置 ==========
STOCK_CODES = [
    ("000001", "sz"),   # 平安银行
    ("600519", "sh"),   # 贵州茅台
    ("000858", "sz"),   # 五粮液
    ("600036", "sh"),   # 招商银行
    ("601318", "sh"),   # 中国平安
    ("000333", "sz"),   # 美的集团
    ("600276", "sh"),   # 恒瑞医药
    ("002415", "sz"),   # 海康威视
    ("600900", "sh"),   # 长江电力
    ("000725", "sz"),   # 京东方A
    ("300750", "sz"),   # 宁德时代
    ("601899", "sh"),   # 紫金矿业
    ("600887", "sh"),   # 伊利股份
    ("002594", "sz"),   # 比亚迪
    ("688981", "sh"),   # 中芯国际
]

SAVE_DIR = Path(__file__).resolve().parent.parent / "stock_daily"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

http = urllib3.PoolManager(
    headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
)

def fetch_min_kline(code: str, market: str, count: int = 320) -> list:
    """获取 5 分钟 K 线数据"""
    symbol = f"{market}{code}"
    url = f"https://ifzq.gtimg.cn/appstock/app/kline/mkline?param={symbol},m5,,{count}"
    resp = http.request("GET", url, timeout=urllib3.Timeout(connect=5, read=15))
    data = json.loads(resp.data)
    bars = data.get("data", {}).get(symbol, {}).get("m5", [])
    return bars


def bars_to_csv_rows(code: str, bars: list) -> list[dict]:
    """将腾讯 K 线数据转为项目 CSV 格式，并计算涨跌额/涨跌幅"""
    rows = []
    prev_close = None
    for bar in bars:
        # bar 格式: [时间, 开盘, 收盘, 最高, 最低, 成交量(手), {}, ?]
        raw_date = bar[0]  # YYYYMMDDHHMM
        # 转为项目格式: YYYYMMDD HHMMSS（带空格，14位）
        if len(raw_date) == 12:
            trade_date = raw_date[:8] + " " + raw_date[8:] + "00"
        elif len(raw_date) == 8:
            trade_date = raw_date + " 000000"
        else:
            trade_date = raw_date
        open_p = float(bar[1])
        close_p = float(bar[2])
        high_p = float(bar[3])
        low_p = float(bar[4])
        vol = float(bar[5]) * 100  # 手 -> 股

        # 计算涨跌额 / 涨跌幅
        if prev_close is not None and prev_close != 0:
            change = round(close_p - prev_close, 2)
            pct_change = round(change / prev_close * 100, 2)
            amplitude = round((high_p - low_p) / prev_close * 100, 2)
        else:
            change = 0.0
            pct_change = 0.0
            amplitude = round((high_p - low_p) / close_p * 100 if close_p != 0 else 0, 2)

        # 成交额估算：均价 * 成交量（腾讯 API 不直接提供 amount）
        avg_price = (high_p + low_p + close_p) / 3.0
        amount = round(avg_price * vol, 2)

        rows.append({
            "ts_code": code,
            "trade_date": trade_date,
            "open": open_p,
            "high": high_p,
            "low": low_p,
            "close": close_p,
            "change": change,
            "pct_change": pct_change,
            "vol": vol,
            "amount": amount,
            "amplitude": amplitude,
            "exchange_rate": 0.0,  # 腾讯 API 不提供换手率
        })
        prev_close = close_p
    return rows


def main():
    total = len(STOCK_CODES)
    for idx, (code, market) in enumerate(STOCK_CODES, 1):
        csv_path = SAVE_DIR / f"{code}.csv"
        if csv_path.exists():
            print(f"[{idx}/{total}] {code} 已存在，跳过")
            continue

        try:
            print(f"[{idx}/{total}] 正在获取 {code} ({market}) ...")
            bars = fetch_min_kline(code, market)
            if not bars:
                print(f"  ⚠ {code} 无数据")
                continue

            rows = bars_to_csv_rows(code, bars)
            # 按时间降序（最新在前），与项目一致
            rows.sort(key=lambda r: r["trade_date"], reverse=True)

            # 写入 CSV（ts_code 保持为字符串，不做类型转换）
            import pandas as pd
            df = pd.DataFrame(rows)
            cols = [
                "ts_code", "trade_date", "open", "high", "low", "close",
                "change", "pct_change", "vol", "amount", "amplitude", "exchange_rate",
            ]
            df = df[cols]
            # 确保 ts_code 为字符串，保留前导零
            df["ts_code"] = df["ts_code"].astype(str)
            df["trade_date"] = df["trade_date"].astype(str)
            df.to_csv(csv_path, index=False)
            print(f"  ✅ {code}: {len(rows)} 条数据 → {csv_path.name}")
        except Exception as e:
            print(f"  ❌ {code} 失败: {e}")

        # 礼貌延迟，避免被封
        time.sleep(random.uniform(0.3, 0.8))

    print(f"\n完成！共处理 {total} 只股票")


if __name__ == "__main__":
    main()
