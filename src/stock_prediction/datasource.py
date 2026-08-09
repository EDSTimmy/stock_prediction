#!/usr/bin/env python
# coding: utf-8
"""
多源股票数据适配器
- DataSource 抽象基类
- TencentSource: 腾讯财经 ifzq.gtimg.cn（免费、稳定、无需 token）
- AkshareSource: akshare（东方财富数据，功能全但网络不稳定）
- 自动 Fallback: 腾讯 → akshare
"""

from __future__ import annotations

import json
import sys
import time
import random
from abc import ABC, abstractmethod
from typing import Optional

import urllib3
import pandas as pd

urllib3.disable_warnings()

# Windows 控制台 GBK 编码无法打印部分 Unicode 字符，输出前做安全转换
def _safe_print(msg: str) -> None:
    """安全打印，兼容 GBK 控制台（纯 ASCII 输出）"""
    try:
        print(msg)
    except UnicodeEncodeError:
        print(msg.encode("ascii", "replace").decode("ascii"))

# ==================== 抽象基类 ====================

class DataSource(ABC):
    """股票数据源抽象接口"""

    name: str = "base"

    @abstractmethod
    def is_available(self) -> bool:
        """检查此数据源当前是否可用"""
        ...

    @abstractmethod
    def fetch_kline(
        self,
        code: str,
        start_date: str,
        end_date: str,
        period: str = "5",
    ) -> Optional[pd.DataFrame]:
        """
        获取单只股票的 K 线数据，返回标准 12 列 DataFrame。

        参数:
            code: 纯数字股票代码，如 "600519"
            start_date: 起始时间 "YYYY-MM-DD HH:MM:SS"
            end_date:   结束时间 "YYYY-MM-DD HH:MM:SS"
            period:     周期 "5"/"15"/"30"/"60"（分钟）

        返回:
            标准格式 DataFrame，列为:
            ts_code, trade_date, open, high, low, close,
            change, pct_change, vol, amount, amplitude, exchange_rate
        """
        ...

    # 工具：标准列定义
    STANDARD_COLUMNS = [
        "ts_code", "trade_date", "open", "high", "low", "close",
        "change", "pct_change", "vol", "amount", "amplitude", "exchange_rate",
    ]

    @staticmethod
    def _bars_to_dataframe(
        code: str,
        bars: list[list],
    ) -> Optional[pd.DataFrame]:
        """
        将原始 bar 列表转为标准 DataFrame。

        bar 格式: [时间(YYYYMMDDHHMM), 开盘, 收盘, 最高, 最低, 成交量(手), ...]

        自动计算: change, pct_change, amount, amplitude, exchange_rate
        """
        if not bars:
            return None

        rows = []
        prev_close = None
        for bar in bars:
            raw_date = str(bar[0])
            # 转为 "YYYYMMDD HHMMSS" 格式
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
            vol = float(bar[5]) * 100  # 手 → 股

            if prev_close is not None and prev_close != 0:
                change = round(close_p - prev_close, 3)
                pct_change = round(change / prev_close * 100, 3)
                amplitude = round((high_p - low_p) / prev_close * 100, 3)
            else:
                change = 0.0
                pct_change = 0.0
                amplitude = round((high_p - low_p) / close_p * 100, 3) if close_p != 0 else 0.0

            # 成交额估算
            avg_price = (high_p + low_p + close_p) / 3.0
            amount = round(avg_price * vol, 2)

            rows.append({
                "ts_code": str(code),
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
                "exchange_rate": 0.0,
            })
            prev_close = close_p

        df = pd.DataFrame(rows)
        df["ts_code"] = df["ts_code"].astype(str)
        df["trade_date"] = df["trade_date"].astype(str)
        # 按时间降序（最新在前），与项目一致
        df = df.sort_values("trade_date", ascending=False).reset_index(drop=True)
        return df[DataSource.STANDARD_COLUMNS]


# ==================== 腾讯数据源 ====================

class TencentSource(DataSource):
    """腾讯财经 K 线 API —— 免费、无需 token、分钟级数据"""

    name = "tencent"
    _http: Optional[urllib3.PoolManager] = None

    def __init__(self) -> None:
        self._http = urllib3.PoolManager(
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
            timeout=urllib3.Timeout(connect=5, read=15),
        )

    def is_available(self) -> bool:
        try:
            resp = self._http.request(
                "GET",
                "https://ifzq.gtimg.cn/appstock/app/kline/mkline?param=sh600519,m5,,1",
            )
            return resp.status == 200 and len(resp.data) > 100
        except Exception:
            return False

    def fetch_kline(
        self,
        code: str,
        start_date: str,
        end_date: str,
        period: str = "5",
    ) -> Optional[pd.DataFrame]:
        """
        腾讯 API 参数说明：
        - param=sh600519,m5,,320  → 上海 600519，5分钟线，最近 320 根
        - period_map: 1→m1, 5→m5, 15→m15, 30→m30, 60→m60
        """
        # 确定市场前缀
        code_str = str(code).zfill(6)
        if code_str.startswith(("6", "9")):
            market = "sh"
        else:
            market = "0" if code_str.startswith(("0", "3")) else "1"
            market = "sz" if code_str.startswith(("0", "3")) else "sh"

        period_key = f"m{period}"
        symbol = f"{market}{code_str}"

        # 腾讯 API 返回最近 N 根 bar，不按日期范围过滤
        url = f"https://ifzq.gtimg.cn/appstock/app/kline/mkline?param={symbol},{period_key},,800"

        try:
            resp = self._http.request("GET", url)
            if resp.status != 200:
                return None

            data = json.loads(resp.data)
            bars = data.get("data", {}).get(symbol, {}).get(period_key, [])
            if not bars:
                return None

            return self._bars_to_dataframe(code_str, bars)
        except Exception:
            return None


# ==================== Akshare 数据源 ====================

class AkshareSource(DataSource):
    """Akshare / 东方财富数据源 —— 功能全但依赖 push2his.eastmoney.com"""

    name = "akshare"

    def is_available(self) -> bool:
        try:
            import akshare as ak
            # 快速连通性测试：拉日线最近 1 条
            df = ak.stock_zh_a_hist(symbol="600519", period="daily",
                                    start_date="20250101", end_date="20250626", adjust="")
            return df is not None and len(df) > 0
        except Exception:
            return False

    def fetch_kline(
        self,
        code: str,
        start_date: str,
        end_date: str,
        period: str = "5",
    ) -> Optional[pd.DataFrame]:
        try:
            import akshare as ak

            code_str = str(code).zfill(6)
            df = ak.stock_zh_a_hist_min_em(
                symbol=code_str,
                start_date=start_date,
                end_date=end_date,
                period=period,
                adjust="",
            )
            if df is None or df.empty:
                return None

            # akshare 返回的列名可能是中文
            # 统一重命名
            col_map = {
                "时间": "trade_date", "开盘": "open", "收盘": "close",
                "最高": "high", "最低": "low", "涨跌幅": "pct_change",
                "涨跌额": "change", "成交量": "vol", "成交额": "amount",
                "振幅": "amplitude", "换手率": "exchange_rate",
            }
            # 只重命名存在的列
            rename_dict = {k: v for k, v in col_map.items() if k in df.columns}
            df = df.rename(columns=rename_dict)

            # 添加 ts_code
            df["ts_code"] = code_str

            # 格式化日期
            df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.strftime("%Y%m%d %H%M%S")

            # 确保数值类型
            for col in ["open", "high", "low", "close", "change", "pct_change", "vol", "amount", "amplitude"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

            if "exchange_rate" not in df.columns:
                df["exchange_rate"] = 0.0

            df = df.sort_values("trade_date", ascending=False).reset_index(drop=True)
            return df[self.STANDARD_COLUMNS]
        except Exception:
            return None


# ==================== 多源管理器 ====================

class MultiSourceManager:
    """
    多数据源管理器：按优先级尝试，自动 Fallback。

    用法:
        mgr = MultiSourceManager()
        df = mgr.fetch("600519")
    """

    def __init__(self, sources: Optional[list[DataSource]] = None) -> None:
        if sources is None:
            sources = [TencentSource(), AkshareSource()]
        self._sources = sources
        # 缓存可用性检查结果
        self._available: dict[str, bool] = {}

    def _check_available(self, source: DataSource) -> bool:
        if source.name not in self._available:
            try:
                self._available[source.name] = source.is_available()
            except Exception:
                self._available[source.name] = False
        return self._available[source.name]

    def fetch(
        self,
        code: str,
        start_date: str = "",
        end_date: str = "",
        period: str = "5",
        verbose: bool = True,
    ) -> Optional[pd.DataFrame]:
        """
        按优先级依次尝试各数据源，返回第一个成功的结果。
        """
        for source in self._sources:
            if not self._check_available(source):
                if verbose:
                    _safe_print(f"  [WARN] {source.name}: 不可用，跳过")
                continue

            if verbose:
                _safe_print(f"  -> 尝试 {source.name} ...")
            try:
                df = source.fetch_kline(code, start_date, end_date, period)
                if df is not None and not df.empty:
                    if verbose:
                        _safe_print(f"  [OK] {source.name}: 获取 {len(df)} 条数据")
                    return df
                else:
                    if verbose:
                        _safe_print(f"  [WARN] {source.name}: 返回空数据")
            except Exception as e:
                if verbose:
                    _safe_print(f"  [FAIL] {source.name}: {e}")

        if verbose:
            _safe_print(f"  [FAIL] 所有数据源均失败")
        return None


# ==================== 便捷函数 ====================

# 全局单例
_global_manager: Optional[MultiSourceManager] = None


def get_manager() -> MultiSourceManager:
    global _global_manager
    if _global_manager is None:
        _global_manager = MultiSourceManager()
    return _global_manager


def fetch_stock_data(code: str, **kwargs) -> Optional[pd.DataFrame]:
    """便捷函数：从多源获取股票 K 线数据"""
    return get_manager().fetch(code, **kwargs)
