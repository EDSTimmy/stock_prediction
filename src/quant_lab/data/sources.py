"""多源多周期 A 股行情适配器（支持 1d / 60m / 30m / 15m，BaoStock + 腾讯 + Akshare 三源容错）。

统一输出按 `date` 严格升序排列的标准 DataFrame：
`["date", "open", "high", "low", "close", "volume", "amount", "pct_chg", "turn", "pe_ttm", "pb_mrq"]`
其中：
- `1d` 日线：`date` 格式 `YYYY-MM-DD`
- `60m / 30m / 15m` 分钟/小时线：`date` 格式 `YYYY-MM-DD HH:MM`
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd
import requests

from .symbol_utils import format_baostock_code, format_tencent_code, infer_market

logger = logging.getLogger("quant_lab.data.sources")

STANDARD_COLUMNS = [
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "pct_chg",
    "turn",
    "pe_ttm",
    "pb_mrq",
]

VALID_TIMEFRAMES = ("15m", "30m", "60m", "1d")
_BS_FREQ_MAP = {"1d": "d", "60m": "60", "30m": "30", "15m": "15"}
_NUMERIC_COLS = [c for c in STANDARD_COLUMNS if c != "date"]


def normalize_timeframe(timeframe: str | None) -> str:
    """规范化时间周期标识，支持 `1d/d/day`、`60m/60/1h`、`30m/30`、`15m/15`。"""
    raw = str(timeframe or "1d").strip().lower()
    mapping = {
        "d": "1d",
        "day": "1d",
        "daily": "1d",
        "1d": "1d",
        "60": "60m",
        "60m": "60m",
        "1h": "60m",
        "h": "60m",
        "30": "30m",
        "30m": "30m",
        "15": "15m",
        "15m": "15m",
    }
    if raw not in mapping:
        raise ValueError(f"不支持的时间周期: '{timeframe}'，可选 {VALID_TIMEFRAMES}")
    return mapping[raw]


def _format_bs_time_col(time_series: pd.Series, date_series: pd.Series) -> pd.Series:
    """将 BaoStock 分钟线 17 位 time（如 `20261225150000000`）解析为 `YYYY-MM-DD HH:MM`。"""
    out = []
    for t_raw, d_raw in zip(time_series.astype(str), date_series.astype(str)):
        digits = "".join(ch for ch in t_raw if ch.isdigit())
        if len(digits) >= 12:
            out.append(f"{digits[0:4]}-{digits[4:6]}-{digits[6:8]} {digits[8:10]}:{digits[10:12]}")
        else:
            out.append(d_raw)
    return pd.Series(out, index=time_series.index)


@dataclass
class FetchResult:
    """单只标的抓取结果封装。"""

    code: str
    market: str
    name: str
    source: str
    df: pd.DataFrame
    timeframe: str = "1d"
    note: str = ""


def clean_kline_df(df: pd.DataFrame | None, timeframe: str = "1d") -> pd.DataFrame:
    """清洗并标准化日线或分钟/小时线 DataFrame，保证时间升序、无异常停牌零值。"""
    if df is None or df.empty:
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    tf = normalize_timeframe(timeframe)
    out = df.copy()
    for col in STANDARD_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan

    out = out[STANDARD_COLUMNS]
    dt_parsed = pd.to_datetime(out["date"], errors="coerce")
    fmt = "%Y-%m-%d" if tf == "1d" else "%Y-%m-%d %H:%M"
    out["date"] = dt_parsed.dt.strftime(fmt)
    out = out.dropna(subset=["date"])

    for col in _NUMERIC_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # 剔除无效价格与停牌零成交行
    out = out[(out["close"] > 0) & (out["open"] > 0) & (out["high"] > 0) & (out["low"] > 0)]
    out = out[(out["volume"].isna()) | (out["volume"] > 0)]
    out = out.drop_duplicates(subset=["date"], keep="last")
    out = out.sort_values("date", ascending=True).reset_index(drop=True)

    if out.empty:
        return out

    # 修复 high/low 异常倒挂
    out["high"] = out[["open", "high", "low", "close"]].max(axis=1)
    out["low"] = out[["open", "high", "low", "close"]].min(axis=1)

    # 补齐缺失涨跌幅（%）
    calc_pct = out["close"].pct_change() * 100.0
    mask_pct = out["pct_chg"].isna()
    out.loc[mask_pct, "pct_chg"] = calc_pct.loc[mask_pct]
    out["pct_chg"] = out["pct_chg"].fillna(0.0)

    # 成交额若缺失则用均价 * 成交量估算
    typ_price = (out["high"] + out["low"] + out["close"]) / 3.0
    est_amount = typ_price * out["volume"].fillna(0.0)
    out["amount"] = out["amount"].fillna(est_amount)
    out["volume"] = out["volume"].fillna(0.0)
    return out.reset_index(drop=True)


def _split_date_windows(start_date: str, end_date: str, max_days: int = 720) -> list[tuple[str, str]]:
    """将跨度较长的起止日期拆分为多个子区间。"""
    s = dt.datetime.strptime(start_date, "%Y-%m-%d").date()
    e = dt.datetime.strptime(end_date, "%Y-%m-%d").date()
    if s > e:
        return []
    windows: list[tuple[str, str]] = []
    cur = s
    while cur <= e:
        nxt = min(cur + dt.timedelta(days=max_days), e)
        windows.append((cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
        cur = nxt + dt.timedelta(days=1)
    return windows


class BaoStockSource:
    """BaoStock 免费多周期数据源（支持 1d/60m/30m/15m 前复权，日线含换手率与 PE/PB）。"""

    name = "baostock"

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._session_depth = 0
        self._logged_in = False

    def _login_locked(self) -> bool:
        if self._logged_in:
            return True
        import baostock as bs

        lg = bs.login()
        if str(lg.error_code) == "0":
            self._logged_in = True
            return True
        logger.warning("BaoStock 登录失败: %s %s", lg.error_code, lg.error_msg)
        return False

    def _logout_locked(self) -> None:
        if not self._logged_in:
            return
        try:
            import baostock as bs

            bs.logout()
        except Exception:
            pass
        finally:
            self._logged_in = False

    @contextmanager
    def session(self) -> Iterator[BaoStockSource]:
        """复用 BaoStock 全局连接会话，避免批量抓取频繁重登被踢。"""
        with self._lock:
            self._session_depth += 1
            try:
                self._login_locked()
                yield self
            finally:
                self._session_depth -= 1
                if self._session_depth <= 0:
                    self._session_depth = 0
                    self._logout_locked()

    def fetch(
        self,
        code: str,
        market: str,
        start_date: str,
        end_date: str,
        is_index: bool = False,
        timeframe: str = "1d",
    ) -> tuple[pd.DataFrame, str]:
        """拉取单只股票或指数指定周期历史 K 线。"""
        tf = normalize_timeframe(timeframe)
        if market == "bj" and not is_index:
            return pd.DataFrame(columns=STANDARD_COLUMNS), ""
        if is_index and tf != "1d":
            # BaoStock 不提供分钟级指数 K 线
            return pd.DataFrame(columns=STANDARD_COLUMNS), ""

        bs_code = format_baostock_code(code, market)
        bs_freq = _BS_FREQ_MAP[tf]
        if tf == "1d":
            fields = "date,open,high,low,close,volume,amount,pctChg"
            if not is_index:
                fields += ",turn,peTTM,pbMRQ"
        else:
            fields = "date,time,open,high,low,close,volume,amount"
        adjustflag = "3" if is_index else "2"  # 2=前复权

        with self._lock:
            auto_logout = self._session_depth == 0
            try:
                if not self._login_locked():
                    return pd.DataFrame(columns=STANDARD_COLUMNS), ""
                import baostock as bs

                rs = bs.query_history_k_data_plus(
                    bs_code,
                    fields,
                    start_date=start_date,
                    end_date=end_date,
                    frequency=bs_freq,
                    adjustflag=adjustflag,
                )
                if str(rs.error_code) != "0":
                    logger.warning("BaoStock 查询 %s (%s) 失败: %s %s", bs_code, tf, rs.error_code, rs.error_msg)
                    self._logout_locked()
                    if self._login_locked():
                        rs = bs.query_history_k_data_plus(
                            bs_code,
                            fields,
                            start_date=start_date,
                            end_date=end_date,
                            frequency=bs_freq,
                            adjustflag=adjustflag,
                        )
                    if str(rs.error_code) != "0":
                        return pd.DataFrame(columns=STANDARD_COLUMNS), ""

                rows: list[list[str]] = []
                while rs.next():
                    rows.append(rs.get_row_data())

                if not rows:
                    return pd.DataFrame(columns=STANDARD_COLUMNS), ""

                raw_df = pd.DataFrame(rows, columns=rs.fields)
                if tf != "1d" and "time" in raw_df.columns:
                    raw_df["date"] = _format_bs_time_col(raw_df["time"], raw_df["date"])
                    raw_df = raw_df.drop(columns=["time"])
                raw_df = raw_df.rename(
                    columns={"pctChg": "pct_chg", "peTTM": "pe_ttm", "pbMRQ": "pb_mrq"}
                )
                return clean_kline_df(raw_df, timeframe=tf), ""
            except Exception as exc:
                logger.warning("BaoStock 异常 %s (%s): %s", bs_code, tf, exc)
                return pd.DataFrame(columns=STANDARD_COLUMNS), ""
            finally:
                if auto_logout:
                    self._logout_locked()

    def fetch_stock_basic_name(self, code: str, market: str) -> str:
        bs_code = format_baostock_code(code, market)
        with self._lock:
            auto_logout = self._session_depth == 0
            try:
                if not self._login_locked():
                    return ""
                import baostock as bs

                rs = bs.query_stock_basic(code=bs_code)
                if str(rs.error_code) == "0" and rs.next():
                    row = dict(zip(rs.fields, rs.get_row_data()))
                    return str(row.get("code_name", "")).strip()
                return ""
            except Exception:
                return ""
            finally:
                if auto_logout:
                    self._logout_locked()

    def fetch_all_stocks(self) -> list[dict[str, str]]:
        import baostock as bs

        with self._lock:
            auto_logout = self._session_depth == 0
            try:
                if not self._login_locked():
                    return []
                rs = bs.query_stock_basic()
                if str(rs.error_code) != "0":
                    return []
                items: list[dict[str, str]] = []
                while rs.next():
                    row = dict(zip(rs.fields, rs.get_row_data()))
                    if str(row.get("type")) != "1":
                        continue
                    bs_code = str(row.get("code", ""))
                    if "." not in bs_code:
                        continue
                    market, code6 = bs_code.split(".", 1)
                    if market not in {"sh", "sz", "bj"} or len(code6) != 6:
                        continue
                    items.append(
                        {
                            "code": code6,
                            "market": market,
                            "name": str(row.get("code_name", "")).strip(),
                        }
                    )
                return items
            except Exception as exc:
                logger.warning("BaoStock 获取股票列表失败: %s", exc)
                return []
            finally:
                if auto_logout:
                    self._logout_locked()


class TencentDailySource:
    """腾讯财经前复权日线及分钟/小时线兜底接口。"""

    name = "tencent"
    _DAILY_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
    _MIN_URL = "https://ifzq.gtimg.cn/appstock/app/kline/mkline"

    def __init__(self, timeout: int = 20, retries: int = 2) -> None:
        self.timeout = timeout
        self.retries = retries
        self._http = requests.Session()
        self._http.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                )
            }
        )

    def _request_window(
        self, symbol: str, start_date: str, end_date: str, is_index: bool
    ) -> tuple[list[list], str]:
        fq = "" if is_index else "qfq"
        params = {"param": f"{symbol},day,{start_date},{end_date},640,{fq}"}
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                resp = self._http.get(self._DAILY_URL, params=params, timeout=self.timeout)
                if resp.status_code != 200:
                    time.sleep(0.3 * (attempt + 1))
                    continue
                payload = json.loads(resp.text)
                node = (payload.get("data") or {}).get(symbol) or {}
                bars = node.get("day") if is_index else (node.get("qfqday") or node.get("day"))
                bars = bars or []
                name = ""
                qt = node.get("qt") or {}
                qt_arr = qt.get(symbol)
                if isinstance(qt_arr, list) and len(qt_arr) > 1:
                    name = str(qt_arr[1]).strip()
                return bars, name
            except Exception as exc:
                last_err = exc
                time.sleep(0.3 * (attempt + 1))
        if last_err:
            logger.debug("腾讯日线请求失败 %s [%s~%s]: %s", symbol, start_date, end_date, last_err)
        return [], ""

    def _fetch_minute(self, symbol: str, tf: str) -> tuple[pd.DataFrame, str]:
        period_key = f"m{tf.rstrip('m')}"
        params = {"param": f"{symbol},{period_key},,800"}
        try:
            resp = self._http.get(self._MIN_URL, params=params, timeout=self.timeout)
            if resp.status_code != 200:
                return pd.DataFrame(columns=STANDARD_COLUMNS), ""
            payload = json.loads(resp.text)
            node = (payload.get("data") or {}).get(symbol) or {}
            bars = node.get(period_key) or []
            name = ""
            qt = node.get("qt") or {}
            qt_arr = qt.get(symbol)
            if isinstance(qt_arr, list) and len(qt_arr) > 1:
                name = str(qt_arr[1]).strip()

            rows = []
            for bar in bars:
                if not bar or len(bar) < 6:
                    continue
                raw_t = str(bar[0])
                if len(raw_t) == 12:
                    d_str = f"{raw_t[:4]}-{raw_t[4:6]}-{raw_t[6:8]} {raw_t[8:10]}:{raw_t[10:12]}"
                else:
                    continue
                vol_shares = float(bar[5]) * 100.0
                open_p, close_p, high_p, low_p = float(bar[1]), float(bar[2]), float(bar[3]), float(bar[4])
                rows.append(
                    {
                        "date": d_str,
                        "open": open_p,
                        "high": high_p,
                        "low": low_p,
                        "close": close_p,
                        "volume": vol_shares,
                        "amount": round(((high_p + low_p + close_p) / 3.0) * vol_shares, 2),
                        "pct_chg": np.nan,
                        "turn": np.nan,
                        "pe_ttm": np.nan,
                        "pb_mrq": np.nan,
                    }
                )
            return clean_kline_df(pd.DataFrame(rows), timeframe=tf), name
        except Exception as exc:
            logger.debug("腾讯分钟线请求失败 %s (%s): %s", symbol, tf, exc)
            return pd.DataFrame(columns=STANDARD_COLUMNS), ""

    def fetch(
        self,
        code: str,
        market: str,
        start_date: str,
        end_date: str,
        is_index: bool = False,
        timeframe: str = "1d",
    ) -> tuple[pd.DataFrame, str]:
        tf = normalize_timeframe(timeframe)
        symbol = format_tencent_code(code, market)
        if tf != "1d":
            return self._fetch_minute(symbol, tf)

        windows = _split_date_windows(start_date, end_date, max_days=700)
        all_rows: list[dict] = []
        stock_name = ""

        for w_start, w_end in windows:
            bars, name = self._request_window(symbol, w_start, w_end, is_index=is_index)
            if name and not stock_name:
                stock_name = name
            for bar in bars:
                if not bar or len(bar) < 6:
                    continue
                try:
                    vol_shares = float(bar[5]) * 100.0
                    open_p, close_p, high_p, low_p = float(bar[1]), float(bar[2]), float(bar[3]), float(bar[4])
                    all_rows.append(
                        {
                            "date": str(bar[0]),
                            "open": open_p,
                            "high": high_p,
                            "low": low_p,
                            "close": close_p,
                            "volume": vol_shares,
                            "amount": round(((high_p + low_p + close_p) / 3.0) * vol_shares, 2),
                            "pct_chg": np.nan,
                            "turn": np.nan,
                            "pe_ttm": np.nan,
                            "pb_mrq": np.nan,
                        }
                    )
                except (TypeError, ValueError):
                    continue
            time.sleep(0.08)

        if not all_rows:
            return pd.DataFrame(columns=STANDARD_COLUMNS), stock_name
        return clean_kline_df(pd.DataFrame(all_rows), timeframe="1d"), stock_name


class AkshareSource:
    """Akshare（东方财富）前复权多周期兜底源。"""

    name = "akshare"

    def fetch(
        self,
        code: str,
        market: str,
        start_date: str,
        end_date: str,
        is_index: bool = False,
        timeframe: str = "1d",
    ) -> tuple[pd.DataFrame, str]:
        tf = normalize_timeframe(timeframe)
        try:
            import akshare as ak
        except ImportError:
            return pd.DataFrame(columns=STANDARD_COLUMNS), ""

        try:
            if tf == "1d":
                s, e = start_date.replace("-", ""), end_date.replace("-", "")
                if is_index:
                    raw = ak.index_zh_a_hist(symbol=code, period="daily", start_date=s, end_date=e)
                else:
                    raw = ak.stock_zh_a_hist(symbol=code, period="daily", start_date=s, end_date=e, adjust="qfq")
            else:
                if is_index:
                    return pd.DataFrame(columns=STANDARD_COLUMNS), ""
                raw = ak.stock_zh_a_hist_min_em(
                    symbol=code,
                    start_date=f"{start_date} 09:30:00",
                    end_date=f"{end_date} 15:00:00",
                    period=tf.rstrip("m"),
                    adjust="qfq",
                )
            if raw is None or raw.empty:
                return pd.DataFrame(columns=STANDARD_COLUMNS), ""
            col_map = {
                "日期": "date",
                "时间": "date",
                "开盘": "open",
                "收盘": "close",
                "最高": "high",
                "最低": "low",
                "成交量": "volume",
                "成交额": "amount",
                "涨跌幅": "pct_chg",
                "换手率": "turn",
            }
            df = raw.rename(columns=col_map)
            if "volume" in df.columns:
                df["volume"] = pd.to_numeric(df["volume"], errors="coerce") * 100.0
            return clean_kline_df(df, timeframe=tf), ""
        except Exception as exc:
            logger.debug("Akshare 获取 %s.%s (%s) 失败: %s", code, market, tf, exc)
            return pd.DataFrame(columns=STANDARD_COLUMNS), ""


class MultiSourceFetcher:
    """三源自动容错与复权一致性校验融合拉取器（支持 1d / 60m / 30m / 15m）。"""

    def __init__(
        self,
        priority: list[str] | None = None,
        timeout: int = 20,
        retries: int = 2,
        continuity_tol: float = 0.01,
    ) -> None:
        self.priority = priority or ["baostock", "tencent", "akshare"]
        self.continuity_tol = continuity_tol
        self.baostock = BaoStockSource()
        self.tencent = TencentDailySource(timeout=timeout, retries=retries)
        self.akshare = AkshareSource()
        self._sources = {
            "baostock": self.baostock,
            "tencent": self.tencent,
            "akshare": self.akshare,
        }

    @contextmanager
    def batch_session(self) -> Iterator[MultiSourceFetcher]:
        with self.baostock.session():
            yield self

    def fetch(
        self,
        code: str,
        market: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        is_index: bool = False,
        lookback_years: float = 5,
        timeframe: str = "1d",
    ) -> FetchResult:
        tf = normalize_timeframe(timeframe)
        code6 = str(code).zfill(6)
        mkt = (market or infer_market(code6)).lower()
        today = dt.date.today()
        end_str = end_date or today.strftime("%Y-%m-%d")
        start_str = start_date or (today - dt.timedelta(days=int(lookback_years * 365 + 45))).strftime("%Y-%m-%d")

        order = list(self.priority)
        if mkt == "bj" and not is_index:
            order = [s for s in ["tencent", "akshare", "baostock"] if s in self._sources]

        best_df = pd.DataFrame(columns=STANDARD_COLUMNS)
        best_src = ""
        stock_name = ""
        note = ""

        for src_name in order:
            src = self._sources.get(src_name)
            if src is None:
                continue
            df, name = src.fetch(code6, mkt, start_str, end_str, is_index=is_index, timeframe=tf)
            if name and not stock_name:
                stock_name = name
            if df.empty:
                continue
            best_df = df
            best_src = src_name
            break

        if best_df.empty:
            return FetchResult(
                code=code6,
                market=mkt,
                name=stock_name,
                source="none",
                df=best_df,
                timeframe=tf,
                note="所有数据源均未返回有效 K 线数据",
            )

        # 日线滞后补齐（仅日线做跨源增量拼接，校验复权连续性）
        if tf == "1d" and best_src == "baostock":
            last_date = dt.datetime.strptime(best_df["date"].iloc[-1], "%Y-%m-%d").date()
            end_dt = dt.datetime.strptime(end_str, "%Y-%m-%d").date()
            if (end_dt - last_date).days >= 1:
                tail_start = (last_date - dt.timedelta(days=10)).strftime("%Y-%m-%d")
                tail_df, t_name = self.tencent.fetch(code6, mkt, tail_start, end_str, is_index=is_index, timeframe="1d")
                if t_name and not stock_name:
                    stock_name = t_name
                if not tail_df.empty and tail_df["date"].iloc[-1] > best_df["date"].iloc[-1]:
                    merged, merge_note = self._try_merge_tail(best_df, tail_df)
                    if merged is not None:
                        best_df = merged
                        best_src = "baostock+tencent"
                        note = merge_note
                    else:
                        full_t, t_name2 = self.tencent.fetch(
                            code6, mkt, start_str, end_str, is_index=is_index, timeframe="1d"
                        )
                        if t_name2 and not stock_name:
                            stock_name = t_name2
                        if len(full_t) >= int(len(best_df) * 0.85):
                            best_df = full_t
                            best_src = "tencent"
                            note = "跨源复权口径差异>1%，已切换为统一腾讯前复权口径"
                        else:
                            note = merge_note

        if not stock_name and not is_index:
            _, t_name = self.tencent._request_window(
                format_tencent_code(code6, mkt),
                (today - dt.timedelta(days=10)).strftime("%Y-%m-%d"),
                end_str,
                is_index=False,
            )
            stock_name = t_name or self.baostock.fetch_stock_basic_name(code6, mkt)

        return FetchResult(
            code=code6,
            market=mkt,
            name=stock_name or code6,
            source=best_src,
            df=best_df,
            timeframe=tf,
            note=note,
        )

    def _try_merge_tail(self, base_df: pd.DataFrame, tail_df: pd.DataFrame) -> tuple[pd.DataFrame | None, str]:
        overlap = base_df[["date", "close"]].merge(tail_df[["date", "close"]], on="date", suffixes=("_base", "_tail"))
        if overlap.empty:
            return None, "无重叠日期可用于校验复权口径"

        last_ov = overlap.iloc[-1]
        base_c = float(last_ov["close_base"])
        tail_c = float(last_ov["close_tail"])
        if base_c <= 0:
            return None, "基准收盘价异常"

        rel_diff = abs(tail_c - base_c) / base_c
        if rel_diff > self.continuity_tol:
            return None, f"重叠日 {last_ov['date']} 复权价差 {rel_diff * 100:.2f}% 超过阈值，跳过拼接"

        new_rows = tail_df[tail_df["date"] > base_df["date"].iloc[-1]].copy()
        if new_rows.empty:
            return base_df, ""

        merged = pd.concat([base_df, new_rows], ignore_index=True)
        merged = clean_kline_df(merged, timeframe="1d")
        return merged, f"增量补齐 {len(new_rows)} 条最新交易日（误差 {rel_diff * 100:.3f}%）"
