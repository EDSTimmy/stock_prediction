"""多周期股票数据本地持久化、元数据索引与批量抓取调度器。"""

from __future__ import annotations

import datetime as dt
import json
import logging
import threading
from pathlib import Path
from typing import Callable

import pandas as pd

from quant_lab.config import AppConfig, ensure_directories

from .catalog import StockCatalog, get_sector
from .sources import MultiSourceFetcher, clean_kline_df, normalize_timeframe
from .symbol_utils import normalize_symbol

logger = logging.getLogger("quant_lab.data.fetcher")


class MarketDataFetcher:
    """统一管理 `1d / 60m / 30m / 15m` 多周期本地 CSV 行情、元数据与股票目录。"""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        ensure_directories(cfg)
        self.raw_dir: Path = cfg.paths.raw_dir
        self.data_dir: Path = cfg.paths.data_dir
        self.catalog = StockCatalog(cfg.paths.stock_catalog)
        self.multi = MultiSourceFetcher(
            priority=cfg.data.source_priority,
            timeout=cfg.data.request_timeout,
            retries=cfg.data.request_retries,
            continuity_tol=cfg.data.continuity_tol,
        )
        self._meta_lock = threading.Lock()
        self._meta_cache: dict[str, dict[str, dict]] = {}

    def _tf_dir(self, timeframe: str = "1d") -> Path:
        tf = normalize_timeframe(timeframe)
        d = self.raw_dir / tf
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _metadata_path(self, timeframe: str = "1d") -> Path:
        tf = normalize_timeframe(timeframe)
        return self.data_dir / f"metadata_{tf}.json"

    def _get_meta(self, timeframe: str = "1d") -> dict[str, dict]:
        tf = normalize_timeframe(timeframe)
        if tf in self._meta_cache:
            return self._meta_cache[tf]
        p = self._metadata_path(tf)
        if not p.exists() and tf == "1d" and self.cfg.paths.metadata.exists():
            p = self.cfg.paths.metadata
        data: dict[str, dict] = {}
        if p.exists():
            try:
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            except Exception as exc:
                logger.warning("读取 %s 失败: %s", p.name, exc)
        self._meta_cache[tf] = data
        return data

    def _save_meta(self, timeframe: str = "1d") -> None:
        tf = normalize_timeframe(timeframe)
        with self._meta_lock:
            meta = self._get_meta(tf)
            p = self._metadata_path(tf)
            p.parent.mkdir(parents=True, exist_ok=True)
            txt = json.dumps(meta, ensure_ascii=False, indent=2)
            p.write_text(txt, encoding="utf-8")
            if tf == "1d":
                self.cfg.paths.metadata.write_text(txt, encoding="utf-8")

    @property
    def index_code(self) -> str:
        code6, _ = normalize_symbol(self.cfg.data.market_index)
        return code6

    @property
    def index_csv_path(self) -> Path:
        p = self._tf_dir("1d") / f"index_{self.index_code}.csv"
        if not p.exists():
            legacy = self.raw_dir / f"index_{self.index_code}.csv"
            if legacy.exists():
                return legacy
        return p

    def stock_csv_path(self, code: str, timeframe: str = "1d") -> Path:
        tf = normalize_timeframe(timeframe)
        code6, _ = normalize_symbol(code)
        p = self._tf_dir(tf) / f"{code6}.csv"
        if not p.exists() and tf == "1d":
            legacy = self.raw_dir / f"{code6}.csv"
            if legacy.exists():
                return legacy
        return p

    def _default_years(self, timeframe: str) -> float:
        tf = normalize_timeframe(timeframe)
        return float(self.cfg.data.timeframe_lookback_years.get(tf, self.cfg.data.lookback_years))

    def read_stock_list_file(self) -> list[tuple[str, str]]:
        p = self.cfg.paths.stock_list
        if not p.exists():
            return []
        items: list[tuple[str, str]] = []
        seen: set[str] = set()
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            code6, market = normalize_symbol(s)
            if code6 not in seen:
                seen.add(code6)
                items.append((code6, market))
        return items

    def refresh_catalog(self) -> int:
        items = self.multi.baostock.fetch_all_stocks()
        if not items:
            logger.warning("全市场目录拉取为空，保留现有目录（%d 只）", self.catalog.size())
            return self.catalog.size()
        self.catalog.bulk_update(items)
        return self.catalog.size()

    def fetch_market_index(self, lookback_years: float | None = None) -> dict:
        code6, market = normalize_symbol(self.cfg.data.market_index)
        years = lookback_years or self._default_years("1d")
        res = self.multi.fetch(code6, market=market, is_index=True, lookback_years=years, timeframe="1d")
        if res.df.empty:
            raise RuntimeError(f"未能获取基准指数 {code6}.{market.upper()} 行情数据")
        res.df.to_csv(self._tf_dir("1d") / f"index_{self.index_code}.csv", index=False)
        return {
            "code": code6,
            "market": market,
            "name": "沪深300" if code6 == "000300" else (res.name or code6),
            "source": res.source,
            "rows": int(len(res.df)),
            "start_date": str(res.df["date"].iloc[0]),
            "end_date": str(res.df["date"].iloc[-1]),
            "updated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "note": res.note,
        }

    def fetch_single_stock(
        self,
        raw_code: str,
        lookback_years: float | None = None,
        timeframe: str = "1d",
    ) -> dict:
        tf = normalize_timeframe(timeframe)
        code6, market = normalize_symbol(raw_code)
        years = lookback_years if lookback_years is not None else self._default_years(tf)
        res = self.multi.fetch(code6, market=market, is_index=False, lookback_years=years, timeframe=tf)
        if res.df.empty:
            return {
                "ok": False,
                "code": code6,
                "market": market,
                "timeframe": tf,
                "name": self.catalog.get_name(code6),
                "source": "none",
                "rows": 0,
                "error": res.note or f"所有数据源均无法获取该股票 {tf} 行情",
            }

        df = res.df
        out_path = self._tf_dir(tf) / f"{code6}.csv"
        df.to_csv(out_path, index=False)
        name = res.name if res.name and res.name != code6 else self.catalog.get_name(code6)
        self.catalog.upsert(code6, name, market=market, persist=False)

        last_row = df.iloc[-1]
        entry = {
            "code": code6,
            "market": market,
            "timeframe": tf,
            "name": name,
            "sector": get_sector(code6),
            "source": res.source,
            "rows": int(len(df)),
            "start_date": str(df["date"].iloc[0]),
            "end_date": str(last_row["date"]),
            "last_close": round(float(last_row["close"]), 3),
            "last_pct_chg": round(float(last_row["pct_chg"]), 3),
            "updated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "note": res.note,
        }
        with self._meta_lock:
            self._get_meta(tf)[code6] = entry
        return {"ok": True, **entry}

    def fetch_batch(
        self,
        codes: list[str],
        lookback_years: float | None = None,
        include_index: bool = True,
        timeframe: str = "1d",
        progress_callback: Callable[[dict], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict:
        tf = normalize_timeframe(timeframe)
        years = lookback_years if lookback_years is not None else self._default_years(tf)
        normalized: list[tuple[str, str]] = []
        seen: set[str] = set()
        for raw in codes:
            try:
                c6, mkt = normalize_symbol(raw)
                if c6 not in seen:
                    seen.add(c6)
                    normalized.append((c6, mkt))
            except ValueError as exc:
                if progress_callback:
                    progress_callback({"type": "log", "level": "warning", "message": f"跳过非法代码 '{raw}': {exc}"})

        need_idx = include_index and (tf == "1d" or not self.index_csv_path.exists())
        total = len(normalized) + (1 if need_idx else 0)
        done = 0
        success: list[dict] = []
        failed: list[dict] = []

        with self.multi.batch_session():
            if need_idx:
                if progress_callback:
                    progress_callback(
                        {
                            "type": "progress",
                            "current": done,
                            "total": total,
                            "code": self.index_code,
                            "message": f"正在抓取大盘基准指数 {self.index_code}（沪深300 日线）...",
                        }
                    )
                try:
                    idx_info = self.fetch_market_index(lookback_years=max(5.0, years))
                    done += 1
                    if progress_callback:
                        progress_callback(
                            {
                                "type": "progress",
                                "current": done,
                                "total": total,
                                "code": idx_info["code"],
                                "source": idx_info["source"],
                                "message": (
                                    f"基准指数 {idx_info['code']} 完成：{idx_info['rows']} 条 "
                                    f"[{idx_info['start_date']} ~ {idx_info['end_date']}] ({idx_info['source']})"
                                ),
                            }
                        )
                except Exception as exc:
                    done += 1
                    if progress_callback:
                        progress_callback({"type": "log", "level": "warning", "message": f"基准指数抓取失败: {exc}"})

            for code6, market in normalized:
                if cancel_event and cancel_event.is_set():
                    if progress_callback:
                        progress_callback({"type": "log", "level": "warning", "message": "抓取任务已取消"})
                    break

                name_hint = self.catalog.get_name(code6)
                if progress_callback:
                    progress_callback(
                        {
                            "type": "progress",
                            "current": done,
                            "total": total,
                            "code": code6,
                            "message": f"[{tf}] 正在抓取 {code6}.{market.upper()} ({name_hint})...",
                        }
                    )

                res = self.fetch_single_stock(f"{market}{code6}", lookback_years=years, timeframe=tf)
                done += 1
                if res.get("ok"):
                    success.append(res)
                    msg = (
                        f"✔ [{tf}] {res['code']} {res['name']}: {res['rows']} 条 "
                        f"[{res['start_date']} ~ {res['end_date']}] · {res['source']}"
                    )
                    if res.get("note"):
                        msg += f"（{res['note']}）"
                else:
                    failed.append(res)
                    msg = f"✘ [{tf}] {res['code']} {res['name']}: 失败 - {res.get('error', '未知错误')}"

                if progress_callback:
                    progress_callback(
                        {
                            "type": "progress",
                            "current": done,
                            "total": total,
                            "code": code6,
                            "ok": bool(res.get("ok")),
                            "source": res.get("source", "none"),
                            "message": msg,
                        }
                    )

        self._save_meta(tf)
        self.catalog.save()
        return {
            "timeframe": tf,
            "total": len(normalized),
            "success_count": len(success),
            "failed_count": len(failed),
            "success": success,
            "failed": failed,
        }

    def load_market_index_df(self) -> pd.DataFrame | None:
        if not self.index_csv_path.exists():
            return None
        try:
            return clean_kline_df(pd.read_csv(self.index_csv_path), timeframe="1d")
        except Exception:
            return None

    def load_stock_df(self, code: str, timeframe: str = "1d") -> pd.DataFrame:
        tf = normalize_timeframe(timeframe)
        p = self.stock_csv_path(code, timeframe=tf)
        if not p.exists():
            raise FileNotFoundError(f"本地未找到股票 {code} 的 {tf} 行情数据，请先在数据页面抓取")
        df = clean_kline_df(pd.read_csv(p), timeframe=tf)
        if df.empty:
            raise ValueError(f"股票 {code} 的本地 {tf} 数据为空或无效")
        return df

    def load_all_local_dfs(self, timeframe: str = "1d", symbols: list[str] | None = None) -> dict[str, pd.DataFrame]:
        """批量加载本地指定周期的全部或选定股票 DataFrame。"""
        tf = normalize_timeframe(timeframe)
        chosen = symbols or [s["code"] for s in self.list_local_stocks(timeframe=tf)]
        out: dict[str, pd.DataFrame] = {}
        for raw in chosen:
            try:
                c6, _ = normalize_symbol(raw)
                out[c6] = self.load_stock_df(c6, timeframe=tf)
            except Exception:
                continue
        return out

    def list_local_stocks(self, timeframe: str = "1d") -> list[dict]:
        tf = normalize_timeframe(timeframe)
        target_dir = self._tf_dir(tf)
        csv_paths = list(sorted(target_dir.glob("*.csv")))
        if not csv_paths and tf == "1d":
            csv_paths = list(sorted(self.raw_dir.glob("*.csv")))

        meta_map = self._get_meta(tf)
        items: list[dict] = []
        for csv_path in csv_paths:
            if csv_path.stem.startswith("index_"):
                continue
            code6 = csv_path.stem.zfill(6)
            meta = meta_map.get(code6)
            if meta is None:
                try:
                    df = clean_kline_df(pd.read_csv(csv_path), timeframe=tf)
                    if df.empty:
                        continue
                    last = df.iloc[-1]
                    _, mkt = normalize_symbol(code6)
                    meta = {
                        "code": code6,
                        "market": mkt,
                        "timeframe": tf,
                        "name": self.catalog.get_name(code6),
                        "sector": get_sector(code6),
                        "source": "local",
                        "rows": int(len(df)),
                        "start_date": str(df["date"].iloc[0]),
                        "end_date": str(last["date"]),
                        "last_close": round(float(last["close"]), 3),
                        "last_pct_chg": round(float(last["pct_chg"]), 3),
                        "updated_at": dt.datetime.fromtimestamp(csv_path.stat().st_mtime).strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "note": "",
                    }
                except Exception:
                    continue
            else:
                meta = dict(meta)
                meta["timeframe"] = tf
                meta.setdefault("sector", get_sector(code6))
                if not meta.get("name") or meta["name"] == code6:
                    meta["name"] = self.catalog.get_name(code6)
            items.append(meta)
        items.sort(key=lambda x: x["code"])
        return items

    def delete_stock(self, code: str, timeframe: str = "1d") -> bool:
        tf = normalize_timeframe(timeframe)
        code6, _ = normalize_symbol(code)
        p = self.stock_csv_path(code6, timeframe=tf)
        removed = False
        if p.exists():
            p.unlink()
            removed = True
        with self._meta_lock:
            meta = self._get_meta(tf)
            if code6 in meta:
                del meta[code6]
                removed = True
        self._save_meta(tf)
        return removed

    def get_kline_with_ma(self, code: str, limit: int = 240, timeframe: str = "1d") -> dict:
        tf = normalize_timeframe(timeframe)
        code6, market = normalize_symbol(code)
        df = self.load_stock_df(code6, timeframe=tf)
        df["ma5"] = df["close"].rolling(5, min_periods=1).mean()
        df["ma20"] = df["close"].rolling(20, min_periods=1).mean()
        df["ma60"] = df["close"].rolling(60, min_periods=1).mean()
        sub = df.tail(max(10, min(limit, len(df)))).reset_index(drop=True)

        bars = [
            {
                "date": str(r["date"]),
                "open": round(float(r["open"]), 3),
                "close": round(float(r["close"]), 3),
                "low": round(float(r["low"]), 3),
                "high": round(float(r["high"]), 3),
                "volume": round(float(r["volume"]), 2),
                "pct_chg": round(float(r["pct_chg"]), 3),
                "ma5": round(float(r["ma5"]), 3),
                "ma20": round(float(r["ma20"]), 3),
                "ma60": round(float(r["ma60"]), 3),
            }
            for _, r in sub.iterrows()
        ]
        return {
            "code": code6,
            "market": market,
            "timeframe": tf,
            "name": self.catalog.get_name(code6),
            "total_rows": int(len(df)),
            "bars": bars,
        }

    def get_latest_date(self, timeframe: str = "1d") -> str | None:
        stocks = self.list_local_stocks(timeframe=timeframe)
        if not stocks:
            return None
        return max(s["end_date"] for s in stocks if s.get("end_date"))
