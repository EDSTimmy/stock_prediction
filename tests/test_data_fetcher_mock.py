"""数据引擎（MultiSourceFetcher / StockCatalog / MarketDataFetcher）Mock 单元测试。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from quant_lab.config import load_config
from quant_lab.data import MarketDataFetcher, MultiSourceFetcher, StockCatalog
from quant_lab.data.sources import STANDARD_COLUMNS, _split_date_windows


def _make_df(dates: list[str], closes: list[float]) -> pd.DataFrame:
    rows = []
    for d, c in zip(dates, closes):
        rows.append(
            {
                "date": d,
                "open": c,
                "high": c * 1.01,
                "low": c * 0.99,
                "close": c,
                "volume": 100000.0,
                "amount": c * 100000.0,
                "pct_chg": 0.0,
                "turn": 1.2,
                "pe_ttm": 15.0,
                "pb_mrq": 2.0,
            }
        )
    return pd.DataFrame(rows, columns=STANDARD_COLUMNS)


def test_split_date_windows() -> None:
    wins = _split_date_windows("2021-01-01", "2026-01-01", max_days=700)
    assert len(wins) >= 3
    assert wins[0][0] == "2021-01-01"
    assert wins[-1][1] == "2026-01-01"
    assert _split_date_windows("2026-01-02", "2026-01-01") == []


def test_multisource_merge_tail_continuity() -> None:
    ms = MultiSourceFetcher(continuity_tol=0.01)
    base = _make_df(["2026-12-22", "2026-12-23"], [100.0, 101.0])
    # 误差 0.2% <= 1%，允许拼接
    tail_ok = _make_df(["2026-12-23", "2026-12-24"], [101.2, 102.0])
    merged, note = ms._try_merge_tail(base, tail_ok)
    assert merged is not None
    assert len(merged) == 3
    assert "增量补齐 1 条" in note

    # 误差 10% > 1%，禁止拼接
    tail_bad = _make_df(["2026-12-23", "2026-12-24"], [111.0, 112.0])
    merged2, note2 = ms._try_merge_tail(base, tail_bad)
    assert merged2 is None
    assert "超过阈值" in note2

    # 无重叠日期，禁止拼接
    tail_none = _make_df(["2026-12-25"], [102.0])
    merged3, _ = ms._try_merge_tail(base, tail_none)
    assert merged3 is None


def test_multisource_fallback_and_bj_priority() -> None:
    ms = MultiSourceFetcher(priority=["baostock", "tencent", "akshare"])
    bs_df = _make_df(["2026-12-22", "2026-12-23"], [10.0, 10.2])
    tx_df = _make_df(["2026-12-23", "2026-12-24"], [10.2, 10.5])

    ms.baostock.fetch = MagicMock(return_value=(bs_df, ""))  # type: ignore[method-assign]
    ms.tencent.fetch = MagicMock(return_value=(tx_df, "测试股票"))  # type: ignore[method-assign]
    ms.akshare.fetch = MagicMock(return_value=(pd.DataFrame(columns=STANDARD_COLUMNS), ""))  # type: ignore[method-assign]

    res = ms.fetch("600519", market="sh", start_date="2026-12-20", end_date="2026-12-25")
    assert res.source == "baostock+tencent"
    assert res.name == "测试股票"
    assert len(res.df) == 3

    # 北交所优先走腾讯
    res_bj = ms.fetch("430047", market="bj", start_date="2026-12-20", end_date="2026-12-25")
    assert res_bj.source == "tencent"

    # 全部源空数据时返回 none
    ms.baostock.fetch = MagicMock(return_value=(pd.DataFrame(columns=STANDARD_COLUMNS), ""))  # type: ignore[method-assign]
    ms.tencent.fetch = MagicMock(return_value=(pd.DataFrame(columns=STANDARD_COLUMNS), ""))  # type: ignore[method-assign]
    ms.tencent._request_window = MagicMock(return_value=([], ""))  # type: ignore[method-assign]
    res_empty = ms.fetch("000001", market="sz", start_date="2026-12-20", end_date="2026-12-25")
    assert res_empty.source == "none"
    assert res_empty.df.empty


def test_catalog_and_fetcher_batch_mock(tmp_path: Path) -> None:
    cat_path = tmp_path / "catalog.json"
    cat = StockCatalog(cat_path)
    cat.upsert("430047", "诺思兰德", market="bj", persist=True)
    assert cat.get_name("430047") == "诺思兰德"
    assert cat.size() >= 31
    assert any(it["code"] == "430047" for it in cat.search("诺思"))

    cat2 = StockCatalog(cat_path)
    assert cat2.get_name("430047") == "诺思兰德"

    cfg = load_config(root_dir=tmp_path)
    fetcher = MarketDataFetcher(cfg)
    sample = _make_df(["2026-12-22", "2026-12-23", "2026-12-24"], [20.0, 20.5, 21.0])

    fetcher.multi.baostock.fetch_all_stocks = MagicMock(  # type: ignore[method-assign]
        return_value=[{"code": "600519", "market": "sh", "name": "贵州茅台"}]
    )
    assert fetcher.refresh_catalog() >= 30

    from contextlib import nullcontext

    fetcher.multi.batch_session = MagicMock(return_value=nullcontext(fetcher.multi))  # type: ignore[method-assign]
    from quant_lab.data.sources import FetchResult

    def _fake_fetch(code: str, market: str | None = None, is_index: bool = False, **kwargs) -> FetchResult:
        if code == "999999":
            return FetchResult(code=code, market="sh", name="", source="none", df=pd.DataFrame(columns=STANDARD_COLUMNS), note="空")
        return FetchResult(code=code, market=market or "sh", name="沪深300" if is_index else "测试股", source="mock", df=sample)

    fetcher.multi.fetch = MagicMock(side_effect=_fake_fetch)  # type: ignore[method-assign]

    events: list[dict] = []
    summary = fetcher.fetch_batch(
        codes=["600519", "invalid_code", "999999"],
        include_index=True,
        progress_callback=events.append,
    )
    assert summary["success_count"] == 1
    assert summary["failed_count"] == 1
    assert fetcher.load_market_index_df() is not None
    assert fetcher.get_latest_date() == "2026-12-24"
    assert len(fetcher.list_local_stocks()) == 1
    assert len(events) >= 3

    with pytest.raises(FileNotFoundError):
        fetcher.load_stock_df("888888")
