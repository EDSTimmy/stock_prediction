"""A 股代码清洗、市场识别与日线清洗逻辑单元测试。"""

from __future__ import annotations

import pandas as pd
import pytest

from quant_lab.data.sources import clean_kline_df
from quant_lab.data.symbol_utils import (
    format_baostock_code,
    format_tencent_code,
    infer_market,
    is_valid_a_share,
    normalize_symbol,
    parse_symbol_list,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("600519", ("600519", "sh")),
        ("000001.SZ", ("000001", "sz")),
        ("sz000001", ("000001", "sz")),
        ("sh.000300", ("000300", "sh")),
        ("000300.SH", ("000300", "sh")),
        ("688981", ("688981", "sh")),
        ("300750", ("300750", "sz")),
        ("bj430047", ("430047", "bj")),
        ("830799.BJ", ("830799", "bj")),
        ("920001", ("920001", "bj")),
        (" 603777 ", ("603777", "sh")),
        ("1", ("000001", "sz")),
    ],
)
def test_normalize_symbol(raw: str, expected: tuple[str, str]) -> None:
    assert normalize_symbol(raw) == expected


def test_normalize_symbol_invalid() -> None:
    with pytest.raises(ValueError):
        normalize_symbol("")
    with pytest.raises(ValueError):
        normalize_symbol("AAPL_INVALID")


def test_infer_and_format() -> None:
    assert infer_market("600036") == "sh"
    assert infer_market("002594") == "sz"
    assert infer_market("430047") == "bj"
    assert is_valid_a_share("600519")
    assert is_valid_a_share("830799")
    assert not is_valid_a_share("ABC123")
    assert format_baostock_code("600519", "sh") == "sh.600519"
    assert format_tencent_code("000001", "sz") == "sz000001"


def test_parse_symbol_list_dedup() -> None:
    out = parse_symbol_list("600519, 000001.SZ，sh600519\nbj430047")
    assert out == [("600519", "sh"), ("000001", "sz"), ("430047", "bj")]


def test_clean_kline_df_sort_and_filter() -> None:
    raw = pd.DataFrame(
        [
            {"date": "2025-01-03", "open": 10.5, "high": 10.2, "low": 10.8, "close": 10.6, "volume": 1000},
            {"date": "2025-01-01", "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "volume": 500},
            {"date": "2025-01-02", "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 0},  # 停牌
            {"date": "2025-01-03", "open": 10.5, "high": 11.0, "low": 10.4, "close": 10.8, "volume": 1200},  # 重复日期
        ]
    )
    cleaned = clean_kline_df(raw)
    assert list(cleaned["date"]) == ["2025-01-01", "2025-01-03"]
    assert cleaned.iloc[1]["close"] == pytest.approx(10.8)
    assert cleaned.iloc[1]["pct_chg"] == pytest.approx(8.0)
    assert cleaned.iloc[1]["high"] >= cleaned.iloc[1]["low"]
