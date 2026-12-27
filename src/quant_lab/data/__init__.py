"""多源 A 股日线数据引擎。"""

from .catalog import CORE_STOCK_NAMES, SECTOR_MAP, StockCatalog, get_sector
from .fetcher import MarketDataFetcher
from .sources import (
    STANDARD_COLUMNS,
    VALID_TIMEFRAMES,
    AkshareSource,
    BaoStockSource,
    MultiSourceFetcher,
    TencentDailySource,
    normalize_timeframe,
)
from .symbol_utils import (
    format_baostock_code,
    format_tencent_code,
    infer_market,
    is_valid_a_share,
    normalize_symbol,
    parse_symbol_list,
)

__all__ = [
    "STANDARD_COLUMNS",
    "VALID_TIMEFRAMES",
    "normalize_timeframe",
    "CORE_STOCK_NAMES",
    "SECTOR_MAP",
    "get_sector",
    "StockCatalog",
    "MarketDataFetcher",
    "BaoStockSource",
    "TencentDailySource",
    "AkshareSource",
    "MultiSourceFetcher",
    "normalize_symbol",
    "infer_market",
    "is_valid_a_share",
    "format_baostock_code",
    "format_tencent_code",
    "parse_symbol_list",
]
