"""A 股股票代码清洗与市场识别工具（覆盖沪/深/北交所及指数）。"""

from __future__ import annotations

import re

_VALID_MARKETS = {"sh", "sz", "bj"}
_PREFIX_RE = re.compile(r"^(sh|sz|bj)[\.\-_]?(\d{1,6})$", re.IGNORECASE)
_SUFFIX_RE = re.compile(r"^(\d{1,6})[\.\-_]?(sh|sz|bj)$", re.IGNORECASE)
_DIGITS_RE = re.compile(r"^\d{1,6}$")


def infer_market(code6: str) -> str:
    """根据 6 位纯数字 A 股代码自动推断所属交易所市场。

    规则：
    - `60/68/90` 开头 -> 上交所 `sh`
    - `00/30/20` 开头 -> 深交所 `sz`
    - `43/83/87/88/92` 开头 -> 北交所 `bj`
    """
    code = str(code6).zfill(6)
    if code.startswith(("60", "68", "90")):
        return "sh"
    if code.startswith(("43", "83", "87", "88", "92")):
        return "bj"
    if code.startswith(("00", "30", "20")):
        return "sz"
    # 兜底：6/9/5 归上交所，其余归深交所
    return "sh" if code.startswith(("6", "9", "5")) else "sz"


def normalize_symbol(raw: str) -> tuple[str, str]:
    """将任意常见 A 股代码格式规范化为 `(code6, market)`。

    支持格式:
    - `"600519"` -> `("600519", "sh")`
    - `"000001.SZ"` -> `("000001", "sz")`
    - `"sz000001"` -> `("000001", "sz")`
    - `"sh.000300"` -> `("000300", "sh")`（显式市场优先）
    - `"bj430047"` / `"430047.BJ"` -> `("430047", "bj")`
    - `"1"` -> `("000001", "sz")`
    """
    if raw is None:
        raise ValueError("股票代码不能为空")
    text = str(raw).strip().lower()
    if not text:
        raise ValueError("股票代码不能为空")

    m_prefix = _PREFIX_RE.match(text)
    if m_prefix:
        market = m_prefix.group(1).lower()
        code6 = m_prefix.group(2).zfill(6)
        return code6, market

    m_suffix = _SUFFIX_RE.match(text)
    if m_suffix:
        code6 = m_suffix.group(1).zfill(6)
        market = m_suffix.group(2).lower()
        return code6, market

    if _DIGITS_RE.match(text):
        code6 = text.zfill(6)
        return code6, infer_market(code6)

    raise ValueError(f"无法识别的 A 股代码格式: '{raw}'，请输入如 600519、000001.SZ 或 bj430047")


def is_valid_a_share(code6: str) -> bool:
    """判断 6 位代码是否属于沪/深/北交所常见 A 股或主要指数号段。"""
    if not code6 or len(code6) != 6 or not code6.isdigit():
        return False
    valid_prefixes = (
        "60", "68", "90",  # 上交所主板/科创/B股
        "00", "30", "20",  # 深交所主板/创业板/B股
        "43", "83", "87", "88", "92",  # 北交所
    )
    return code6.startswith(valid_prefixes)


def format_baostock_code(code6: str, market: str | None = None) -> str:
    """转换为 BaoStock 代码格式，如 `sh.600519`。"""
    c = str(code6).zfill(6)
    m = (market or infer_market(c)).lower()
    if m not in _VALID_MARKETS:
        raise ValueError(f"不支持的市场标识: {m}")
    return f"{m}.{c}"


def format_tencent_code(code6: str, market: str | None = None) -> str:
    """转换为腾讯财经代码格式，如 `sh600519`。"""
    c = str(code6).zfill(6)
    m = (market or infer_market(c)).lower()
    if m not in _VALID_MARKETS:
        raise ValueError(f"不支持的市场标识: {m}")
    return f"{m}{c}"


def parse_symbol_list(raw: str | list[str]) -> list[tuple[str, str]]:
    """解析逗号/空格/换行/分号分隔的多股票输入并去重保序。"""
    if isinstance(raw, str):
        tokens = re.split(r"[,，;；\s]+", raw.strip())
    else:
        tokens = [str(item).strip() for item in raw]

    result: list[tuple[str, str]] = []
    seen: set[str] = set()
    for tok in tokens:
        if not tok or tok.startswith("#"):
            continue
        code6, market = normalize_symbol(tok)
        key = f"{market}{code6}"
        if key not in seen:
            seen.add(key)
            result.append((code6, market))
    return result
