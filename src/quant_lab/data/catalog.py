"""A 股股票目录与名称搜索模块。"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .symbol_utils import infer_market

logger = logging.getLogger("quant_lab.data.catalog")

# 30 只沪深 300 跨行业核心龙头股默认中文名称兜底映射
CORE_STOCK_NAMES: dict[str, dict[str, str]] = {
    "600036": {"name": "招商银行", "market": "sh"},
    "000001": {"name": "平安银行", "market": "sz"},
    "601318": {"name": "中国平安", "market": "sh"},
    "601166": {"name": "兴业银行", "market": "sh"},
    "600030": {"name": "中信证券", "market": "sh"},
    "600519": {"name": "贵州茅台", "market": "sh"},
    "000858": {"name": "五粮液", "market": "sz"},
    "600887": {"name": "伊利股份", "market": "sh"},
    "000568": {"name": "泸州老窖", "market": "sz"},
    "603288": {"name": "海天味业", "market": "sh"},
    "688981": {"name": "中芯国际", "market": "sh"},
    "002415": {"name": "海康威视", "market": "sz"},
    "000725": {"name": "京东方A", "market": "sz"},
    "002475": {"name": "立讯精密", "market": "sz"},
    "603501": {"name": "韦尔股份", "market": "sh"},
    "300750": {"name": "宁德时代", "market": "sz"},
    "002594": {"name": "比亚迪", "market": "sz"},
    "601012": {"name": "隆基绿能", "market": "sh"},
    "300274": {"name": "阳光电源", "market": "sz"},
    "600104": {"name": "上汽集团", "market": "sh"},
    "600276": {"name": "恒瑞医药", "market": "sh"},
    "300760": {"name": "迈瑞医疗", "market": "sz"},
    "603259": {"name": "药明康德", "market": "sh"},
    "000333": {"name": "美的集团", "market": "sz"},
    "000651": {"name": "格力电器", "market": "sz"},
    "600031": {"name": "三一重工", "market": "sh"},
    "600900": {"name": "长江电力", "market": "sh"},
    "601899": {"name": "紫金矿业", "market": "sh"},
    "600941": {"name": "中国移动", "market": "sh"},
    "600309": {"name": "万华化学", "market": "sh"},
    # 扩充 20 只高流动性龙头（覆盖 10 大行业）
    "601398": {"name": "工商银行", "market": "sh"},
    "601601": {"name": "中国太保", "market": "sh"},
    "601888": {"name": "中国中免", "market": "sh"},
    "002230": {"name": "科大讯飞", "market": "sz"},
    "300059": {"name": "东方财富", "market": "sz"},
    "601138": {"name": "工业富联", "market": "sh"},
    "600660": {"name": "福耀玻璃", "market": "sh"},
    "000538": {"name": "云南白药", "market": "sz"},
    "600436": {"name": "片仔癀", "market": "sh"},
    "601088": {"name": "中国神华", "market": "sh"},
    "601857": {"name": "中国石油", "market": "sh"},
    "600188": {"name": "兖矿能源", "market": "sh"},
    "603993": {"name": "洛阳钼业", "market": "sh"},
    "601728": {"name": "中国电信", "market": "sh"},
    "000063": {"name": "中兴通讯", "market": "sz"},
    "600893": {"name": "航发动力", "market": "sh"},
    "000768": {"name": "中航西飞", "market": "sz"},
    "601919": {"name": "中远海控", "market": "sh"},
    "002352": {"name": "顺丰控股", "market": "sz"},
    "601816": {"name": "京沪高铁", "market": "sh"},
}

# 50 只核心股 10 大行业板块映射（用于板块相对超额收益 Alpha 特征）
SECTOR_MAP: dict[str, str] = {
    "600036": "finance", "000001": "finance", "601318": "finance", "601166": "finance", "600030": "finance",
    "601398": "finance", "601601": "finance",
    "600519": "consumer", "000858": "consumer", "600887": "consumer", "000568": "consumer", "603288": "consumer",
    "601888": "consumer",
    "688981": "tech", "002415": "tech", "000725": "tech", "002475": "tech", "603501": "tech",
    "002230": "tech", "300059": "tech", "601138": "tech",
    "300750": "ev_auto", "002594": "ev_auto", "601012": "ev_auto", "300274": "ev_auto", "600104": "ev_auto",
    "600660": "ev_auto",
    "600276": "pharma", "300760": "pharma", "603259": "pharma", "000538": "pharma", "600436": "pharma",
    "000333": "manufacturing", "000651": "manufacturing", "600031": "manufacturing",
    "600900": "energy_res", "601899": "energy_res", "600309": "energy_res", "601088": "energy_res",
    "601857": "energy_res", "600188": "energy_res", "603993": "energy_res",
    "600941": "telecom_def", "601728": "telecom_def", "000063": "telecom_def", "600893": "telecom_def", "000768": "telecom_def",
    "601919": "transport", "002352": "transport", "601816": "transport",
}


def get_sector(code: str) -> str:
    """返回股票所属行业板块标签（未知代码归为 other）。"""
    return SECTOR_MAP.get(str(code).zfill(6), "other")


class StockCatalog:
    """管理本地 A 股代码-名称映射目录（支持按代码前缀/名称模糊搜索）。"""

    def __init__(self, catalog_path: Path) -> None:
        self.catalog_path = Path(catalog_path)
        self._items: dict[str, dict[str, str]] = {}
        self.load()

    def load(self) -> None:
        """从 JSON 文件加载目录，并与核心 30 股兜底表合并。"""
        merged: dict[str, dict[str, str]] = {
            code: {"code": code, "name": info["name"], "market": info["market"]}
            for code, info in CORE_STOCK_NAMES.items()
        }
        if self.catalog_path.exists():
            try:
                raw = json.loads(self.catalog_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    for item in raw:
                        code = str(item.get("code", "")).zfill(6)
                        if not code or not code.isdigit():
                            continue
                        name = str(item.get("name", "")).strip() or merged.get(code, {}).get("name", code)
                        market = str(item.get("market", "")).lower() or infer_market(code)
                        merged[code] = {"code": code, "name": name, "market": market}
            except Exception as exc:
                logger.warning("加载股票目录失败，将使用默认核心列表: %s", exc)
        self._items = merged

    def save(self) -> None:
        """持久化股票目录到本地 JSON。"""
        self.catalog_path.parent.mkdir(parents=True, exist_ok=True)
        ordered = sorted(self._items.values(), key=lambda x: x["code"])
        self.catalog_path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")

    def upsert(self, code: str, name: str, market: str | None = None, persist: bool = False) -> None:
        """新增或更新单条股票名称记录。"""
        code6 = str(code).zfill(6)
        clean_name = str(name or "").strip()
        if not clean_name:
            return
        mkt = (market or infer_market(code6)).lower()
        existing = self._items.get(code6)
        if existing and existing.get("name") == clean_name and existing.get("market") == mkt:
            return
        self._items[code6] = {"code": code6, "name": clean_name, "market": mkt}
        if persist:
            self.save()

    def bulk_update(self, items: list[dict[str, str]]) -> int:
        """批量合并股票目录并持久化。"""
        added = 0
        for item in items:
            code6 = str(item.get("code", "")).zfill(6)
            name = str(item.get("name", "")).strip()
            market = str(item.get("market", "")).lower() or infer_market(code6)
            if not code6.isdigit() or not name:
                continue
            if code6 not in self._items or self._items[code6]["name"] != name:
                self._items[code6] = {"code": code6, "name": name, "market": market}
                added += 1
        self.save()
        return added

    def get_name(self, code: str) -> str:
        """按 6 位代码获取中文简称。"""
        code6 = str(code).zfill(6)
        item = self._items.get(code6)
        return item["name"] if item else code6

    def size(self) -> int:
        return len(self._items)

    def search(self, query: str, limit: int = 20) -> list[dict[str, str]]:
        """支持按代码前缀、子串或中文名称模糊搜索。"""
        q = (query or "").strip().lower()
        if not q:
            # 默认返回 30 只核心股
            return [self._items[c] for c in CORE_STOCK_NAMES if c in self._items][:limit]

        prefix_hits: list[dict[str, str]] = []
        sub_hits: list[dict[str, str]] = []
        for item in self._items.values():
            code_l = item["code"].lower()
            name_l = item["name"].lower()
            if code_l.startswith(q) or name_l.startswith(q):
                prefix_hits.append(item)
            elif q in code_l or q in name_l:
                sub_hits.append(item)

        prefix_hits.sort(key=lambda x: x["code"])
        sub_hits.sort(key=lambda x: x["code"])
        return (prefix_hits + sub_hits)[:limit]
