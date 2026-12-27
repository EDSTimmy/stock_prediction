"""多周期 A 股数据搜索、抓取、K 线查看与删除路由。"""

from __future__ import annotations

from backend.task_manager import task_manager
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from quant_lab.config import load_config
from quant_lab.data import MarketDataFetcher, normalize_timeframe, parse_symbol_list

router = APIRouter(prefix="/api/data", tags=["data"])


class FetchRequest(BaseModel):
    codes: list[str] | str | None = Field(default=None)
    mode: str = Field(default="custom", description="custom | pool | local")
    timeframe: str | None = Field(default=None, description="15m | 30m | 60m | 1d")
    lookback_years: float | None = Field(default=None, ge=0.5, le=10)
    include_index: bool = Field(default=True)
    refresh_catalog: bool = Field(default=False)


@router.get("/search")
def search_stocks(q: str = Query(default=""), limit: int = Query(default=20, ge=1, le=50)) -> dict:
    cfg = load_config()
    fetcher = MarketDataFetcher(cfg)
    return {"items": fetcher.catalog.search(q, limit=limit)}


@router.get("/stocks")
def list_stocks(timeframe: str | None = Query(default=None)) -> dict:
    cfg = load_config()
    fetcher = MarketDataFetcher(cfg)
    tf = normalize_timeframe(timeframe or cfg.data.default_timeframe)
    items = fetcher.list_local_stocks(timeframe=tf)
    return {
        "timeframe": tf,
        "items": items,
        "count": len(items),
        "has_market_index": fetcher.index_csv_path.exists(),
        "latest_date": fetcher.get_latest_date(timeframe=tf),
    }


@router.get("/stocks/{code}/kline")
def get_stock_kline(
    code: str,
    timeframe: str | None = Query(default=None),
    limit: int = Query(default=240, ge=30, le=1500),
) -> dict:
    cfg = load_config()
    fetcher = MarketDataFetcher(cfg)
    tf = normalize_timeframe(timeframe or cfg.data.default_timeframe)
    try:
        return fetcher.get_kline_with_ma(code, limit=limit, timeframe=tf)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"获取 K 线失败: {exc}") from exc


@router.post("/fetch")
def trigger_fetch(req: FetchRequest) -> dict:
    cfg = load_config()
    fetcher = MarketDataFetcher(cfg)
    tf = normalize_timeframe(req.timeframe or cfg.data.default_timeframe)

    codes: list[str] = []
    if req.mode == "pool":
        codes = [c for c, _ in fetcher.read_stock_list_file()]
    elif req.mode == "local":
        codes = [s["code"] for s in fetcher.list_local_stocks(timeframe=tf)]
        if not codes:
            codes = [c for c, _ in fetcher.read_stock_list_file()]
    else:
        if req.codes:
            try:
                parsed = parse_symbol_list(req.codes)
                codes = [f"{mkt}{c}" for c, mkt in parsed]
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        else:
            codes = [c for c, _ in fetcher.read_stock_list_file()]

    if not codes:
        raise HTTPException(status_code=400, detail="没有有效的待抓取股票代码")

    def _worker(push_event, cancel_event):
        if req.refresh_catalog:
            push_event({"type": "log", "level": "info", "message": "正在刷新全市场 A 股目录..."})
            cnt = fetcher.refresh_catalog()
            push_event({"type": "log", "level": "info", "message": f"目录更新完成：共 {cnt} 只 A 股"})
        return fetcher.fetch_batch(
            codes=codes,
            lookback_years=req.lookback_years,
            include_index=req.include_index,
            timeframe=tf,
            progress_callback=push_event,
            cancel_event=cancel_event,
        )

    state = task_manager.create_and_start("fetch", _worker)
    return {"task_id": state.task_id, "timeframe": tf, "total_codes": len(codes)}


@router.get("/tasks/{task_id}")
def get_fetch_task(task_id: str) -> dict:
    state = task_manager.get(task_id)
    if state is None:
        raise HTTPException(status_code=404, detail="抓取任务不存在")
    return state.snapshot()


@router.get("/tasks/{task_id}/stream")
async def stream_fetch_task(task_id: str) -> StreamingResponse:
    return StreamingResponse(
        task_manager.stream_events(task_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/tasks/{task_id}/cancel")
def cancel_fetch_task(task_id: str) -> dict:
    if not task_manager.cancel(task_id):
        raise HTTPException(status_code=404, detail="抓取任务不存在")
    return {"ok": True}


@router.delete("/stocks/{code}")
def delete_stock(code: str, timeframe: str | None = Query(default=None)) -> dict:
    cfg = load_config()
    fetcher = MarketDataFetcher(cfg)
    tf = normalize_timeframe(timeframe or cfg.data.default_timeframe)
    ok = fetcher.delete_stock(code, timeframe=tf)
    if not ok:
        raise HTTPException(status_code=404, detail=f"未找到股票 {code} 的 {tf} 本地数据")
    return {"ok": True, "code": code, "timeframe": tf}
