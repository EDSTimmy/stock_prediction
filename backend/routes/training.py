"""GPU 模型训练（6 大异构 + Stacking）、SSE 实时进度与多周期模型仓库路由。"""

from __future__ import annotations

from backend.task_manager import task_manager
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from quant_lab.config import load_config
from quant_lab.data import normalize_timeframe
from quant_lab.training import QuantTrainer, delete_model_run, list_model_runs

router = APIRouter(prefix="/api", tags=["training"])


class TrainRequest(BaseModel):
    model_types: list[str] = Field(
        default_factory=lambda: ["patchtst", "itransformer", "bigru_attn", "lightgbm", "xgboost", "catboost", "ensemble"]
    )
    timeframe: str | None = Field(default=None)
    scope: str = Field(default="multi", pattern="^(multi|single)$")
    target_symbol: str | None = Field(default=None)
    horizon: int = Field(default=3, ge=1, le=10)
    seq_len: int = Field(default=48, ge=16, le=180)
    epochs: int = Field(default=40, ge=3, le=300)
    batch_size: int = Field(default=256, ge=16, le=1024)
    lr: float = Field(default=0.0005, gt=0.0, le=0.05)
    use_gpu: bool = Field(default=True)


@router.post("/train/start")
def start_training(req: TrainRequest) -> dict:
    if req.scope == "single" and not (req.target_symbol or "").strip():
        raise HTTPException(status_code=400, detail="单股独立训练模式必须指定目标股票代码")

    active = task_manager.get_active("train")
    if active is not None:
        raise HTTPException(status_code=409, detail=f"已有训练任务运行中（{active.task_id}），请等待完成或先取消")

    cfg = load_config()
    tf = normalize_timeframe(req.timeframe or cfg.data.default_timeframe)
    trainer = QuantTrainer(cfg)

    def _worker(push_event, cancel_event):
        manifests = trainer.run_training(
            model_types=req.model_types,
            timeframe=tf,
            scope=req.scope,
            target_symbol=req.target_symbol,
            seq_len=req.seq_len,
            horizon=req.horizon,
            epochs=req.epochs,
            batch_size=req.batch_size,
            lr=req.lr,
            use_gpu=req.use_gpu,
            progress_callback=push_event,
            cancel_event=cancel_event,
        )
        return {"run_ids": [m["run_id"] for m in manifests], "count": len(manifests), "timeframe": tf}

    state = task_manager.create_and_start("train", _worker)
    return {"task_id": state.task_id, "timeframe": tf}


@router.get("/train/active")
def get_active_training() -> dict:
    active = task_manager.get_active("train")
    return {"task": active.snapshot() if active else None}


@router.get("/train/tasks/{task_id}")
def get_train_task(task_id: str) -> dict:
    state = task_manager.get(task_id)
    if state is None:
        raise HTTPException(status_code=404, detail="训练任务不存在")
    return state.snapshot()


@router.get("/train/tasks/{task_id}/stream")
async def stream_train_task(task_id: str) -> StreamingResponse:
    return StreamingResponse(
        task_manager.stream_events(task_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/train/tasks/{task_id}/cancel")
def cancel_train_task(task_id: str) -> dict:
    if not task_manager.cancel(task_id):
        raise HTTPException(status_code=404, detail="训练任务不存在")
    return {"ok": True}


@router.get("/models")
def get_models(timeframe: str | None = Query(default=None)) -> dict:
    cfg = load_config()
    runs = list_model_runs(cfg.paths.models_dir, timeframe=timeframe)
    return {"items": runs, "count": len(runs)}


@router.delete("/models/{run_id}")
def remove_model(run_id: str) -> dict:
    cfg = load_config()
    try:
        ok = delete_model_run(cfg.paths.models_dir, run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not ok:
        raise HTTPException(status_code=404, detail=f"未找到模型记录: {run_id}")
    return {"ok": True, "run_id": run_id}
