"""多周期走势预测与多模型同股对比路由。"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from quant_lab.config import load_config
from quant_lab.inference import QuantPredictor

router = APIRouter(prefix="/api", tags=["prediction"])


class PredictRequest(BaseModel):
    symbol: str = Field(..., min_length=1)
    timeframe: str | None = Field(default=None)
    run_ids: list[str] | None = Field(default=None)
    history_days: int = Field(default=90, ge=30, le=300)


@router.post("/predict")
def run_prediction(req: PredictRequest) -> dict:
    cfg = load_config()
    predictor = QuantPredictor(cfg)
    try:
        return predictor.predict_stock(
            symbol=req.symbol,
            run_ids=req.run_ids,
            history_days=req.history_days,
            timeframe=req.timeframe,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"预测推理失败: {exc}") from exc
