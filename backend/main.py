"""QuantLab FastAPI 主应用入口。"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from backend.routes import data, prediction, system, training  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

app = FastAPI(
    title="QuantLab · A 股量化研究平台 API",
    version="4.0.0",
    description="基于 BaoStock/腾讯/Akshare 三源日线、GPU 深度学习（PatchTST/BiGRU-Attn）与 LightGBM 融合的预测后端。",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logging.getLogger("quant_lab.api").exception("未处理异常 %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": f"服务器内部错误: {exc}。请检查后端日志或稍后重试。"},
    )


@app.get("/api/health")
def health_check() -> dict:
    return {"status": "ok", "service": "quant-lab", "version": "4.0.0"}


app.include_router(system.router)
app.include_router(data.router)
app.include_router(training.router)
app.include_router(prediction.router)

# 托管前端构建产物（若已执行 npm run build）
_DIST_DIR = ROOT / "frontend" / "dist"
if _DIST_DIR.exists():
    _assets = _DIST_DIR / "assets"
    if _assets.exists():
        app.mount("/assets", StaticFiles(directory=str(_assets)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse(status_code=404, content={"detail": "接口不存在"})
        target = _DIST_DIR / full_path
        if full_path and target.exists() and target.is_file():
            return FileResponse(str(target))
        return FileResponse(str(_DIST_DIR / "index.html"))
