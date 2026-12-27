#!/usr/bin/env bash
# QuantLab Linux 一键启动脚本
set -euo pipefail

usage() {
  cat <<'EOF'
QuantLab 一键启动脚本

用法:
  ./scripts/start.sh [选项]

选项:
  --host HOST       后端监听地址（默认 127.0.0.1）
  --port PORT       后端监听端口（默认 8000）
  --dev             开发模式：同时启动 FastAPI 与 Vite 热更新前端 (5173)
  --build           启动前重新构建前端 dist 产物
  -h, --help        显示帮助信息
EOF
}

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="127.0.0.1"
PORT="8000"
DEV_MODE=0
DO_BUILD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --dev) DEV_MODE=1; shift ;;
    --build) DO_BUILD=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "未知选项: $1"; usage; exit 1 ;;
  esac
done

cd "$ROOT_DIR"

if ! command -v micromamba >/dev/null 2>&1; then
  echo "错误：未找到 micromamba，请先安装 micromamba 并创建 stock_prediction 环境。"
  exit 1
fi

if [[ "$DO_BUILD" -eq 1 || ( "$DEV_MODE" -eq 0 && ! -d "$ROOT_DIR/frontend/dist" ) ]]; then
  echo "[构建] 正在构建 Material Design 3 前端..."
  (cd "$ROOT_DIR/frontend" && npm run build)
fi

if [[ "$DEV_MODE" -eq 1 ]]; then
  echo "[开发模式] 启动 FastAPI (http://${HOST}:${PORT}) 与 Vite (http://127.0.0.1:5173)"
  micromamba run -n stock_prediction env PYTHONPATH="$ROOT_DIR/src:$ROOT_DIR" \
    uvicorn backend.main:app --host "$HOST" --port "$PORT" --reload &
  BACK_PID=$!
  trap 'kill "$BACK_PID" 2>/dev/null || true' EXIT INT TERM
  (cd "$ROOT_DIR/frontend" && npm run dev)
else
  echo "[启动] QuantLab 服务即将运行于: http://${HOST}:${PORT}"
  echo "[提示] 按 Ctrl+C 停止服务"
  exec micromamba run -n stock_prediction env PYTHONPATH="$ROOT_DIR/src:$ROOT_DIR" \
    uvicorn backend.main:app --host "$HOST" --port "$PORT"
fi
