.PHONY: help setup fmt lint test fetch train diversity build run ci

ENV_NAME ?= stock_prediction
TF ?= 1d
MODELS ?= patchtst,itransformer,bigru_attn,lightgbm,xgboost,catboost,ensemble
MM := micromamba run -n $(ENV_NAME)

help:
	@echo "QuantLab v5.0 常用命令："
	@echo "  make setup      创建/更新 stock_prediction GPU 环境与前端依赖"
	@echo "  make fetch      抓取 50 只龙头股 + 沪深 300 真实历史数据（TF=1d/60m/30m/15m）"
	@echo "  make train      使用 GPU 训练 6+1 异构模型（TF=$(TF)）"
	@echo "  make diversity  检验多只不同行业股票的预测差异度（TF=$(TF)）"
	@echo "  make lint       运行 ruff 静态检查"
	@echo "  make test       运行 pytest 单元测试与覆盖率统计"
	@echo "  make build      构建 Material Design 3 前端 dist 产物"
	@echo "  make run        启动 QuantLab 一体化 Web 服务 (http://127.0.0.1:8000)"
	@echo "  make ci         执行 lint + test + build"

setup:
	micromamba create -y -n $(ENV_NAME) -c conda-forge python=3.11 pip || true
	$(MM) pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r requirements.txt
	cd frontend && npm install

lint:
	$(MM) ruff check src backend scripts tests

test:
	$(MM) pytest --cov=src/quant_lab --cov-report=term-missing -q

fetch:
	$(MM) python scripts/cli.py fetch --timeframe $(TF) --refresh-catalog

train:
	$(MM) python scripts/cli.py train --timeframe $(TF) --models $(MODELS) --epochs 40

diversity:
	$(MM) python scripts/cli.py eval-diversity --timeframe $(TF)

build:
	cd frontend && npm run build

run:
	bash scripts/start.sh

ci: lint test build
