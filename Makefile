# 股票预测项目一键任务入口 (Makefile)
# 用法: make <target>  例如: make run

PYTHON := C:/Users/Administrator/AppData/Local/Microsoft/WindowsApps/python3.10.exe

.PHONY: help run frontend data preprocess train test ci clean

help:
	@echo "股票预测项目 Makefile"
	@echo ""
	@echo "  make run        启动 Gradio 前端 (http://127.0.0.1:7860)"
	@echo "  make frontend   同上 (别名)"
	@echo "  make data       获取最新股票数据"
	@echo "  make preprocess 数据预处理 CSV -> PKL"
	@echo "  make train      训练 LSTM 500 轮 5 步预测 (GPU)"
	@echo "  make test       运行测试套件"
	@echo "  make ci         lint + test"
	@echo "  make clean      清理 __pycache__"

# 启动 Gradio 前端
run:
	$(PYTHON) scripts/gradio_app.py

frontend:
	$(PYTHON) scripts/gradio_app.py

# 获取最新股票数据
data:
	$(PYTHON) scripts/getdata.py

# 数据预处理
preprocess:
	$(PYTHON) scripts/data_preprocess.py

# 训练 LSTM 500 轮 5 步预测 (GPU)
train:
	$(PYTHON) scripts/train.py --mode train --model lstm --pkl 1 --epoch 500 --predict_days 5

# 运行测试套件
test:
	$(PYTHON) -m pytest

# 本地 CI: 测试
ci: test

# 清理缓存
clean:
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@echo "cleaned"
