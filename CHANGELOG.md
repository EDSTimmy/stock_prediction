# Changelog
---

## [3.0.1] - 2026-08-21

> **Bugfix**：修复预测时偏置校正应用异常与 OHLC 列错位。

### Fixed
- **滚动预测 OHLC 列错位** (`predict.py` / `train.py`)
  - 根因：`init.py` 的 `name_list = ["open","close","high","low",...]`，模型输出顺序为 `[Open, Close, High, Low]`；但 `predict.py` 滚动预测分支硬编码 `{'open':0,'high':1,'low':2,'close':3}`（假设 `[Open, High, Low, Close]`），导致 `High/Low/Close` 预测值全部错位（High↔Close、Low↔High、Close↔Low）。
  - `train.py` 滚动预测同样存在该问题：`tmp_data.extend(rows[0])` 未按 `spliced_data` 列顺序重排。
  - 修复：改为基于 `name_list`/`use_list` 动态推导输出特征顺序映射，按列名正确填充。
- **偏置校正自我衰减（校正量减半）** (`predict.py` / `train.py`)
  - 根因：先应用偏置校正、再基于"校正后"预测计算并保存偏差（`smoothing=0.5`），导致保存值混入≈0 的残差，稳态校正量只剩真实偏差的一半。
  - 修复：改为先基于"未校正"预测计算偏差并保存，再应用校正；metrics 报告仍使用校正后的预测。

## [3.0.0] - 2026-07-17

> **里程碑**：全流程重构——从"只能预测1步"到"一次输出5步"；从"全局归一化高价股完全错误"到"per-symbol 精准反归一化"；从"命令行脚本"到"Gradio 四步工作台"。

### Added
- **LSTM 直接多步预测架构** (`models/lstm_basic.py`)
  - 新增 `linear_multi` 输出头（64→40），支持 `predict_days>1` 时一次性输出 `predict_days × 4` 维张量
  - 新增 `linear_single` 单步头与原 `linear_multi` 多步头并行，按 `predict_days` 自动切换
  - 新增 `MAX_PREDICT_STEPS=10` 上限常量
- **训练后自动生成偏置修正** (`train.py`)
  - 新增 `_compute_all_stock_biases()` 函数，训练完成后遍历全部16只股票执行推理
  - 自动调用 predict 管线生成 `output/bias_{symbol}_{model}.json` 偏差文件
  - 预测时 `load_bias_corrections()` 自动加载对应股票偏差，`apply_bias_corrections_to_dataframe()` 减去偏移
- **Gradio 全流程工作台** (`scripts/gradio_app.py`，完全重写)
  - 四步工作流：① 获取数据 → ② 预处理 → ③ 训练/加载模型 → ④ 图表验证
  - 模型类型下拉框（LSTM/HYBRID/TRANSFORMER/BILSTM/TCN）、训练轮次滑块（10-200）、预测步数滑块（1-10）
  - 实时 epoch 进度条（解析 `[EPOCH]` 输出行）、训练完成状态提示
  - 偏差修正回归后 RMSE 从 63.4 降至 1.71（600519），MAPE 从 528% 降至 12.4%
- **per_symbol 归一化参数自动生成** (`scripts/fix_norm_per_symbol.py`)
  - 从训练 PKL 中逐只股票统计均值/标准差（Open/High/Low/Close + 26个技术指标）
  - 注入 `models/GenericData/{MODEL}/*_norm_params*.json` 的 `per_symbol` 字段
  - 训练完成后 Gradio 自动调用 `_gen_per_symbol_norm()`
- **Trainer epoch 进度打印** (`trainer.py`)
  - `fit()` 方法每轮输出 `[EPOCH] X/Y | train_loss=... | val_loss=...`，前端实时解析
  - 构造函数新增 `predict_days` 参数，`_forward_model()` 直传模型 `forward()`
- **股票列表配置** (`config/stock_list.txt`)
  - 16只A股代码，逐行6位格式，# 开头注释

### Changed
- **LSTM 超参调优** (`init.py`)
  - `LEARNING_RATE`: 1e-5 → **0.001**（解决所有权重≈0的零输出bug）
  - `WEIGHT_DECAY`: 0.05 → **0.0001**（解决过度正则化）
  - `WARMUP_STEPS`: 60000 → **1000**（CustomSchedule 不再永远在预热）
  - `safe_save`: False → **True**（防止损坏的模型文件）
- **CustomSchedule 学习率调度器修复** (`train.py`)
  - `build_scheduler` 返回 None 时回退到全局 `lr_scheduler`
  - 训练1300+行后学习率不再恒为0
- **输入/输出归一化分离** (`predict.py`)
  - 新增全局变量 `output_norm_stats: dict | None`
  - `_apply_norm_from_params()` 将 `mean_list/std_list` 固定为**全局统计量**（匹配训练输入分布）
  - per_symbol 统计量仅存入 `output_norm_stats`，供输出反归一化使用
  - `record_symbol_norm()` 将16只股票各自的统计量写入 `symbol_norm_map`
- **Stock_Data mode=2 初始化** (`common.py`)
  - 预测模式不再执行 `mean_list.clear(); std_list.clear()`，避免覆盖已加载的归一化参数
- **DataFrame 布尔歧义修复** (`common.py`)
  - `transformed = transformed or frame` → `if transformed is None: transformed = frame`
  - 修复 `The truth value of a DataFrame is ambiguous` 崩溃，per_symbol 统计从此可正常生成
- **模型文件搜索兼容 `_preN` 后缀** (`predict.py`)
  - `test()` 函数优先匹配 `_pre5_Model.pkl` 等多步权重
  - 兜底 `glob` 扫描 `_pre*_Model*.pkl` 通配
- **预测模式切换** (`predict.py`, `gradio_app.py`)
  - 从滚动预测（`predict_days=-5`，特征不更新导致自回归崩塌）切换为**直接间隔预测**（`predict_days=5`，模型多步头一次性输出）
- **预测日期对齐** (`predict.py`)
  - 滚动模式：`date_obj` 改用 `_spliced.iloc[step+SEQ_LEN]` 实际日期，不再用 `timedelta` 生成未来日期
  - 间隔模式：`actual_df` 取 `_spliced[SEQ_LEN:SEQ_LEN+predict_days]` 与预测逐行匹配
- **间隔预测维度解析** (`predict.py`)
  - 模型输出 `(batch, predict_days, 4)` → `squeeze(0)` → 逐 step 迭代，修复 `TypeError: only length-1 arrays can be converted to Python scalars`
- **偏差修正全流程** (`predict.py`, `diagnostics.py`)
  - 全局禁用 → 清理历史错误文件 → 重新启用
  - 新增 `distribution_out` 调试日志，确认偏差写入和加载

### Fixed
- **#1** `init.py` `LEARNING_RATE=1e-5` → 所有权重≈0，LSTM输出恒为0 → 改为0.001
- **#2** `init.py` `WEIGHT_DECAY=0.05` → 过度正则化 → 改为0.0001
- **#3** `init.py` `WARMUP_STEPS=60000` → CustomSchedule永在预热阶段 → 改为1000
- **#4** `train.py` CustomSchedule 实例化后从未传入 Trainer → 学习率始终为初始值 → 增加 fallback
- **#5** `init.py` `safe_save=False` → 可能保存损坏模型 → 改为True
- **#6** `common.py:1200` DataFrame 布尔歧义 → per_symbol 统计全空 → 显式 None 判断
- **#7** `predict.py` 反归一化索引越界 → IndexError 崩溃 → 增加边界检查
- **#8** 滚动预测特征零填充 → 第2步起模型输入全是0 → 复用真实行特征
- **#9** per_symbol 归一化参数从未保存 → 600519（1200元）用全局mean=141预测出590 → 独立统计
- **#10** 偏差修正文件 -712 巨幅偏移 → 预测全毁 → 清理并重建
- **#11** Gradio 下拉框 `"LSTM (07-17 16:32)"` 标签 → `selected_model.upper()` 得到无效模型名 → `split(" (")[0]` 提取
- **#12** Gradio `refresh_lists` → `gr.Dropdown()` 返回值不更新组件 → 改用 `gr.update()`
- **#13** 预测日期为未来、实际数据为过去 → 图表无重叠 → RMSE=0 → 日期对齐修复

### Data
- 2026-07-17 通过 Tencent API 重新获取全部16只股票5分钟K线，每只800条，日期范围 2025-03-24 ~ 2026-07-17
- 预处理 `data_preprocess.py` 生成新版 `pkl_handle/train.pkl`

### Training
- 2026-07-17 GPU (RTX 4060 Laptop) 训练 LSTM，500 epoch，`predict_days=5`
- 模型输出：`LSTM_out4_time5_pre5_Model.pkl` (1.4MB)

---

## [2.1.0] - 2026-07-11

### Added
- 偏差修正诊断日志：`distribution_out` 内容打印、bias 保存确认
- 预测 raw 模型输出日志：`[LOG] Raw model output (first 4): [...]`

### Changed
- 偏差修正全局禁用（历史 -712 错误偏移破坏预测）
- `PREDICT_STEPS` 从 -1 改为 -5（5步滚动预测）

### Fixed
- 单步预测 RMSE 616（pred ~590 vs actual ~1205）→ per_symbol 归一化修复后降至合理范围
- Config `target_mode` 确认：log_return 模式，修正反归一化理解

---

## [2.0.1] - 2026-07-09

### Fixed
- Gradio asyncio Windows 兼容：`asyncio.set_event_loop_policy(WindowsSelectorEventLoopPolicy)`
- Gradio `server_name="127.0.0.1"`, `inbrowser=False` 防止启动崩溃

---

## [2.0.0] - 2025-12-28

### Added
- 迁移核心代码至 `src/stock_prediction/`，统一包结构并引入配置模块 `config.py`
- 新增 `scripts/` 目录作为命令行入口，补齐测试用例与 Makefile

### Fixed
- 旧版导入路径异常与 `is_number()` 正则匹配问题

---

## [1.0.0] - 2025-06-28

### Added
- 初始版本：LSTM / Transformer / HYBRID / PTFT_VSSM 等多模型股票预测框架
- 腾讯 API 5分钟K线数据获取
- CSV→PKL 预处理管线
- 基础 matplotlib 预测对比图
- `config/config.yaml` 统一配置
- 技术指标计算（MACD/KDJ/RSI/BOLL/CCI/ATR 等30维特征）
