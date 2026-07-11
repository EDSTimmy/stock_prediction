#!/usr/bin/env python
# coding: utf-8
"""
Gradio 股票预测验证应用 —— 对比真实数据与模型预测，可视化差异 + 准确率指标

用法:
  python scripts/gradio_app.py
  浏览器打开 http://127.0.0.1:7860
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import gradio as gr
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import stock_prediction.predict as predict_module

from stock_prediction.predict import (
    _init_models, predict, parser as predict_parser, args as predict_args,
    DefaultArgs, canonical_symbol,
)

# 禁用偏差修正（Gradio 单步预测场景下偏差修正会累积错误）
import stock_prediction.predict as _predict_module
_predict_module.load_bias_corrections = lambda *a, **kw: {}

# 全局状态
_model_ready = False
_stock_codes = sorted([p.stem for p in (ROOT / "stock_daily").glob("*.csv")])


def scan_trained_models():
    """扫描所有已训练的模型，返回 [(显示名, model_type), ...]"""
    available = []
    model_root = ROOT / "models" / "GenericData"
    if model_root.exists():
        for model_dir in sorted(model_root.iterdir()):
            if not model_dir.is_dir():
                continue
            pkgs = list(model_dir.glob("*_Model.pkl"))
            if pkgs:
                mtime = datetime.fromtimestamp(pkgs[0].stat().st_mtime)
                label = f"{model_dir.name} ({mtime.strftime('%m-%d %H:%M')})"
                available.append((label, model_dir.name))
    return available if available else [("(无已训练模型)", "")]


def train_model(selected_model: str, progress=gr.Progress()):
    """训练/加载指定模型"""
    global _model_ready

    progress(0.0, desc="检查模型...")
    if not selected_model:
        return "请先选择一个模型类型"

    model_type = selected_model.upper() if selected_model else "HYBRID"

    progress(0.05, desc="初始化参数...")
    global_args = predict_parser.parse_args([])
    global_args.model = model_type.lower()
    global_args.cpu = 1
    global_args.test_gpu = 0
    global_args.epoch = 3
    for attr in vars(global_args):
        setattr(predict_args, attr, getattr(global_args, attr))

    progress(0.15, desc="构建模型架构...")
    _init_models(_stock_codes[0])

    progress(0.35, desc="查找已有权重...")
    model_dir = ROOT / "models" / "GenericData" / model_type
    candidates = sorted(model_dir.glob(f"{model_type}_out*_Model.pkl")) if model_dir.exists() else []
    if candidates:
        print(f"[Gradio] 使用已有模型: {candidates[-1].name}")
        progress(0.7, desc="权重已就绪")
    else:
        progress(0.4, desc="首次使用，正在训练模型 (约2-3分钟)...")
        import subprocess
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "train.py"),
             "--mode", "train", "--model", model_type.lower(), "--pkl", "1",
             "--epoch", "3", "--cpu", "1"],
            cwd=str(ROOT), check=False, timeout=600,
        )
        progress(0.9, desc="训练完成")

    _model_ready = True
    progress(1.0, desc="就绪!")
    return f"[{model_type}] 模型就绪，可以开始预测"


def predict_and_compare(stock_code: str, selected_model: str, progress=gr.Progress()):
    """多步预测 + 折线图对比"""
    if not _model_ready:
        return None, "请先点击「训练/加载模型」"

    model_type = selected_model.upper() if selected_model else "HYBRID"
    PREDICT_STEPS = 5  # 预测未来 5 个时间点（5分钟级）
    progress(0.05, desc=f"预测 {stock_code} ({PREDICT_STEPS}步)...")

    try:
        # GPU 推理 + 禁用多进程 worker
        if torch.cuda.is_available():
            predict_module.device = torch.device("cuda")
        else:
            predict_module.device = torch.device("cpu")
        predict_module.args.test_gpu = 1
        predict_module.NUM_WORKERS = 0

        progress(0.12, desc="构建参数...")
        global_args = predict_parser.parse_args([])
        global_args.model = model_type.lower()
        global_args.cpu = 0
        global_args.test_gpu = 1
        global_args.test_code = stock_code
        global_args.predict_days = PREDICT_STEPS  # 正数=批量模式，一次出全部5步
        for attr in vars(global_args):
            setattr(predict_args, attr, getattr(global_args, attr))

        progress(0.2, desc="加载模型权重...")
        _init_models(stock_code)

        progress(0.3, desc="推理中...")
        predict([stock_code])

        progress(0.6, desc="读取预测数据...")
        # 找到最新生成的 CSV 文件（predict 内部会导出）
        csv_dir = ROOT / "png" / "predict"
        csv_files = {}
        for col in ["open", "high", "low", "close"]:
            pattern = f"{stock_code}_{model_type}_predict_{col}_*.csv"
            matches = sorted(csv_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
            if matches:
                csv_files[col] = matches[0]

        if not csv_files:
            return None, f"未找到 {stock_code} 的预测数据文件"

        progress(0.75, desc="生成折线图...")
        col_names = {"open": "Open", "high": "High", "low": "Low", "close": "Close"}
        fig, axes = plt.subplots(2, 2, figsize=(16, 11))
        fig.suptitle(f"{stock_code} 预测 vs 真实 ({PREDICT_STEPS}步)", fontsize=15, fontweight="bold")

        for ax_idx, (csv_key, col_display) in enumerate(col_names.items()):
            ax = axes[ax_idx // 2][ax_idx % 2]
            csv_path = csv_files.get(csv_key)

            if csv_path and csv_path.exists():
                df = pd.read_csv(csv_path)
                df["Date"] = pd.to_datetime(df["Date"])
                df = df.sort_values("Date")

                actual = df.dropna(subset=["Actual"])
                forecast = df.dropna(subset=["Forecast"])

                # 真实值折线（实线+圆点）
                if not actual.empty:
                    ax.plot(actual["Date"], actual["Actual"], marker="o", markersize=4,
                            linewidth=1.5, color="#2ecc71", label="真实", zorder=3)

                # 预测值折线（虚线+方块）
                if not forecast.empty:
                    ax.plot(forecast["Date"], forecast["Forecast"], marker="s", markersize=5,
                            linewidth=1.8, linestyle="--", color="#e74c3c", label="预测", zorder=4)

                # 标题加指标
                merged = df.dropna(subset=["Actual", "Forecast"])
                if len(merged) >= 1:
                    rmse_v = np.sqrt(np.mean((merged["Actual"] - merged["Forecast"]) ** 2))
                    mask = merged["Actual"] != 0
                    mape_v = np.mean(np.abs((merged["Actual"][mask] - merged["Forecast"][mask]) / merged["Actual"][mask])) * 100 if mask.any() else float("nan")
                    ax.set_title(f"{col_display}  |  RMSE={rmse_v:.4f}  MAPE={mape_v:.1f}%", fontsize=12)
                else:
                    ax.set_title(col_display, fontsize=12)

            ax.set_xlabel("")
            ax.grid(True, linestyle="--", alpha=0.3)
            ax.legend(loc="upper left")
            fig.autofmt_xdate(rotation=30)

        # 构建指标表（从CSV直接计算）
        metrics_text_lines = [f"## {stock_code} 预测准确率\n"]
        metrics_text_lines.append("| 指标 | Open | High | Low | Close |")
        metrics_text_lines.append("|------|------|------|------|-------|")
        for metric_name in ["RMSE", "MAPE", "MAE"]:
            row = f"| {metric_name} |"
            for csv_key in ["open", "high", "low", "close"]:
                csv_path = csv_files.get(csv_key)
                if csv_path and csv_path.exists():
                    df = pd.read_csv(csv_path)
                    merged = df.dropna(subset=["Actual", "Forecast"])
                    if len(merged) > 0:
                        actual = merged["Actual"].values
                        forecast = merged["Forecast"].values
                        if metric_name == "RMSE":
                            v = np.sqrt(np.mean((actual - forecast) ** 2))
                            row += f" {v:.4f} |"
                        elif metric_name == "MAPE":
                            mask = actual != 0
                            v = np.mean(np.abs((actual[mask] - forecast[mask]) / actual[mask])) * 100 if mask.any() else float("nan")
                            row += f" {v:.2f}% |"
                        else:  # MAE
                            v = np.mean(np.abs(actual - forecast))
                            row += f" {v:.4f} |"
                    else:
                        row += " N/A |"
                else:
                    row += " N/A |"
            metrics_text_lines.append(row)

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        progress(1.0, desc="完成!")
        return fig, "\n".join(metrics_text_lines)

    except Exception as e:
        import traceback
        return None, f"预测失败:\n```\n{traceback.format_exc()}\n```"


def list_csv_stats():
    """列出所有 CSV 的基本统计"""
    lines = ["| 股票 | 行数 | 日期范围 |", "|------|------|----------|"]
    for code in _stock_codes:
        p = ROOT / "stock_daily" / f"{code}.csv"
        if p.exists():
            df = pd.read_csv(p, dtype={"trade_date": str})
            dates = pd.to_datetime(df["trade_date"], format="%Y%m%d %H%M%S")
            lines.append(f"| {code} | {len(df)} | {dates.min().strftime('%m-%d')} ~ {dates.max().strftime('%m-%d')} |")
    return "\n".join(lines)


# ========== Gradio UI ==========
with gr.Blocks(title="股票预测验证平台") as app:
    gr.Markdown("# 股票预测验证平台\n对比模型预测与真实数据的差异，直观评估准确率")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 步骤 1：选择并加载模型")
            model_choices_init = scan_trained_models()
            model_dropdown = gr.Dropdown(
                choices=[(label, mtype) for label, mtype in model_choices_init],
                value=model_choices_init[0][1] if model_choices_init else "",
                label="模型类型", interactive=True,
            )
            btn_train = gr.Button("训练/加载模型", variant="primary", size="lg")
            status_text = gr.Markdown("等待操作...")

            gr.Markdown("### 步骤 2：选择股票")
            stock_dropdown = gr.Dropdown(
                choices=_stock_codes, value=_stock_codes[0] if _stock_codes else "",
                label="股票代码", interactive=True,
            )
            btn_predict = gr.Button("预测 & 对比", variant="secondary", size="lg")

            gr.Markdown("### 数据概览")
            stats_md = gr.Markdown(list_csv_stats())

        with gr.Column(scale=2):
            gr.Markdown("### 预测对比图")
            plot_output = gr.Plot(label="对比图表")

            gr.Markdown("### 准确率指标")
            metrics_output = gr.Markdown("选择股票后点击预测查看结果")

    btn_train.click(
        fn=train_model,
        inputs=model_dropdown,
        outputs=status_text,
    )
    btn_predict.click(
        fn=predict_and_compare,
        inputs=[stock_dropdown, model_dropdown],
        outputs=[plot_output, metrics_output],
    )


if __name__ == "__main__":
    # 首次启动时同步模型列表
    def on_model_refresh():
        models = scan_trained_models()
        return gr.Dropdown(choices=[c[0] for c in models], value=models[0][0] if models else "")

    app.launch(server_name="0.0.0.0", server_port=7860, share=False, inbrowser=True)
