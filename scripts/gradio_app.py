#!/usr/bin/env python
# coding: utf-8


import json
import sys
import asyncio
import subprocess
from datetime import datetime
from pathlib import Path

if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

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
    canonical_symbol,
)
import stock_prediction.predict as _predict_module
# 偏置修正：predict() 会自动从 output/bias_*.json 加载并应用偏置修正，
# 让前端预测显示修正后（更接近真实）的结果。无需 monkey-patch。

_model_ready = False
_current_model_type = "LSTM"
_current_predict_days = 5
_stock_codes = sorted([p.stem for p in (ROOT / "stock_daily").glob("*.csv")])

PYTHON = sys.executable


# ============================================================
# 步骤 1: 获取数据
# ============================================================
# 全局：最近一次数据获取的完整日志（供展开按钮显示）
_last_fetch_log = ""


def fetch_data(progress=gr.Progress()):
    global _last_fetch_log
    progress(0.0, desc="读取股票列表...")
    stock_list_file = ROOT / "config" / "stock_list.txt"
    if not stock_list_file.exists():
        return "[错误] 未找到 config/stock_list.txt"

    codes = [l.strip() for l in open(stock_list_file, 'r', encoding='utf-8').readlines()
             if l.strip() and not l.strip().startswith('#')]
    if not codes:
        return "[错误] stock_list.txt 为空"

    progress(0.1, desc=f"开始获取 {len(codes)} 只股票数据...")
    try:
        # 把股票列表通过 --code 参数传给 getdata.py（逗号分隔）
        code_args = ",".join(codes)
        result = subprocess.run(
            [PYTHON, str(ROOT / "scripts" / "getdata.py"), "--code", code_args],
            cwd=str(ROOT), capture_output=True, text=True, timeout=900,
        )
        global _stock_codes
        _stock_codes = sorted([p.stem for p in (ROOT / "stock_daily").glob("*.csv")])
        progress(1.0, desc="数据获取完成!")

        # 保存完整日志（含子进程输出），仅用于展开时查看
        out = result.stdout if result.stdout else ""
        err = result.stderr if result.stderr else ""
        _last_fetch_log = ""
        if out:
            _last_fetch_log += "--- 标准输出 ---\n" + out
        if err:
            _last_fetch_log += "\n--- 标准错误 ---\n" + err

        # 返回摘要：只显示成功与否，不展开日志
        summary = f"[成功] 获取完成，{len(_stock_codes)} 只股票数据已更新"
        if result.returncode != 0 or err:
            summary = f"[警告] 获取完成但存在异常（{len(_stock_codes)} 只股票），可点击下方展开查看日志"
        return summary
    except subprocess.TimeoutExpired:
        return "[警告] 数据获取超时"
    except Exception as e:
        return f"[错误] 失败: {e}"


def show_fetch_log():
    """展开显示最近一次数据获取的完整日志"""
    global _last_fetch_log
    if not _last_fetch_log.strip():
        return "（暂无日志，请先点击「获取最新股票数据」）"
    return "```\n" + _last_fetch_log[-4000:] + "\n```"


def toggle_fetch_log(expanded: bool):
    """点击展开/收起按钮，切换日志框显示状态"""
    global _last_fetch_log
    new_state = not expanded
    if new_state:
        content = _last_fetch_log if _last_fetch_log.strip() else "（暂无日志，请先点击「获取最新股票数据」）"
    else:
        content = ""
    return gr.update(visible=new_state, value=content), new_state


# ============================================================
# 步骤 2: 数据预处理
# ============================================================
def preprocess_data(progress=gr.Progress()):
    daily_dir = ROOT / "stock_daily"
    csv_files = list(daily_dir.glob("*.csv"))
    if not csv_files:
        return "[错误] 无 CSV 文件，请先获取数据"

    progress(0.3, desc=f"预处理 {len(csv_files)} 个文件...")
    try:
        result = subprocess.run(
            [PYTHON, str(ROOT / "scripts" / "data_preprocess.py")],
            cwd=str(ROOT), capture_output=True, text=True, timeout=300,
        )
        progress(1.0, desc="预处理完成!")
        out = result.stdout[-500:] if result.stdout else ""
        return f"[成功] 预处理完成\n\n```\n{out}\n```"
    except subprocess.TimeoutExpired:
        return "[警告] 超时"
    except Exception as e:
        return f"[错误] 失败: {e}"


# ============================================================
# 步骤 3: 训练模型
# ============================================================
# 训练速度基准（秒/轮，基于历史实测：LSTM 500轮约2h16m，即约16.5s/轮）
# 其他模型按相对 LSTM 的复杂度估算
_EPOCH_SECONDS = {
    "LSTM": 16.5,
    "BILSTM": 22.0,
    "TCN": 28.0,
    "TRANSFORMER": 35.0,
    "HYBRID": 50.0,
}


def estimate_train_time(model_type: str, epochs) -> str:
    """根据模型类型和轮次估算训练时长"""
    try:
        epochs = int(epochs)
    except (TypeError, ValueError):
        return ""
    if epochs <= 0:
        return ""
    sec_per_epoch = _EPOCH_SECONDS.get(str(model_type).upper(), 16.5)
    total_sec = sec_per_epoch * epochs
    if total_sec < 60:
        return f"预计约 {total_sec:.0f} 秒"
    if total_sec < 3600:
        return f"预计约 {total_sec/60:.1f} 分钟"
    return f"预计约 {total_sec/3600:.1f} 小时"


def train_new_model(model_type: str, epochs, predict_steps, progress=gr.Progress()):
    global _model_ready, _current_model_type, _current_predict_days

    if not model_type:
        return "[错误] 请选择模型类型"

    # 强制转 int（gr.Number 可能返回 float），并校验正数
    try:
        epochs = int(epochs)
        predict_steps = int(predict_steps)
    except (TypeError, ValueError):
        return "[错误] 训练轮次/预测步数必须是正整数"
    if epochs <= 0 or predict_steps <= 0:
        return "[错误] 训练轮次/预测步数必须大于0"

    _current_model_type = model_type.upper()
    _current_predict_days = predict_steps

    pkl_path = ROOT / "pkl_handle" / "train.pkl"
    if not pkl_path.exists():
        return "[错误] 未找到 train.pkl，请先执行数据预处理"

    progress(0.05, desc=f"准备训练 {_current_model_type}...")

    # 删除旧模型
    model_dir = ROOT / "models" / "GenericData" / _current_model_type
    if model_dir.exists():
        for old in model_dir.glob(f"{_current_model_type}_out*_Model*.pkl"):
            old.unlink()

    progress(0.1, desc=f"训练 {epochs}轮 {predict_steps}步...")

    try:
        cmd = [
            PYTHON, str(ROOT / "scripts" / "train.py"),
            "--mode", "train",
            "--model", _current_model_type.lower(),
            "--pkl", "1",
            "--epoch", str(epochs),
            "--predict_days", str(predict_steps),
        ]

        proc = subprocess.Popen(
            cmd, cwd=str(ROOT),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )

        output_lines = []
        current_epoch = 0
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                output_lines.append(line)
                # 解析 [EPOCH] 行获取真实轮次和loss
                if line.startswith('[EPOCH]'):
                    parts = line.split('|')
                    if parts:
                        ep_part = parts[0].replace('[EPOCH]', '').strip()
                        try:
                            current_epoch = int(ep_part.split('/')[0])
                            pct = min(0.9, current_epoch / epochs)
                            loss_info = parts[1].strip() if len(parts) > 1 else ''
                            progress(pct, desc=f"Epoch {current_epoch}/{epochs} {loss_info}")
                        except:
                            pass

        proc.wait(timeout=3600)

        if proc.returncode != 0:
            return f"[错误] 训练失败 (退出码 {proc.returncode})\n{''.join(output_lines[-15:])}"

        candidates = list(model_dir.glob(f"{_current_model_type}_out*_Model*.pkl")) if model_dir.exists() else []
        if not candidates:
            return "[错误] 未生成模型文件"

        _model_ready = True
        _gen_per_symbol_norm()

        progress(1.0, desc="训练完成!")
        return f"[成功] 训练完成！\n模型: {_current_model_type}\n轮次: {epochs}\n步数: {predict_steps}\n文件: {candidates[-1].name}"

    except subprocess.TimeoutExpired:
        return "[警告] 训练超时（>1小时）"
    except Exception as e:
        return f"[错误] 异常: {e}"


def _gen_per_symbol_norm():
    """训练后自动生成 per_symbol 归一化参数"""
    try:
        from stock_prediction.common import normalize_date_column, ensure_queue_compatibility, feature_engineer
        from stock_prediction.init import INPUT_DIMENSION, show_list, name_list
        import dill, queue as _q

        train_pkl = ROOT / "pkl_handle" / "train.pkl"
        if not train_pkl.exists():
            return

        with open(train_pkl, 'rb') as f:
            dq = ensure_queue_compatibility(dill.load(f))

        items = []
        while not dq.empty():
            try: items.append(dq.get_nowait())
            except _q.Empty: break

        symbol_data = {}
        for item in items:
            try:
                sym = str(item['ts_code'].iloc[0]).zfill(6)
            except: continue
            symbol_data.setdefault(sym, []).append(item.copy())

        all_numeric, per_symbol_stats = [], {}
        for sym, frames in symbol_data.items():
            merged = frames[0].copy()
            for f in frames[1:]:
                merged = merged._append(f, ignore_index=True) if hasattr(merged, '_append') else merged.append(f, ignore_index=True)
            merged = normalize_date_column(merged)
            try: merged = feature_engineer.transform(merged)
            except: pass
            numeric = merged.select_dtypes(include=[np.number]).drop(columns=['_symbol_index','ts_code'], errors='ignore')
            if numeric.shape[1] > INPUT_DIMENSION:
                numeric = numeric.iloc[:, :INPUT_DIMENSION]
            arr = np.nan_to_num(numeric.to_numpy(dtype=np.float64), nan=0, posinf=0, neginf=0)
            all_numeric.append(arr)
            means = [float(m) if np.isfinite(m) else 0.0 for m in arr.mean(axis=0)]
            stds = [1.0 if (not np.isfinite(s) or s < 1e-8) else float(s) for s in arr.std(axis=0)]
            per_symbol_stats[sym] = {'mean_list': means, 'std_list': stds}

        all_arr = np.concatenate(all_numeric, axis=0)
        global_mean = [float(m) if np.isfinite(m) else 0.0 for m in all_arr.mean(axis=0)]
        global_std = [1.0 if (not np.isfinite(s) or s < 1e-8) else float(s) for s in all_arr.std(axis=0)]

        norm = {
            'mean_list': global_mean, 'std_list': global_std,
            'show_list': list(show_list), 'name_list': list(name_list),
            'version': 2, 'per_symbol': per_symbol_stats
        }

        mtype = _current_model_type
        for suffix in ['_norm_params.json', '_norm_params_best.json']:
            path = ROOT / "models" / "GenericData" / mtype / f"{mtype}_out4_time5{suffix}"
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(norm, f, ensure_ascii=False, indent=2)
        print(f"[Gradio] per_symbol norm for {len(per_symbol_stats)} stocks")
    except Exception as e:
        print(f"[Gradio] per_symbol norm failed: {e}")


# ============================================================
# 步骤 4: 加载已有模型
# ============================================================
def load_existing_model(selected_model: str, progress=gr.Progress()):
    global _model_ready, _current_model_type, _current_predict_days

    if not selected_model:
        return "请选择一个模型"

    # 从下拉标签提取模型类型（例如 "LSTM (07-17 16:32)" -> "LSTM"）
    model_name = selected_model.split(" (")[0].strip().upper()
    _current_model_type = model_name
    _current_predict_days = 5

    progress(0.1, desc=f"初始化 {_current_model_type}...")
    try:
        predict_module.device = torch.device("cpu")
        predict_module.args.test_gpu = 0
        predict_module.NUM_WORKERS = 0

        global_args = predict_parser.parse_args([])
        global_args.model = _current_model_type.lower()
        global_args.cpu = 1
        global_args.test_gpu = 0
        global_args.predict_days = _current_predict_days
        for attr in vars(global_args):
            setattr(predict_args, attr, getattr(global_args, attr))

        s = _stock_codes[0] if _stock_codes else "000001"
        _init_models(s)

        model_dir = ROOT / "models" / "GenericData" / _current_model_type
        candidates = sorted(model_dir.glob(f"{_current_model_type}_out*_Model.pkl")) if model_dir.exists() else []
        if not candidates:
            return "[错误] 未找到已训练模型"

        _model_ready = True
        progress(1.0, desc="就绪!")
        return f"[成功] [{_current_model_type}] 模型已加载 ({candidates[-1].name})"
    except Exception as e:
        return f"[错误] 加载失败: {e}"


# ============================================================
# 步骤 5: 预测验证
# ============================================================
def predict_and_compare(stock_code: str, progress=gr.Progress()):
    global _current_model_type, _current_predict_days

    if not _model_ready:
        return None, "请先训练或加载模型"

    mt = _current_model_type
    ps = _current_predict_days

    progress(0.05, desc=f"预测 {stock_code} (直接{ps}步)...")
    try:
        predict_module.device = torch.device("cpu")
        predict_module.args.test_gpu = 0
        predict_module.NUM_WORKERS = 0

        ga = predict_parser.parse_args([])
        ga.model = mt.lower()
        ga.cpu = 1
        ga.test_gpu = 0
        ga.test_code = stock_code
        ga.predict_days = ps  # 正数=间隔预测，模型一次直接输出5步
        for attr in vars(ga):
            setattr(predict_args, attr, getattr(ga, attr))

        progress(0.2, desc="加载权重...")
        _init_models(stock_code)

        progress(0.3, desc="推理中...")
        predict([stock_code])

        progress(0.6, desc="读取预测数据...")
        csv_dir = ROOT / "png" / "predict"
        csv_files = {}
        for col in ["open", "high", "low", "close"]:
            pattern = f"{stock_code}_{mt}_predict_{col}_*.csv"
            matches = sorted(csv_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
            if matches:
                csv_files[col] = matches[0]

        if not csv_files:
            return None, f"未找到 {stock_code} 的预测数据"

        progress(0.75, desc="生成图表...")
        col_names = {"open": "Open", "high": "High", "low": "Low", "close": "Close"}
        fig, axes = plt.subplots(2, 2, figsize=(16, 11))
        fig.suptitle(f"{stock_code} {mt} {ps}步直接预测 vs 真实", fontsize=15, fontweight="bold")

        for ax_idx, (csv_key, col_display) in enumerate(col_names.items()):
            ax = axes[ax_idx // 2][ax_idx % 2]
            csv_path = csv_files.get(csv_key)
            if csv_path and csv_path.exists():
                df = pd.read_csv(csv_path)
                df["Date"] = pd.to_datetime(df["Date"])
                df = df.sort_values("Date")
                actual = df.dropna(subset=["Actual"])
                forecast = df.dropna(subset=["Forecast"])
                if not actual.empty:
                    ax.plot(actual["Date"], actual["Actual"], marker="o", markersize=4,
                            linewidth=1.5, color="#2ecc71", label="真实", zorder=3)
                if not forecast.empty:
                    ax.plot(forecast["Date"], forecast["Forecast"], marker="s", markersize=5,
                            linewidth=1.8, linestyle="--", color="#e74c3c", label="预测", zorder=4)
                merged = df.dropna(subset=["Actual", "Forecast"])
                if len(merged) >= 1:
                    rmse_v = np.sqrt(np.mean((merged["Actual"] - merged["Forecast"]) ** 2))
                    mask = merged["Actual"] != 0
                    mape_v = np.mean(np.abs((merged["Actual"][mask] - merged["Forecast"][mask]) / merged["Actual"][mask])) * 100 if mask.any() else float("nan")
                    ax.set_title(f"{col_display} | RMSE={rmse_v:.4f} MAPE={mape_v:.1f}%", fontsize=12)
                else:
                    ax.set_title(col_display, fontsize=12)
            ax.set_xlabel("")
            ax.grid(True, linestyle="--", alpha=0.3)
            ax.legend(loc="upper left")
            fig.autofmt_xdate(rotation=30)

        # 指标表格
        metrics_text_lines = [f"## {stock_code} 预测准确率\n"]
        metrics_text_lines.append("| 指标 | Open | High | Low | Close |")
        metrics_text_lines.append("|------|------|------|------|-------|")

        metrics_dir = ROOT / "output"
        pattern = f"metrics_{stock_code}_{mt}_*.json"
        metric_files = sorted(metrics_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
        metrics_json = None
        if metric_files:
            try:
                with open(metric_files[0], 'r', encoding='utf-8') as f:
                    metrics_json = json.load(f)
            except: pass

        if metrics_json and "regression" in metrics_json:
            reg = metrics_json["regression"]
            for mn in ["rmse", "mape", "mae"]:
                row = f"| {mn.upper()} |"
                for col in ["Open", "High", "Low", "Close"]:
                    cd = reg.get(col, {})
                    if cd:
                        if mn == "rmse":
                            row += f" {cd.get('rmse', float('nan')):.4f} |"
                        elif mn == "mape":
                            # mape() 已返回百分比数值（如 2.65 表示 2.65%），直接显示
                            row += f" {cd.get('mape', float('nan')):.2f}% |"
                        else:
                            dist = metrics_json.get("distribution", {}).get(col, {})
                            row += f" {dist.get('mae', float('nan')):.4f} |"
                    else:
                        row += " N/A |"
                metrics_text_lines.append(row)
        else:
            for mn in ["RMSE", "MAPE", "MAE"]:
                row = f"| {mn} |"
                for ck in ["open", "high", "low", "close"]:
                    cp = csv_files.get(ck)
                    if cp and cp.exists():
                        df = pd.read_csv(cp)
                        m = df.dropna(subset=["Actual", "Forecast"])
                        if len(m) > 0:
                            a, f = m["Actual"].values, m["Forecast"].values
                            if mn == "RMSE":
                                row += f" {np.sqrt(np.mean((a-f)**2)):.4f} |"
                            elif mn == "MAPE":
                                mask = a != 0
                                row += f" {np.mean(np.abs((a[mask]-f[mask])/a[mask]))*100:.2f}% |" if mask.any() else " N/A |"
                            else:
                                row += f" {np.mean(np.abs(a-f)):.4f} |"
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


def refresh_lists():
    global _stock_codes
    _stock_codes = sorted([p.stem for p in (ROOT / "stock_daily").glob("*.csv")])
    models = _scan_models()
    return (
        gr.update(choices=_stock_codes, value=_stock_codes[0] if _stock_codes else ""),
        gr.update(choices=models, value=models[0] if models else ""),
        f"共 {len(_stock_codes)} 只股票",
    )


def _scan_models():
    available = []
    model_root = ROOT / "models" / "GenericData"
    if model_root.exists():
        for d in sorted(model_root.iterdir()):
            if d.is_dir() and list(d.glob("*_Model*.pkl")):
                mtime = datetime.fromtimestamp(next(d.glob("*_Model*.pkl")).stat().st_mtime)
                available.append(f"{d.name} ({mtime.strftime('%m-%d %H:%M')})")
    return available if available else ["(无已训练模型)"]


# ============================================================
# UI
# ============================================================
with gr.Blocks(title="股票预测验证平台", theme=gr.themes.Soft()) as app:
    gr.Markdown("# 股票预测验证平台\n**获取数据 -> 预处理 -> 训练模型 -> 图表验证**")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 步骤1: 获取数据")
            btn_fetch = gr.Button("获取最新股票数据", variant="primary", size="lg")
            fetch_status = gr.Markdown("点击获取16只股票5分钟K线数据")
            btn_show_fetch_log = gr.Button("展开/收起获取日志", size="sm")
            fetch_log_box = gr.Textbox(label="获取详细日志", visible=False, lines=15, max_lines=30, interactive=False)

        with gr.Column(scale=1):
            gr.Markdown("### 步骤2: 数据预处理")
            btn_preprocess = gr.Button("预处理为训练格式", variant="primary", size="lg")
            preprocess_status = gr.Markdown("将CSV转换为PKL训练文件")

    gr.Markdown("---")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 步骤3: 训练/加载模型")

            model_choices = _scan_models()
            model_dropdown = gr.Dropdown(
                choices=model_choices, value=model_choices[0] if model_choices else "",
                label="已有模型", interactive=True,
            )

            with gr.Row():
                new_model_type = gr.Dropdown(
                    choices=["LSTM", "HYBRID", "TRANSFORMER", "BILSTM", "TCN"],
                    value="LSTM", label="新建模型类型",
                )
                epochs_input = gr.Number(value=50, label="训练轮次", precision=0)
                predict_steps_slider = gr.Slider(1, 10, value=5, step=1, label="预测步数")

            with gr.Row():
                btn_train_new = gr.Button("训练新模型", variant="primary", size="lg")
                btn_load = gr.Button("加载已有模型", variant="secondary", size="lg")

            epoch_estimate_md = gr.Markdown(
                estimate_train_time("LSTM", 50), elem_id="epoch_estimate"
            )
            train_status = gr.Markdown("等待操作...")

        with gr.Column(scale=1):
            gr.Markdown("### 步骤4: 预测验证")

            stock_dropdown = gr.Dropdown(
                choices=_stock_codes, value=_stock_codes[0] if _stock_codes else "",
                label="股票代码", interactive=True,
            )
            btn_predict = gr.Button("预测 & 对比图表", variant="primary", size="lg")
            btn_refresh = gr.Button("刷新列表", size="sm")
            refresh_info = gr.Markdown("")

    gr.Markdown("---")

    with gr.Row():
        with gr.Column(scale=3):
            gr.Markdown("### 预测对比图")
            plot_output = gr.Plot(label="图表")
        with gr.Column(scale=1):
            gr.Markdown("### 准确率指标")
            metrics_output = gr.Markdown("选择股票后点击预测查看")

    # 事件绑定
    btn_fetch.click(fn=fetch_data, outputs=fetch_status)
    btn_preprocess.click(fn=preprocess_data, outputs=preprocess_status)
    btn_train_new.click(fn=train_new_model, inputs=[new_model_type, epochs_input, predict_steps_slider], outputs=train_status)
    btn_load.click(fn=load_existing_model, inputs=model_dropdown, outputs=train_status)
    btn_predict.click(fn=predict_and_compare, inputs=stock_dropdown, outputs=[plot_output, metrics_output])
    btn_refresh.click(fn=refresh_lists, outputs=[stock_dropdown, model_dropdown, refresh_info])

    # 获取日志展开/收起
    fetch_log_state = gr.State(False)
    btn_show_fetch_log.click(
        fn=toggle_fetch_log, inputs=fetch_log_state,
        outputs=[fetch_log_box, fetch_log_state],
    )

    # 训练轮次/模型类型变化时实时更新预计时间
    new_model_type.change(
        fn=estimate_train_time, inputs=[new_model_type, epochs_input], outputs=epoch_estimate_md
    )
    epochs_input.change(
        fn=estimate_train_time, inputs=[new_model_type, epochs_input], outputs=epoch_estimate_md
    )

if __name__ == "__main__":
    # 手动探测 7860-7879 中的空闲端口，避免端口占用导致启动失败
    import socket
    _port = None
    for _p in range(7860, 7880):
        _sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            _sock.bind(("127.0.0.1", _p))
            _port = _p
            break
        except OSError:
            continue
        finally:
            _sock.close()
    if _port is None:
        _port = 7860
    print(f"[INFO] 使用端口: {_port}")
    app.launch(server_name="127.0.0.1", server_port=_port, share=False, inbrowser=False)
