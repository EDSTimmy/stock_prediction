#!/usr/bin/env python3
"""QuantLab 多周期命令行工具（支持抓取、GPU 训练 6+1 模型、预测与多股差异度检测）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quant_lab.config import load_config  # noqa: E402
from quant_lab.data import MarketDataFetcher  # noqa: E402
from quant_lab.inference import QuantPredictor  # noqa: E402
from quant_lab.training import QuantTrainer, list_model_runs  # noqa: E402


def cmd_fetch(args: argparse.Namespace) -> int:
    cfg = load_config()
    fetcher = MarketDataFetcher(cfg)
    tf = args.timeframe or cfg.data.default_timeframe

    if args.refresh_catalog:
        cnt = fetcher.refresh_catalog()
        print(f"[目录] 全市场 A 股目录已刷新：{cnt} 只")

    codes = (
        [c.strip() for c in args.codes.replace("，", ",").split(",") if c.strip()]
        if args.codes
        else [c for c, _ in fetcher.read_stock_list_file()]
    )
    if not codes:
        print("未指定股票代码且 config/stock_list.txt 为空", file=sys.stderr)
        return 1

    def _cb(evt: dict) -> None:
        if evt.get("message"):
            print(evt["message"], flush=True)

    summary = fetcher.fetch_batch(
        codes=codes,
        lookback_years=args.years,
        include_index=not args.no_index,
        timeframe=tf,
        progress_callback=_cb,
    )
    print(f"\n[汇总/{tf}] 成功 {summary['success_count']} / {summary['total']}，失败 {summary['failed_count']}")
    return 0 if summary["success_count"] > 0 else 1


def cmd_train(args: argparse.Namespace) -> int:
    cfg = load_config()
    trainer = QuantTrainer(cfg)
    tf = args.timeframe or cfg.data.default_timeframe
    model_types = [m.strip() for m in args.models.split(",") if m.strip()]

    def _cb(evt: dict) -> None:
        t = evt.get("type")
        if t in {"log", "model_done"}:
            print(evt.get("message", ""), flush=True)
        elif t == "epoch":
            ep = evt.get("epoch", 0)
            tot = evt.get("total_epochs", 1)
            if ep == 1 or ep == tot or ep % max(1, tot // 5) == 0:
                print(evt.get("message", ""), flush=True)

    manifests = trainer.run_training(
        model_types=model_types,
        timeframe=tf,
        scope=args.scope,
        target_symbol=args.symbol or None,
        seq_len=args.seq_len,
        horizon=args.horizon,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        use_gpu=not args.cpu,
        progress_callback=_cb,
    )
    print(f"\n=== [{tf}] 训练结果汇总 ===")
    for m in manifests:
        tm = m["test_metrics"]
        bm = m["baseline_metrics"]
        dv = m["diversity"]
        nb = m.get("net_backtest") or {}
        nb_str = (
            f" | Net={nb['net_return_pct']:+.2f}%(Ex {nb['excess_net_return_pct']:+.2f}%, SR {nb['net_sharpe']:.2f}, Cost {nb['total_cost_pct']:.2f}%)"
            if nb
            else ""
        )
        print(
            f"- {m['run_id']} ({m['device']}, {m['duration_sec']}s) | "
            f"MAPE={tm['mape']:.3f}% (Naive {bm['mape']:.3f}%, Skill {tm['mape_skill_pct']:+.2f}%) | "
            f"DA={tm['dir_acc_mean']:.2f}% (Top30={tm['high_conf_da_30']:.2f}%, Top20={tm['high_conf_da_20']:.2f}%) | "
            f"IC={tm['ic']:.3f} | PICP={tm['picp']:.1f}% | 相关={dv['mean_pairwise_corr']:.3f}{nb_str}"
        )
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    cfg = load_config()
    predictor = QuantPredictor(cfg)
    run_ids = [r.strip() for r in args.run_ids.split(",") if r.strip()] if args.run_ids else None
    result = predictor.predict_stock(
        args.symbol, run_ids=run_ids, history_days=args.history_days, timeframe=args.timeframe
    )
    print(f"\n=== [{result['timeframe']}] {result['symbol']} {result['name']} 最新 {result['last_close']} ({result['last_date']}) ===")
    for m in result["models"]:
        fut_str = " | ".join(
            f"T+{p['step']}({p['date']}): {p['pred_close']:.2f} ({p['pred_ret_pct']:+.2f}%, 涨{p['up_prob_pct']:.1f}%{'★' if p.get('high_confidence') else ''})"
            for p in m["future"]
        )
        print(f"[{m['display_name']}] {fut_str}")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_eval_diversity(args: argparse.Namespace) -> int:
    import numpy as np

    cfg = load_config()
    predictor = QuantPredictor(cfg)
    tf = args.timeframe or cfg.data.default_timeframe
    runs = list_model_runs(cfg.paths.models_dir, timeframe=tf)
    if not runs:
        print(f"周期 [{tf}] 尚无训练完成的模型", file=sys.stderr)
        return 1

    codes = [c.strip() for c in args.codes.split(",") if c.strip()]
    picked: dict[str, str] = {}
    for r in runs:
        if r["scope"] == "multi" and r["model_type"] not in picked:
            picked[r["model_type"]] = r["run_id"]

    print(f"\n=== [{tf}] 多股未来预测差异度检验 ({', '.join(codes)}) ===")
    for mtype, rid in picked.items():
        series = []
        print(f"\n[{mtype}] run_id={rid}")
        for code in codes:
            res = predictor.predict_stock(code, run_ids=[rid], history_days=40, timeframe=tf)
            m = res["models"][0]
            rets = [p["pred_ret_pct"] for p in m["future"]]
            probs = [p["up_prob_pct"] for p in m["future"]]
            series.append(rets)
            print(f"  {code} {res['name']}: 未来收益%={rets} | 涨概率%={probs}")
        arr = np.asarray(series, dtype=np.float64)
        stds = np.std(arr, axis=0)
        man = next(r for r in runs if r["run_id"] == rid)
        print(f"  -> 各步长横截面收益标准差(%): {[round(float(x), 3) for x in stds]}")
        print(f"  -> 测试集多股成对平均相关系数: {man['diversity']['mean_pairwise_corr']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="QuantLab 多周期量化研究命令行")
    sub = p.add_subparsers(dest="command", required=True)

    pf = sub.add_parser("fetch", help="抓取多周期 A 股前复权 K 线")
    pf.add_argument("--timeframe", default=None, help="15m / 30m / 60m / 1d")
    pf.add_argument("--codes", default="", help="逗号分隔的股票代码（空则读取 config/stock_list.txt）")
    pf.add_argument("--years", type=float, default=None, help="历史年数")
    pf.add_argument("--no-index", action="store_true", help="跳过沪深 300 指数")
    pf.add_argument("--refresh-catalog", action="store_true", help="先刷新全市场股票名称目录")
    pf.set_defaults(func=cmd_fetch)

    pt = sub.add_parser("train", help="训练 6 大异构模型并执行 Stacking 融合")
    pt.add_argument("--timeframe", default=None, help="15m / 30m / 60m / 1d")
    pt.add_argument(
        "--models",
        default="patchtst,itransformer,bigru_attn,lightgbm,xgboost,catboost,ensemble",
        help="逗号分隔模型列表",
    )
    pt.add_argument("--scope", choices=["multi", "single"], default="multi")
    pt.add_argument("--symbol", default="")
    pt.add_argument("--seq-len", type=int, default=None)
    pt.add_argument("--horizon", type=int, default=None)
    pt.add_argument("--epochs", type=int, default=None)
    pt.add_argument("--batch-size", type=int, default=None)
    pt.add_argument("--lr", type=float, default=None)
    pt.add_argument("--cpu", action="store_true")
    pt.set_defaults(func=cmd_train)

    pp = sub.add_parser("predict", help="对指定股票生成预测对比")
    pp.add_argument("--timeframe", default=None)
    pp.add_argument("--symbol", required=True)
    pp.add_argument("--run-ids", default="")
    pp.add_argument("--history-days", type=int, default=90)
    pp.add_argument("--json", action="store_true")
    pp.set_defaults(func=cmd_predict)

    pdv = sub.add_parser("eval-diversity", help="检验多只不同行业股票预测差异度")
    pdv.add_argument("--timeframe", default=None)
    pdv.add_argument("--codes", default="600519,000001,300750,688981,002594")
    pdv.set_defaults(func=cmd_eval_diversity)
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
