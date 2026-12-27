"""严格 A 股真实手续费与滑点净收益研究评估器（低换手定期调仓 + 波动率倒数加权，仅作研究评估）。

成本假设（保守真实 A 股标准）：
- 买入：佣金 2.5 bps + 滑点 5 bps = 7.5 bps (0.075%)
- 卖出：印花税 5 bps + 佣金 2.5 bps + 滑点 5 bps = 12.5 bps (0.125%)
- 单次双边总摩擦成本 = 20 bps (0.20%)
约束：严格 T+1、t 日收盘信号仅用 t -> t+1 未来真实收益结算（零泄露）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class StrategyParams:
    top_k: int = 8
    rebal_every: int = 5          # 低换手定期调仓周期（交易日），显著压低摩擦损耗
    w_ret: float = 0.70
    w_prob: float = 0.30
    w_risk: float = 0.0
    inv_vol_weight: bool = True   # 波动率倒数风险平价加权
    use_regime_filter: bool = False  # 实证显示滞后 MA20/60 在 A 股震荡反转市易踏空，默认关闭
    weak_mkt_exposure: float = 0.5
    buy_cost: float = 0.00075
    sell_cost: float = 0.00125


def _cs_zscore(df: pd.DataFrame, col: str) -> pd.Series:
    grp = df.groupby("date")[col]
    mean = grp.transform("mean")
    std = grp.transform("std").replace(0.0, np.nan).fillna(1.0)
    return ((df[col] - mean) / std).clip(-3.5, 3.5).fillna(0.0)


def evaluate_net_return_strategy(
    dates: np.ndarray,
    symbols: np.ndarray,
    pred_ret: np.ndarray,
    true_ret_1d: np.ndarray,
    up_prob: np.ndarray | None = None,
    q10: np.ndarray | None = None,
    q90: np.ndarray | None = None,
    market_df: pd.DataFrame | None = None,
    vols: np.ndarray | None = None,
    params: StrategyParams | None = None,
    periods_per_year: int = 244,
    horizon_step: int = -1,
    max_curve_points: int = 180,
) -> dict:
    """基于样本外预测面板运行低换手波动率加权 Top-K 组合净值评估（含双边 0.20% 真实摩擦）。"""
    p = params or StrategyParams()
    pr = np.asarray(pred_ret, dtype=np.float64)
    p_sig = pr[:, horizon_step] if pr.ndim == 2 else pr

    df = pd.DataFrame(
        {
            "date": np.asarray(dates, dtype=str),
            "symbol": np.asarray(symbols, dtype=str),
            "pred_ret": p_sig,
            "true_ret_1d": np.asarray(true_ret_1d, dtype=np.float64),
        }
    )
    if up_prob is not None:
        up = np.asarray(up_prob, dtype=np.float64)
        df["up_prob"] = up[:, horizon_step] if up.ndim == 2 else up
    else:
        df["up_prob"] = 0.5
    if q10 is not None and q90 is not None:
        lo = np.asarray(q10, dtype=np.float64)
        hi = np.asarray(q90, dtype=np.float64)
        lo_s = lo[:, horizon_step] if lo.ndim == 2 else lo
        hi_s = hi[:, horizon_step] if hi.ndim == 2 else hi
        df["spread"] = np.maximum(0.0, hi_s - lo_s)
    else:
        df["spread"] = 0.0
    if vols is not None:
        df["vol"] = np.clip(np.asarray(vols, dtype=np.float64), 0.005, 0.15)
    else:
        df["vol"] = 0.02

    df["simple_ret_1d"] = np.expm1(np.clip(df["true_ret_1d"], -0.35, 0.35))
    df["score"] = (
        p.w_ret * _cs_zscore(df, "pred_ret")
        + p.w_prob * _cs_zscore(df, "up_prob")
        - p.w_risk * _cs_zscore(df, "spread")
    )

    mkt_exposure_map: dict[str, float] = {}
    if p.use_regime_filter and market_df is not None and not market_df.empty:
        mdf = market_df[["date", "close"]].copy()
        mdf["date"] = pd.to_datetime(mdf["date"]).dt.strftime("%Y-%m-%d")
        mdf = mdf.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
        mc = mdf["close"].astype(float)
        ma20 = mc.rolling(20, min_periods=10).mean()
        ma60 = mc.rolling(60, min_periods=20).mean()
        for d_str, bull in zip(mdf["date"], (ma20 >= ma60).fillna(True)):
            mkt_exposure_map[str(d_str)] = 1.0 if bull else float(p.weak_mkt_exposure)

    uniq_dates = sorted(df["date"].unique())
    if len(uniq_dates) < 5:
        return {
            "net_return_pct": 0.0, "gross_return_pct": 0.0, "annualized_net_return_pct": 0.0,
            "benchmark_return_pct": 0.0, "excess_net_return_pct": 0.0, "net_sharpe": 0.0,
            "max_drawdown_pct": 0.0, "total_cost_pct": 0.0, "avg_daily_turnover_pct": 0.0,
            "trade_count": 0, "win_rate_pct": 0.0,
            "buy_cost_bps": round(p.buy_cost * 10000, 1),
            "sell_cost_bps": round(p.sell_cost * 10000, 1),
            "round_trip_bps": round((p.buy_cost + p.sell_cost) * 10000, 1),
            "equity_curve": [],
        }

    grouped = {d: g.sort_values("score", ascending=False).reset_index(drop=True) for d, g in df.groupby("date")}

    net_nav = 1.0
    gross_nav = 1.0
    bench_nav = 1.0
    daily_net_rets: list[float] = []
    daily_turnovers: list[float] = []
    total_cost = 0.0
    trade_count = 0
    win_days = 0
    active_days = 0
    curve_raw: list[dict] = []
    prev_weights: dict[str, float] = {}
    rebal_n = max(1, int(p.rebal_every))

    for i, d in enumerate(uniq_dates):
        g = grouped[d]
        ret_map = dict(zip(g["symbol"], g["simple_ret_1d"]))
        target_exposure = mkt_exposure_map.get(d[:10], 1.0)

        if i % rebal_n == 0 or not prev_weights:
            pick = g.head(p.top_k)
            if p.inv_vol_weight and len(pick) > 0:
                iv = 1.0 / np.clip(pick["vol"].to_numpy(dtype=np.float64), 0.005, 0.15)
                iv = iv / (iv.sum() or 1.0)
                new_weights = {s: float(target_exposure * w) for s, w in zip(pick["symbol"], iv)}
            else:
                w_each = target_exposure / max(1, len(pick))
                new_weights = {s: float(w_each) for s in pick["symbol"]}
        else:
            valid_prev = {s: w for s, w in prev_weights.items() if s in ret_map}
            cur_sum = sum(valid_prev.values())
            if cur_sum > 1e-9 and abs(cur_sum - target_exposure) > 0.15:
                scale = target_exposure / cur_sum
                new_weights = {s: w * scale for s, w in valid_prev.items()}
            else:
                new_weights = valid_prev

        buy_turnover = 0.0
        sell_turnover = 0.0
        for s in set(prev_weights.keys()) | set(new_weights.keys()):
            diff = new_weights.get(s, 0.0) - prev_weights.get(s, 0.0)
            if diff > 1e-6:
                buy_turnover += diff
                trade_count += 1
            elif diff < -1e-6:
                sell_turnover += -diff
                trade_count += 1

        day_cost = buy_turnover * p.buy_cost + sell_turnover * p.sell_cost
        total_cost += day_cost
        daily_turnovers.append(0.5 * (buy_turnover + sell_turnover))

        day_gross = sum(w * ret_map.get(s, 0.0) for s, w in new_weights.items())
        day_net = day_gross - day_cost
        bench_ret = float(g["simple_ret_1d"].mean())

        gross_nav *= 1.0 + day_gross
        net_nav *= 1.0 + day_net
        bench_nav *= 1.0 + bench_ret
        daily_net_rets.append(day_net)

        if new_weights:
            active_days += 1
            if day_net > 0:
                win_days += 1

        prev_weights = new_weights
        curve_raw.append(
            {
                "date": d,
                "net_nav": round(net_nav, 4),
                "gross_nav": round(gross_nav, 4),
                "bench_nav": round(bench_nav, 4),
                "exposure": round(target_exposure, 2),
            }
        )

    rets_arr = np.asarray(daily_net_rets, dtype=np.float64)
    n_days = len(rets_arr)
    ann_factor = periods_per_year / max(1, n_days)
    ann_net = (net_nav ** ann_factor - 1.0) * 100.0 if net_nav > 0 else -100.0
    std_r = float(np.std(rets_arr, ddof=1)) if n_days > 1 else 0.0
    sharpe = float((np.mean(rets_arr) / (std_r + 1e-9)) * np.sqrt(periods_per_year)) if std_r > 1e-9 else 0.0

    nav_arr = np.asarray([pt["net_nav"] for pt in curve_raw], dtype=np.float64)
    peaks = np.maximum.accumulate(nav_arr)
    dd = (nav_arr - peaks) / np.clip(peaks, 1e-9, None)
    max_dd = float(np.min(dd) * 100.0) if len(dd) else 0.0

    if len(curve_raw) > max_curve_points:
        step = max(1, len(curve_raw) // max_curve_points)
        curve = curve_raw[::step]
        if curve[-1]["date"] != curve_raw[-1]["date"]:
            curve.append(curve_raw[-1])
    else:
        curve = curve_raw

    net_pct = (net_nav - 1.0) * 100.0
    gross_pct = (gross_nav - 1.0) * 100.0
    bench_pct = (bench_nav - 1.0) * 100.0

    return {
        "net_return_pct": round(net_pct, 2),
        "gross_return_pct": round(gross_pct, 2),
        "annualized_net_return_pct": round(ann_net, 2),
        "benchmark_return_pct": round(bench_pct, 2),
        "excess_net_return_pct": round(net_pct - bench_pct, 2),
        "net_sharpe": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd, 2),
        "total_cost_pct": round(total_cost * 100.0, 2),
        "avg_daily_turnover_pct": round(float(np.mean(daily_turnovers) * 100.0), 2),
        "trade_count": int(trade_count),
        "win_rate_pct": round(win_days / max(1, active_days) * 100.0, 2),
        "active_days": int(active_days),
        "total_days": int(n_days),
        "buy_cost_bps": round(p.buy_cost * 10000, 1),
        "sell_cost_bps": round(p.sell_cost * 10000, 1),
        "round_trip_bps": round((p.buy_cost + p.sell_cost) * 10000, 1),
        "params": {
            "top_k": p.top_k,
            "rebal_every": p.rebal_every,
            "inv_vol_weight": p.inv_vol_weight,
            "use_regime_filter": p.use_regime_filter,
        },
        "equity_curve": curve,
    }


def tune_strategy_params_on_val(
    dates: np.ndarray,
    symbols: np.ndarray,
    pred_ret: np.ndarray,
    true_ret_1d: np.ndarray,
    up_prob: np.ndarray | None = None,
    q10: np.ndarray | None = None,
    q90: np.ndarray | None = None,
    market_df: pd.DataFrame | None = None,
    vols: np.ndarray | None = None,
) -> StrategyParams:
    """严格仅在 Val 集上搜索稳健的低换手定期调仓参数（防过拟合：综合夏普 + 超额净收益）。"""
    best_params = StrategyParams()
    best_score = -1e9
    for top_k in (5, 8, 10):
        for rebal_every in (5, 10):
            for w_ret, w_prob in ((1.0, 0.0), (0.7, 0.3), (0.5, 0.5)):
                sp = StrategyParams(
                    top_k=top_k,
                    rebal_every=rebal_every,
                    w_ret=w_ret,
                    w_prob=w_prob,
                    inv_vol_weight=True,
                    use_regime_filter=False,
                )
                res = evaluate_net_return_strategy(
                    dates, symbols, pred_ret, true_ret_1d, up_prob, q10, q90, market_df, vols=vols, params=sp
                )
                if res["active_days"] < 5:
                    continue
                score = res["net_sharpe"] * 1.2 + res["excess_net_return_pct"] * 0.08 + res["max_drawdown_pct"] * 0.03
                if score > best_score:
                    best_score = score
                    best_params = sp
    return best_params
