"""真实 A 股扣手续费与滑点净收益研究评估器单元测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_lab.training.backtest import (
    StrategyParams,
    evaluate_net_return_strategy,
    tune_strategy_params_on_val,
)


def test_net_return_charges_real_costs_and_t_plus_1() -> None:
    dates = []
    syms = []
    pred = []
    true_r = []
    bdays = pd.bdate_range("2026-01-05", periods=25).strftime("%Y-%m-%d")
    pool = [f"60000{i}" for i in range(6)]
    for d_idx, d in enumerate(bdays):
        for s_idx, s in enumerate(pool):
            dates.append(d)
            syms.append(s)
            # 交替给出信号触发换手，验证成本真实扣除且净收益 <= 毛收益
            signal = 0.02 if (d_idx + s_idx) % 2 == 0 else -0.01
            pred.append(signal)
            true_r.append(0.005 if s_idx < 2 else -0.002)

    res = evaluate_net_return_strategy(
        np.array(dates),
        np.array(syms),
        np.array(pred),
        np.array(true_r),
        params=StrategyParams(top_k=2, rebal_every=1, inv_vol_weight=True, use_regime_filter=False),
    )
    assert res["total_cost_pct"] > 0.0
    assert res["net_return_pct"] < res["gross_return_pct"]
    assert res["round_trip_bps"] == 20.0
    assert len(res["equity_curve"]) == 25

    sp = tune_strategy_params_on_val(np.array(dates), np.array(syms), np.array(pred), np.array(true_r))
    assert sp.top_k >= 5
