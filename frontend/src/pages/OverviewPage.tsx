import { useMemo } from "react";
import type * as echarts from "echarts";
import { EChartBox } from "../components/EChartBox";
import { TIMEFRAME_LABELS, type ModelRunManifest, type SystemStatus, type TimeframeKey } from "../api/client";

interface OverviewPageProps {
  status: SystemStatus | null;
  models: ModelRunManifest[];
  timeframe: TimeframeKey;
  dark: boolean;
  onNavigate: (tab: "overview" | "data" | "train" | "predict") => void;
}

export function OverviewPage({ status, models, timeframe, dark, onNavigate }: OverviewPageProps) {
  const latestByType = useMemo(() => {
    const map = new Map<string, ModelRunManifest>();
    for (const m of models) {
      if (m.scope === "multi" && !map.has(m.model_type)) {
        map.set(m.model_type, m);
      }
    }
    if (map.size === 0) {
      for (const m of models) {
        if (!map.has(m.model_type)) map.set(m.model_type, m);
      }
    }
    return Array.from(map.values());
  }, [models]);

  const bestModel = useMemo(() => {
    if (latestByType.length === 0) return null;
    const ens = latestByType.find((m) => m.model_type === "ensemble");
    if (ens) return ens;
    return [...latestByType].sort((a, b) => a.test_metrics.mape - b.test_metrics.mape)[0];
  }, [latestByType]);

  const tfStat = status?.timeframe_stats?.[timeframe];
  const textColor = dark ? "#c4c6d0" : "#44474f";
  const gridColor = dark ? "rgba(196,198,208,0.14)" : "rgba(68,71,79,0.14)";

  const daOption: echarts.EChartsOption = useMemo(() => {
    const names = latestByType.map((m) => m.display_name.replace(" (L1)", "").replace(" (MAE)", "").replace(" (GPU)", ""));
    return {
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      legend: { bottom: 0, textStyle: { color: textColor } },
      grid: { top: 24, left: 48, right: 24, bottom: 52 },
      xAxis: {
        type: "category",
        data: names,
        axisLabel: { color: textColor, fontSize: 11, interval: 0 },
        axisLine: { lineStyle: { color: gridColor } },
      },
      yAxis: {
        type: "value",
        name: "准确率 (%)",
        min: 40,
        nameTextStyle: { color: textColor },
        axisLabel: { color: textColor },
        splitLine: { lineStyle: { color: gridColor } },
      },
      series: [
        {
          name: "全样本方向准确率 DA (%)",
          type: "bar",
          data: latestByType.map((m) => m.test_metrics.dir_acc_mean),
          itemStyle: { color: dark ? "#a9c7ff" : "#1a5fb4", borderRadius: [8, 8, 0, 0] },
          barMaxWidth: 28,
        },
        {
          name: "高置信度 Top-30% DA (%)",
          type: "bar",
          data: latestByType.map((m) => m.test_metrics.high_conf_da_30 ?? m.test_metrics.dir_acc_mean),
          itemStyle: { color: dark ? "#56d38d" : "#1b7e46", borderRadius: [8, 8, 0, 0] },
          barMaxWidth: 28,
        },
      ],
    };
  }, [latestByType, dark, textColor, gridColor]);

  const mapeOption: echarts.EChartsOption = useMemo(() => {
    const names = latestByType.map((m) => m.display_name.replace(" (L1)", "").replace(" (MAE)", "").replace(" (GPU)", ""));
    return {
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      legend: { bottom: 0, textStyle: { color: textColor } },
      grid: { top: 24, left: 48, right: 24, bottom: 52 },
      xAxis: {
        type: "category",
        data: names,
        axisLabel: { color: textColor, fontSize: 11, interval: 0 },
        axisLine: { lineStyle: { color: gridColor } },
      },
      yAxis: {
        type: "value",
        name: "MAPE (%)",
        nameTextStyle: { color: textColor },
        axisLabel: { color: textColor },
        splitLine: { lineStyle: { color: gridColor } },
      },
      series: [
        {
          name: "模型样本外 MAPE (%)",
          type: "bar",
          data: latestByType.map((m) => m.test_metrics.mape),
          itemStyle: { color: dark ? "#7cc0ff" : "#1a5fb4", borderRadius: [8, 8, 0, 0] },
          barMaxWidth: 28,
        },
        {
          name: "同周期 Naive 基线 (%)",
          type: "bar",
          data: latestByType.map((m) => m.baseline_metrics.mape),
          itemStyle: { color: dark ? "#8e9099" : "#9aa0a6", borderRadius: [8, 8, 0, 0] },
          barMaxWidth: 28,
        },
      ],
    };
  }, [latestByType, dark, textColor, gridColor]);

  const bestBt = useMemo(() => {
    const withBt = latestByType.filter((m) => m.net_backtest && (m.net_backtest.equity_curve?.length || 0) > 2);
    if (withBt.length === 0) return null;
    return withBt.find((m) => m.model_type === "ensemble") || [...withBt].sort((a, b) => (b.net_backtest?.net_sharpe ?? -9) - (a.net_backtest?.net_sharpe ?? -9))[0];
  }, [latestByType]);

  const navOption: echarts.EChartsOption = useMemo(() => {
    const curve = bestBt?.net_backtest?.equity_curve || [];
    return {
      tooltip: { trigger: "axis" },
      legend: { bottom: 0, textStyle: { color: textColor } },
      grid: { top: 24, left: 52, right: 24, bottom: 48 },
      xAxis: { type: "category", data: curve.map((c) => c.date), axisLabel: { color: textColor }, axisLine: { lineStyle: { color: gridColor } } },
      yAxis: { type: "value", scale: true, name: "净值", nameTextStyle: { color: textColor }, axisLabel: { color: textColor }, splitLine: { lineStyle: { color: gridColor } } },
      series: [
        { name: "扣费扣滑点净值 (20bps双边)", type: "line", smooth: true, showSymbol: false, data: curve.map((c) => c.net_nav), lineStyle: { width: 2.5, color: dark ? "#ff7b72" : "#c62828" } },
        { name: "扣费前毛净值", type: "line", smooth: true, showSymbol: false, data: curve.map((c) => c.gross_nav), lineStyle: { width: 1.5, type: "dotted", color: dark ? "#a9c7ff" : "#1a5fb4" } },
        { name: "50股等权基准", type: "line", smooth: true, showSymbol: false, data: curve.map((c) => c.bench_nav), lineStyle: { width: 2, type: "dashed", color: dark ? "#8e9099" : "#6b7280" } },
      ],
    };
  }, [bestBt, dark, textColor, gridColor]);

  return (
    <>
      <div className="grid-4">
        <div className="kpi-card primary">
          <span className="kpi-label">
            <md-icon>memory</md-icon> 当前周期：{TIMEFRAME_LABELS[timeframe]}
          </span>
          <span className="kpi-value" style={{ fontSize: 20 }}>
            {status?.cuda_available ? status.gpu_name.replace("NVIDIA GeForce ", "") : "CPU 模式"}
          </span>
          <span className="kpi-hint">
            本地 {tfStat?.stock_count ?? 0} 股 · 模型 {tfStat?.model_count ?? models.length} 个 · {tfStat?.latest_date || "暂无数据"}
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">
            <md-icon>speed</md-icon> 最佳样本外 MAPE
          </span>
          <span className="kpi-value">{bestModel ? `${bestModel.test_metrics.mape.toFixed(3)}%` : "--"}</span>
          <span className="kpi-hint">
            {bestModel
              ? `Naive ${bestModel.baseline_metrics.mape.toFixed(3)}% · Skill ${(bestModel.test_metrics.mape_skill_pct ?? 0) >= 0 ? "+" : ""}${(bestModel.test_metrics.mape_skill_pct ?? 0).toFixed(2)}%`
              : "等待完成训练"}
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">
            <md-icon>verified</md-icon> 高置信度 Top-30% DA
          </span>
          <span className="kpi-value" style={{ color: "var(--q-color-up)" }}>
            {bestModel ? `${(bestModel.test_metrics.high_conf_da_30 ?? bestModel.test_metrics.dir_acc_mean).toFixed(2)}%` : "--"}
          </span>
          <span className="kpi-hint">
            {bestModel ? `全样本 DA ${bestModel.test_metrics.dir_acc_mean.toFixed(2)}% · T+1 ${bestModel.test_metrics.dir_acc_1d.toFixed(2)}%` : "按 |prob-th| 前 30% 筛选"}
          </span>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">
            <md-icon>auto_graph</md-icon> Pearson IC / 多股独立性
          </span>
          <span className="kpi-value">{bestModel ? bestModel.test_metrics.ic.toFixed(3) : "--"}</span>
          <span className="kpi-hint">
            {bestModel
              ? `${bestModel.display_name} · 多股相关 ${bestModel.diversity.mean_pairwise_corr.toFixed(3)}`
              : "通过零泄露因果审计"}
          </span>
        </div>
      </div>

      <div className="m3-card-tonal" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 16 }}>
        <div>
          <h3 style={{ margin: 0, fontSize: 17, fontWeight: 600 }}>科研级零泄露多周期量化框架 (v5.0)</h3>
          <p style={{ margin: "4px 0 0", fontSize: 13, color: "var(--md-sys-color-on-surface-variant)" }}>
            {models[0]?.num_features ?? 63} 维严格因果特征（日内 VWAP/同刻相对量比 + 前日日线上下文 + 同刻横截面排名/板块 Alpha）· 6 大异构模型 + Stacking 校准。
          </p>
        </div>
        <div className="row-actions">
          <md-filled-tonal-button onClick={() => onNavigate("data")}>
            <md-icon slot="icon">download</md-icon>
            数据抓取
          </md-filled-tonal-button>
          <md-filled-tonal-button onClick={() => onNavigate("train")}>
            <md-icon slot="icon">model_training</md-icon>
            GPU 训练
          </md-filled-tonal-button>
          <md-filled-button onClick={() => onNavigate("predict")}>
            <md-icon slot="icon">query_stats</md-icon>
            走势预测
          </md-filled-button>
        </div>
      </div>

      {bestBt && bestBt.net_backtest && (
        <div className="m3-card">
          <div className="m3-card-header">
            <div>
              <h3 className="m3-card-title">
                <md-icon>account_balance_wallet</md-icon> 样本外扣手续费与滑点净值评估 · {bestBt.display_name}
              </h3>
              <p className="m3-card-subtitle">
                严格 T+1 · 买入 7.5bps / 卖出 12.5bps（双边 20bps = 0.20% 含印花税+佣金+滑点）· 策略参数仅在验证集调优
              </p>
            </div>
            <span className={`badge ${bestBt.net_backtest.excess_net_return_pct >= 0 ? "badge-up" : "badge-down"}`}>
              超额 Alpha {bestBt.net_backtest.excess_net_return_pct >= 0 ? "+" : ""}
              {bestBt.net_backtest.excess_net_return_pct.toFixed(2)}%
            </span>
          </div>
          <div className="grid-4" style={{ marginBottom: 14 }}>
            <div className="kpi-card">
              <span className="kpi-label">样本外净收益</span>
              <span className="kpi-value" style={{ fontSize: 22, color: bestBt.net_backtest.net_return_pct >= 0 ? "var(--q-color-up)" : "var(--q-color-down)" }}>
                {bestBt.net_backtest.net_return_pct >= 0 ? "+" : ""}
                {bestBt.net_backtest.net_return_pct.toFixed(2)}%
              </span>
              <span className="kpi-hint">基准 {bestBt.net_backtest.benchmark_return_pct >= 0 ? "+" : ""}{bestBt.net_backtest.benchmark_return_pct.toFixed(2)}%</span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">年化净收益 / 夏普</span>
              <span className="kpi-value" style={{ fontSize: 22 }}>
                {bestBt.net_backtest.annualized_net_return_pct >= 0 ? "+" : ""}
                {bestBt.net_backtest.annualized_net_return_pct.toFixed(1)}%
              </span>
              <span className="kpi-hint">年化夏普 {bestBt.net_backtest.net_sharpe.toFixed(2)}</span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">最大回撤 / 胜率</span>
              <span className="kpi-value" style={{ fontSize: 22 }}>{bestBt.net_backtest.max_drawdown_pct.toFixed(2)}%</span>
              <span className="kpi-hint">活跃日胜率 {bestBt.net_backtest.win_rate_pct.toFixed(1)}%</span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">摩擦成本损耗</span>
              <span className="kpi-value" style={{ fontSize: 22 }}>{bestBt.net_backtest.total_cost_pct.toFixed(2)}%</span>
              <span className="kpi-hint">日均换手 {bestBt.net_backtest.avg_daily_turnover_pct.toFixed(1)}% · {bestBt.net_backtest.trade_count} 笔</span>
            </div>
          </div>
          <EChartBox option={navOption} height={290} />
        </div>
      )}

      {latestByType.length > 0 ? (
        <div className="grid-2">
          <div className="m3-card">
            <div className="m3-card-header">
              <div>
                <h3 className="m3-card-title">方向准确率：全样本 vs 高置信度 Top-30%</h3>
                <p className="m3-card-subtitle">严格样本外测试集评估，高置信度筛选可显著提升胜率</p>
              </div>
            </div>
            <EChartBox option={daOption} height={310} />
          </div>

          <div className="m3-card">
            <div className="m3-card-header">
              <div>
                <h3 className="m3-card-title">样本外 MAPE vs 同周期 Naive 基线</h3>
                <p className="m3-card-subtitle">低于右侧灰色基线代表取得真实超额预测收益（正 MAPE Skill）</p>
              </div>
            </div>
            <EChartBox option={mapeOption} height={310} />
          </div>
        </div>
      ) : (
        <div className="m3-card">
          <div className="empty-state">
            <md-icon style={{ fontSize: 40 }}>monitoring</md-icon>
            <div>周期 [{TIMEFRAME_LABELS[timeframe]}] 尚无模型快照，请切换周期或在「GPU 训练」页启动训练。</div>
            <md-filled-button onClick={() => onNavigate("train")}>前往训练</md-filled-button>
          </div>
        </div>
      )}

      <div className="m3-card">
        <div className="m3-card-header">
          <div>
            <h3 className="m3-card-title">[{TIMEFRAME_LABELS[timeframe]}] 模型评估榜单 ({models.length})</h3>
            <p className="m3-card-subtitle">覆盖 PatchTST v2 / iTransformer / BiGRU-TCN-Attn / LightGBM / XGBoost(GPU) / CatBoost / Stacking</p>
          </div>
          <md-text-button onClick={() => onNavigate("predict")}>去预测页对比 →</md-text-button>
        </div>
        {models.length === 0 ? (
          <div style={{ color: "var(--md-sys-color-on-surface-variant)", fontSize: 13 }}>暂无模型记录</div>
        ) : (
          <div className="table-wrap">
            <table className="m3-table">
              <thead>
                <tr>
                  <th>模型</th>
                  <th>范围</th>
                  <th>MAPE</th>
                  <th>Skill vs Naive</th>
                  <th>全样本 DA</th>
                  <th>Top-30% DA</th>
                  <th>IC</th>
                  <th>PICP</th>
                  <th>多股相关</th>
                  <th>设备</th>
                </tr>
              </thead>
              <tbody>
                {models.slice(0, 12).map((m) => {
                  const sk = m.test_metrics.mape_skill_pct ?? 0;
                  return (
                    <tr key={m.run_id}>
                      <td style={{ fontWeight: 600 }}>{m.display_name}</td>
                      <td>{m.symbols.length} 股 / T+{m.horizon}</td>
                      <td style={{ fontWeight: 600 }}>{m.test_metrics.mape.toFixed(3)}%</td>
                      <td>
                        <span className={`badge ${sk >= 0 ? "badge-up" : "badge-neutral"}`}>
                          {sk >= 0 ? "+" : ""}
                          {sk.toFixed(2)}%
                        </span>
                      </td>
                      <td>{m.test_metrics.dir_acc_mean.toFixed(2)}%</td>
                      <td>
                        <span className="badge badge-primary">
                          {(m.test_metrics.high_conf_da_30 ?? m.test_metrics.dir_acc_mean).toFixed(2)}%
                        </span>
                      </td>
                      <td style={{ fontWeight: 600 }}>{m.test_metrics.ic.toFixed(4)}</td>
                      <td>{m.test_metrics.picp.toFixed(1)}%</td>
                      <td>
                        <span className={`badge ${m.diversity.is_diverse ? "badge-down" : "badge-up"}`}>
                          {m.diversity.mean_pairwise_corr.toFixed(3)}
                        </span>
                      </td>
                      <td>{m.device}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </>
  );
}
