import { useEffect, useMemo, useState } from "react";
import type * as echarts from "echarts";
import { EChartBox } from "../components/EChartBox";
import { api, TIMEFRAME_LABELS, type ModelRunManifest, type PredictResponse, type StockMeta, type TimeframeKey } from "../api/client";

interface PredictPageProps {
  stocks: StockMeta[];
  models: ModelRunManifest[];
  timeframe: TimeframeKey;
  dark: boolean;
}

const MODEL_COLORS: Record<string, string> = {
  ensemble: "#1a5fb4",
  patchtst: "#c62828",
  itransformer: "#00897b",
  bigru_attn: "#7b1fa2",
  lightgbm: "#1b7e46",
  xgboost: "#e65100",
  catboost: "#5d4037",
};

export function PredictPage({ stocks, models, timeframe, dark }: PredictPageProps) {
  const defaultRunIds = useMemo(() => {
    const picked = new Map<string, string>();
    for (const m of models) {
      if (m.scope === "multi" && !picked.has(m.model_type)) picked.set(m.model_type, m.run_id);
    }
    if (picked.size === 0 && models.length > 0) picked.set(models[0].model_type, models[0].run_id);
    return Array.from(picked.values());
  }, [models]);

  const [symbol, setSymbol] = useState<string>(stocks[0]?.code || "600519");
  const [selectedRuns, setSelectedRuns] = useState<string[]>([]);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // 周期切换时重置已选模型和结果
  useEffect(() => {
    setSelectedRuns(defaultRunIds);
    setResult(null);
  }, [timeframe, defaultRunIds]);

  useEffect(() => {
    if (stocks.length > 0 && !stocks.some((s) => s.code === symbol)) setSymbol(stocks[0].code);
  }, [stocks, symbol]);

  const runPredict = async (sym?: string, rids?: string[]) => {
    const useSym = sym || symbol;
    const useRuns = rids ?? selectedRuns;
    if (!useSym || models.length === 0) return;
    setError(null);
    setLoading(true);
    try {
      const res = await api.predict({
        symbol: useSym,
        timeframe,
        run_ids: useRuns.length > 0 ? useRuns : undefined,
        history_days: 90,
      });
      setResult(res);
    } catch (e: any) {
      setError(e.message || "预测失败");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (symbol && defaultRunIds.length > 0 && !result) {
      runPredict(symbol, defaultRunIds);
    }
  }, [symbol, defaultRunIds, timeframe]);

  const toggleRun = (rid: string) => {
    setSelectedRuns((prev) => (prev.includes(rid) ? prev.filter((id) => id !== rid) : [...prev, rid]));
  };

  const primaryModel = useMemo(() => {
    if (!result || result.models.length === 0) return null;
    return result.models.find((m) => m.model_type === "ensemble") || result.models[0];
  }, [result]);

  const textColor = dark ? "#c4c6d0" : "#44474f";
  const gridColor = dark ? "rgba(196,198,208,0.14)" : "rgba(68,71,79,0.14)";

  const forecastOption: echarts.EChartsOption = useMemo(() => {
    if (!result) return {};
    const histDates = result.history.map((b) => b.date);
    const futureDates = primaryModel ? primaryModel.future.map((p) => p.date) : [];
    const allDates = [...histDates, ...futureDates];
    const dateIdx = new Map(allDates.map((d, i) => [d, i]));

    const actualSeries: Array<number | null> = allDates.map(() => null);
    result.history.forEach((b) => {
      const i = dateIdx.get(b.date);
      if (i !== undefined) actualSeries[i] = b.close;
    });

    const series: echarts.SeriesOption[] = [
      { name: "历史真实收盘价", type: "line", data: actualSeries, smooth: false, showSymbol: false, lineStyle: { width: 2.4, color: dark ? "#e2e2e9" : "#1f2937" } },
    ];

    if (primaryModel && primaryModel.future.length > 0) {
      const loArr: Array<number | null> = allDates.map(() => null);
      const bandArr: Array<number | null> = allDates.map(() => null);
      const lastHistI = dateIdx.get(result.last_date);
      if (lastHistI !== undefined) {
        loArr[lastHistI] = result.last_close;
        bandArr[lastHistI] = 0;
      }
      primaryModel.future.forEach((p) => {
        const i = dateIdx.get(p.date);
        if (i !== undefined) {
          loArr[i] = p.q10_price;
          bandArr[i] = Math.max(0, Number((p.q90_price - p.q10_price).toFixed(3)));
        }
      });
      series.push(
        { name: "q10_base", type: "line", stack: "ci", data: loArr, showSymbol: false, lineStyle: { opacity: 0 }, tooltip: { show: false }, legendHoverLink: false },
        { name: "主模型 10%-90% 置信带", type: "line", stack: "ci", data: bandArr, showSymbol: false, lineStyle: { opacity: 0 }, areaStyle: { color: dark ? "rgba(169,199,255,0.22)" : "rgba(26,95,180,0.16)" } },
      );
    }

    for (const m of result.models) {
      const color = MODEL_COLORS[m.model_type] || "#1a5fb4";
      const lineData: Array<number | null> = allDates.map(() => null);
      m.backtest.forEach((pt) => {
        const i = dateIdx.get(pt.date);
        if (i !== undefined) lineData[i] = pt.pred_close_1d;
      });
      const lastI = dateIdx.get(result.last_date);
      if (lastI !== undefined) lineData[lastI] = result.last_close;
      m.future.forEach((p) => {
        const i = dateIdx.get(p.date);
        if (i !== undefined) lineData[i] = p.pred_close;
      });
      series.push({
        name: m.display_name,
        type: "line",
        data: lineData,
        smooth: true,
        showSymbol: true,
        symbolSize: (_val: any, params: any) => (params.dataIndex >= histDates.length ? 7 : 0),
        lineStyle: { width: m.model_type === "ensemble" ? 2.6 : 1.7, type: "dashed", color },
        itemStyle: { color },
      });
    }

    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, textStyle: { color: textColor }, data: ["历史真实收盘价", ...(primaryModel ? ["主模型 10%-90% 置信带"] : []), ...result.models.map((m) => m.display_name)] },
      grid: { top: 52, left: 56, right: 24, bottom: 56 },
      xAxis: { type: "category", data: allDates, axisLabel: { color: textColor }, axisLine: { lineStyle: { color: gridColor } } },
      yAxis: { type: "value", scale: true, axisLabel: { color: textColor }, splitLine: { lineStyle: { color: gridColor } } },
      dataZoom: [{ type: "inside", start: 45, end: 100 }, { type: "slider", bottom: 8, height: 18 }],
      series,
    };
  }, [result, primaryModel, dark, textColor, gridColor]);

  const fiOption: echarts.EChartsOption = useMemo(() => {
    const items = (result?.feature_importance || []).slice(0, 15).reverse();
    return {
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      grid: { top: 16, left: 132, right: 24, bottom: 28 },
      xAxis: { type: "value", name: "占比 (%)", nameTextStyle: { color: textColor }, axisLabel: { color: textColor }, splitLine: { lineStyle: { color: gridColor } } },
      yAxis: { type: "category", data: items.map((i) => i.label), axisLabel: { color: textColor, fontSize: 12 }, axisLine: { lineStyle: { color: gridColor } } },
      series: [{ name: "因子贡献占比 (%)", type: "bar", data: items.map((i) => i.share_pct), itemStyle: { color: dark ? "#a9c7ff" : "#1a5fb4", borderRadius: [0, 8, 8, 0] } }],
    };
  }, [result, dark, textColor, gridColor]);

  const f1 = primaryModel?.future[0];
  const fLast = primaryModel?.future[primaryModel.future.length - 1];

  return (
    <>
      {error && (
        <div className="error-banner">
          <md-icon>error</md-icon>
          <span>{error}</span>
        </div>
      )}

      <div className="m3-card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
        <div className="row-actions" style={{ justifyContent: "space-between" }}>
          <div className="row-actions" style={{ flex: 1 }}>
            <div className="form-field" style={{ minWidth: 220 }}>
              <span className="form-label">选择预测股票 ({TIMEFRAME_LABELS[timeframe]})</span>
              <select
                className="native-select"
                value={symbol}
                onChange={(e) => {
                  const next = e.target.value;
                  setSymbol(next);
                  runPredict(next, selectedRuns);
                }}
              >
                {stocks.map((s) => (
                  <option key={s.code} value={s.code}>
                    {s.code} · {s.name} ({s.last_close.toFixed(2)})
                  </option>
                ))}
              </select>
            </div>
            <div className="form-field" style={{ flex: 1 }}>
              <span className="form-label">对比模型（勾选多个同图对比）</span>
              <md-chip-set>
                {models.slice(0, 10).map((m) => (
                  <md-filter-chip key={m.run_id} label={m.display_name} selected={selectedRuns.includes(m.run_id)} onClick={() => toggleRun(m.run_id)} />
                ))}
              </md-chip-set>
            </div>
          </div>
          <md-filled-button disabled={loading || models.length === 0} onClick={() => runPredict()}>
            <md-icon slot="icon">query_stats</md-icon>
            {loading ? "推理中..." : "生成预测"}
          </md-filled-button>
        </div>
        {loading && <md-linear-progress indeterminate />}
      </div>

      {!models.length && (
        <div className="m3-card">
          <div className="empty-state">
            <md-icon style={{ fontSize: 40 }}>query_stats</md-icon>
            <div>周期 [{TIMEFRAME_LABELS[timeframe]}] 尚无已训练模型，请先前往训练或切换周期。</div>
          </div>
        </div>
      )}

      {result && primaryModel && (
        <>
          <div className="grid-4">
            <div className="kpi-card primary">
              <span className="kpi-label">基准收盘 ({result.last_date})</span>
              <span className="kpi-value">¥ {result.last_close.toFixed(2)}</span>
              <span className="kpi-hint">
                {result.name} ({result.symbol}.{result.market.toUpperCase()})
              </span>
            </div>

            <div className="kpi-card">
              <span className="kpi-label">
                T+1 ({f1?.date}) {f1?.high_confidence && <span className="badge badge-primary">★ 高置信</span>}
              </span>
              <span className="kpi-value" style={{ color: (f1?.pred_ret_pct || 0) >= 0 ? "var(--q-color-up)" : "var(--q-color-down)" }}>
                ¥ {f1?.pred_close.toFixed(2)}
              </span>
              <span className="kpi-hint">
                {f1 && f1.pred_ret_pct >= 0 ? "+" : ""}
                {f1?.pred_ret_pct.toFixed(3)}% · 涨概率 {f1?.up_prob_pct.toFixed(1)}%
              </span>
            </div>

            <div className="kpi-card">
              <span className="kpi-label">
                T+{fLast?.step} ({fLast?.date})
              </span>
              <span className="kpi-value" style={{ color: (fLast?.pred_ret_pct || 0) >= 0 ? "var(--q-color-up)" : "var(--q-color-down)" }}>
                ¥ {fLast?.pred_close.toFixed(2)}
              </span>
              <span className="kpi-hint">
                {fLast && fLast.pred_ret_pct >= 0 ? "+" : ""}
                {fLast?.pred_ret_pct.toFixed(3)}% · 涨概率 {fLast?.up_prob_pct.toFixed(1)}%
              </span>
            </div>

            <div className="kpi-card">
              <span className="kpi-label">主模型样本外参考</span>
              <span className="kpi-value" style={{ fontSize: 20 }}>
                MAPE {primaryModel.global_test_metrics.mape.toFixed(3)}%
              </span>
              <span className="kpi-hint">
                Top-30% DA {(primaryModel.global_test_metrics.high_conf_da_30 ?? primaryModel.global_test_metrics.dir_acc_mean).toFixed(1)}% · Skill {(primaryModel.global_test_metrics.mape_skill_pct ?? 0).toFixed(2)}%
              </span>
            </div>
          </div>

          <div className="m3-card">
            <div className="m3-card-header">
              <div>
                <h3 className="m3-card-title">
                  {result.name} ({result.symbol}) · {TIMEFRAME_LABELS[timeframe]} 回测与未来 {primaryModel.horizon} 步预测
                </h3>
                <p className="m3-card-subtitle">虚线为各模型样本外 T+1 预测与未来路径，阴影为 10%~90% 分位数置信带</p>
              </div>
            </div>
            <EChartBox option={forecastOption} height={430} />
          </div>

          <div className="grid-2">
            <div className="m3-card">
              <div className="m3-card-header">
                <div>
                  <h3 className="m3-card-title">逐时段预测详情 ({primaryModel.display_name})</h3>
                  <p className="m3-card-subtitle">带 ★ 标志表示模型置信度进入验证集 Top-30% 区间</p>
                </div>
              </div>
              <div className="table-wrap">
                <table className="m3-table">
                  <thead>
                    <tr>
                      <th>步长</th>
                      <th>预计时间</th>
                      <th>预测价</th>
                      <th>预计涨跌</th>
                      <th>置信下/上界</th>
                      <th>涨概率</th>
                    </tr>
                  </thead>
                  <tbody>
                    {primaryModel.future.map((p) => (
                      <tr key={p.step}>
                        <td style={{ fontWeight: 600 }}>T+{p.step}</td>
                        <td>{p.date}</td>
                        <td style={{ fontWeight: 600 }}>{p.pred_close.toFixed(2)}</td>
                        <td>
                          <span className={`badge ${p.pred_ret_pct >= 0 ? "badge-up" : "badge-down"}`}>
                            {p.pred_ret_pct >= 0 ? "+" : ""}
                            {p.pred_ret_pct.toFixed(3)}%
                          </span>
                        </td>
                        <td>
                          {p.q10_price.toFixed(2)} ~ {p.q90_price.toFixed(2)}
                        </td>
                        <td>
                          {p.up_prob_pct.toFixed(1)}% {p.high_confidence ? "★" : ""}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <h4 style={{ margin: "20px 0 10px", fontSize: 14 }}>多模型个股样本外对比</h4>
              <div className="table-wrap">
                <table className="m3-table">
                  <thead>
                    <tr>
                      <th>模型</th>
                      <th>个股 MAPE</th>
                      <th>Naive</th>
                      <th>DA</th>
                      <th>Top-30% DA</th>
                      <th>IC</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.models.map((m) => (
                      <tr key={m.run_id}>
                        <td style={{ fontWeight: 600 }}>{m.display_name}</td>
                        <td>{m.stock_test_metrics?.mape !== undefined ? `${m.stock_test_metrics.mape.toFixed(3)}%` : "--"}</td>
                        <td style={{ color: "var(--md-sys-color-on-surface-variant)" }}>
                          {m.stock_baseline_metrics?.mape !== undefined ? `${m.stock_baseline_metrics.mape.toFixed(3)}%` : "--"}
                        </td>
                        <td>{m.stock_test_metrics?.dir_acc_mean !== undefined ? `${m.stock_test_metrics.dir_acc_mean.toFixed(2)}%` : "--"}</td>
                        <td>{m.stock_test_metrics?.high_conf_da_30 !== undefined ? `${m.stock_test_metrics.high_conf_da_30.toFixed(2)}%` : "--"}</td>
                        <td>{m.stock_test_metrics?.ic !== undefined ? m.stock_test_metrics.ic.toFixed(3) : "--"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="m3-card">
              <div className="m3-card-header">
                <div>
                  <h3 className="m3-card-title">Top-15 量化因子重要性 (LightGBM)</h3>
                  <p className="m3-card-subtitle">覆盖日内微结构、前日日线上下文与横截面 Alpha 因子</p>
                </div>
              </div>
              {result.feature_importance.length > 0 ? (
                <EChartBox option={fiOption} height={410} />
              ) : (
                <div className="empty-state">请勾选包含 LightGBM 或 Stacking 的模型</div>
              )}
            </div>
          </div>
        </>
      )}
    </>
  );
}
