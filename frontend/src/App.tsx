import { useCallback, useEffect, useState } from "react";
import { api, TIMEFRAME_LABELS, type ModelRunManifest, type StockMeta, type SystemStatus, type TimeframeKey } from "./api/client";
import { OverviewPage } from "./pages/OverviewPage";
import { DataPage } from "./pages/DataPage";
import { TrainPage } from "./pages/TrainPage";
import { PredictPage } from "./pages/PredictPage";

type TabKey = "overview" | "data" | "train" | "predict";

const NAV_ITEMS: Array<{ key: TabKey; icon: string; label: string; title: string; subtitle: string }> = [
  { key: "overview", icon: "dashboard", label: "总览", title: "实验总览", subtitle: "多周期 GPU 算力、MAPE Skill 与高置信度方向准确率" },
  { key: "data", icon: "database", label: "数据", title: "数据管理与抓取", subtitle: "15m / 30m / 60m / 日线 三源容错抓取与 K 线查看" },
  { key: "train", icon: "model_training", label: "训练", title: "GPU 模型训练", subtitle: "6 大异构模型 + 二阶段 Stacking 校准融合" },
  { key: "predict", icon: "query_stats", label: "预测", title: "走势预测与对比", subtitle: "精确交易时段回测、置信带、高置信度信号与因子贡献" },
];

export function App() {
  const [tab, setTab] = useState<TabKey>("overview");
  const [dark, setDark] = useState<boolean>(() => localStorage.getItem("ql_theme") === "dark");
  const [timeframe, setTimeframe] = useState<TimeframeKey>("60m");
  const [tfInitialized, setTfInitialized] = useState(false);
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [stocks, setStocks] = useState<StockMeta[]>([]);
  const [models, setModels] = useState<ModelRunManifest[]>([]);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", dark ? "dark" : "light");
    localStorage.setItem("ql_theme", dark ? "dark" : "light");
  }, [dark]);

  const refreshAll = useCallback(
    async (tfOverride?: TimeframeKey) => {
      try {
        const st = await api.getStatus();
        setStatus(st);
        const activeTf = tfOverride || (tfInitialized ? timeframe : st.default_timeframe || "60m");
        if (!tfInitialized && st.default_timeframe) {
          setTimeframe(st.default_timeframe);
          setTfInitialized(true);
        }
        const [stk, md] = await Promise.all([api.listStocks(activeTf), api.listModels(activeTf)]);
        setStocks(stk.items || []);
        setModels(md.items || []);
      } catch {
        // 后端尚未就绪时保持界面可见
      }
    },
    [timeframe, tfInitialized],
  );

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  const handleTimeframeChange = (nextTf: TimeframeKey) => {
    setTimeframe(nextTf);
    setTfInitialized(true);
    refreshAll(nextTf);
  };

  const currentMeta = NAV_ITEMS.find((n) => n.key === tab)!;

  return (
    <div className="app-shell">
      <nav className="nav-rail" aria-label="主导航">
        <div className="rail-brand" title="QuantLab Research">
          <md-icon>candlestick_chart</md-icon>
        </div>
        {NAV_ITEMS.map((item) => (
          <button
            key={item.key}
            type="button"
            className={`rail-item ${tab === item.key ? "active" : ""}`}
            onClick={() => setTab(item.key)}
          >
            <div className="rail-pill">
              <md-icon>{item.icon}</md-icon>
            </div>
            <span>{item.label}</span>
          </button>
        ))}
        <div className="rail-spacer" />
        <button
          type="button"
          className="rail-item"
          onClick={() => setDark((d) => !d)}
          title={dark ? "切换到浅色主题" : "切换到深色主题"}
        >
          <div className="rail-pill">
            <md-icon>{dark ? "light_mode" : "dark_mode"}</md-icon>
          </div>
          <span>{dark ? "浅色" : "深色"}</span>
        </button>
      </nav>

      <div className="main-area">
        <header className="top-app-bar">
          <div className="top-title-group">
            <h1 className="top-title">{currentMeta.title}</h1>
            <span className="top-subtitle">{currentMeta.subtitle}</span>
          </div>
          <div className="top-actions">
            <select
              className="native-select"
              style={{ height: 36, fontWeight: 600 }}
              value={timeframe}
              aria-label="选择时间周期"
              onChange={(e) => handleTimeframeChange(e.target.value as TimeframeKey)}
            >
              {(status?.supported_timeframes || (["15m", "30m", "60m", "1d"] as TimeframeKey[])).map((tf) => (
                <option key={tf} value={tf}>
                  {TIMEFRAME_LABELS[tf] || tf}
                  {status?.default_timeframe === tf ? " (推荐)" : ""}
                </option>
              ))}
            </select>
            <span className="status-chip">
              <span className="status-dot" />
              {status?.cuda_available ? `${status.gpu_name.replace("NVIDIA GeForce ", "")} · CUDA` : "CPU"}
            </span>
            <md-icon-button onClick={() => refreshAll(timeframe)} title="刷新状态">
              <md-icon>refresh</md-icon>
            </md-icon-button>
          </div>
        </header>

        <main className="content-body">
          {tab === "overview" && (
            <OverviewPage status={status} models={models} timeframe={timeframe} dark={dark} onNavigate={setTab} />
          )}
          {tab === "data" && (
            <DataPage stocks={stocks} timeframe={timeframe} dark={dark} onStocksChanged={() => refreshAll(timeframe)} />
          )}
          {tab === "train" && (
            <TrainPage
              status={status}
              stocks={stocks}
              models={models}
              timeframe={timeframe}
              dark={dark}
              onModelsChanged={() => refreshAll(timeframe)}
            />
          )}
          {tab === "predict" && <PredictPage stocks={stocks} models={models} timeframe={timeframe} dark={dark} />}
        </main>
      </div>
    </div>
  );
}
