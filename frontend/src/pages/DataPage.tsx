import { useEffect, useMemo, useRef, useState } from "react";
import type * as echarts from "echarts";
import { EChartBox } from "../components/EChartBox";
import { api, subscribeSSE, TIMEFRAME_LABELS, type CatalogItem, type KlineBar, type StockMeta, type TimeframeKey } from "../api/client";

interface DataPageProps {
  stocks: StockMeta[];
  timeframe: TimeframeKey;
  dark: boolean;
  onStocksChanged: () => void;
}

export function DataPage({ stocks, timeframe, dark, onStocksChanged }: DataPageProps) {
  const [query, setQuery] = useState("");
  const [suggestions, setSuggestions] = useState<CatalogItem[]>([]);
  const [showSuggest, setShowSuggest] = useState(false);
  const [lookbackYears, setLookbackYears] = useState<number>(timeframe === "1d" ? 5 : timeframe === "60m" ? 3 : 2);
  const [filterText, setFilterText] = useState("");
  const [selectedCode, setSelectedCode] = useState<string>(stocks[0]?.code || "");
  const [kline, setKline] = useState<{ code: string; name: string; bars: KlineBar[]; total_rows: number } | null>(null);
  const [loadingKline, setLoadingKline] = useState(false);

  const [fetching, setFetching] = useState(false);
  const [fetchTaskId, setFetchTaskId] = useState<string | null>(null);
  const [progress, setProgress] = useState(0);
  const [statusMsg, setStatusMsg] = useState("");
  const [logs, setLogs] = useState<string[]>([]);
  const [showLogs, setShowLogs] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const unsubRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    setLookbackYears(timeframe === "1d" ? 5 : timeframe === "60m" ? 3 : timeframe === "30m" ? 2 : 1.5);
  }, [timeframe]);

  useEffect(() => {
    if (!selectedCode && stocks.length > 0) setSelectedCode(stocks[0].code);
  }, [stocks, selectedCode]);

  useEffect(() => {
    if (!selectedCode) {
      setKline(null);
      return;
    }
    let cancelled = false;
    setLoadingKline(true);
    api
      .getKline(selectedCode, timeframe, 260)
      .then((res) => {
        if (!cancelled) setKline(res);
      })
      .catch((e) => {
        if (!cancelled) setError(e.message);
      })
      .finally(() => {
        if (!cancelled) setLoadingKline(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedCode, timeframe]);

  useEffect(() => {
    const q = query.trim();
    if (!q || q.includes(",") || q.includes("，")) {
      setSuggestions([]);
      return;
    }
    const timer = setTimeout(() => {
      api
        .searchStocks(q)
        .then((res) => setSuggestions(res.items || []))
        .catch(() => setSuggestions([]));
    }, 180);
    return () => clearTimeout(timer);
  }, [query]);

  useEffect(() => () => unsubRef.current?.(), []);

  const filteredStocks = useMemo(() => {
    const kw = filterText.trim().toLowerCase();
    if (!kw) return stocks;
    return stocks.filter((s) => s.code.toLowerCase().includes(kw) || s.name.toLowerCase().includes(kw));
  }, [stocks, filterText]);

  const startFetch = async (mode: "custom" | "pool" | "local", customCodes?: string[]) => {
    setError(null);
    setFetching(true);
    setProgress(0);
    setLogs([]);
    setShowLogs(true);
    setStatusMsg(`正在提交 [${TIMEFRAME_LABELS[timeframe]}] 抓取任务...`);
    try {
      const codes =
        mode === "custom"
          ? customCodes ??
            query
              .split(/[,，;；\s]+/)
              .map((s) => s.trim())
              .filter(Boolean)
          : undefined;
      if (mode === "custom" && (!codes || codes.length === 0)) {
        setFetching(false);
        setError("请输入至少一个 6 位 A 股代码（如 600519、000001.SZ 或 bj430047）");
        return;
      }
      const { task_id } = await api.triggerFetch({
        mode,
        codes,
        timeframe,
        lookback_years: lookbackYears,
        include_index: true,
      });
      setFetchTaskId(task_id);
      unsubRef.current?.();
      unsubRef.current = subscribeSSE(
        `/api/data/tasks/${task_id}/stream`,
        (evt) => {
          if (evt.message) {
            setStatusMsg(evt.message);
            setLogs((prev) => [...prev.slice(-200), `[${evt.ts || ""}] ${evt.message}`]);
          }
          if (evt.type === "progress" && evt.total > 0) setProgress(Math.min(1, evt.current / evt.total));
          if (evt.type === "done") {
            setFetching(false);
            setFetchTaskId(null);
            setProgress(evt.status === "completed" ? 1 : 0);
            onStocksChanged();
          }
        },
        () => {
          setFetching(false);
          setFetchTaskId(null);
        },
      );
    } catch (e: any) {
      setFetching(false);
      setError(e.message || "抓取任务启动失败");
    }
  };

  const handleDelete = async (code: string, name: string) => {
    setError(null);
    try {
      await api.deleteStock(code, timeframe);
      if (selectedCode === code) setSelectedCode("");
      onStocksChanged();
      setStatusMsg(`已移除 [${TIMEFRAME_LABELS[timeframe]}] ${code} ${name}`);
    } catch (e: any) {
      setError(e.message);
    }
  };

  const textColor = dark ? "#c4c6d0" : "#44474f";
  const gridColor = dark ? "rgba(196,198,208,0.14)" : "rgba(68,71,79,0.14)";

  const klineOption: echarts.EChartsOption = useMemo(() => {
    const bars = kline?.bars || [];
    const dates = bars.map((b) => b.date);
    const ohlc = bars.map((b) => [b.open, b.close, b.low, b.high]);
    const vols = bars.map((b) => ({
      value: Math.round(b.volume / 100),
      itemStyle: { color: b.close >= b.open ? "rgba(198,40,40,0.65)" : "rgba(27,126,70,0.65)" },
    }));
    return {
      tooltip: { trigger: "axis", axisPointer: { type: "cross" } },
      legend: { data: ["K线", "MA5", "MA20", "MA60"], top: 0, textStyle: { color: textColor } },
      axisPointer: { link: [{ xAxisIndex: "all" }] },
      grid: [
        { left: 56, right: 20, top: 36, height: "56%" },
        { left: 56, right: 20, top: "73%", height: "16%" },
      ],
      xAxis: [
        {
          type: "category",
          data: dates,
          boundaryGap: true,
          axisLine: { lineStyle: { color: gridColor } },
          axisLabel: { color: textColor },
        },
        { type: "category", gridIndex: 1, data: dates, axisLabel: { show: false }, axisLine: { lineStyle: { color: gridColor } } },
      ],
      yAxis: [
        { scale: true, axisLabel: { color: textColor }, splitLine: { lineStyle: { color: gridColor } } },
        { gridIndex: 1, scale: true, axisLabel: { show: false }, splitLine: { show: false } },
      ],
      dataZoom: [
        { type: "inside", xAxisIndex: [0, 1], start: Math.max(0, 100 - (120 / Math.max(1, dates.length)) * 100), end: 100 },
        { type: "slider", xAxisIndex: [0, 1], bottom: 4, height: 18 },
      ],
      series: [
        { name: "K线", type: "candlestick", data: ohlc, itemStyle: { color: "#c62828", color0: "#1b7e46", borderColor: "#c62828", borderColor0: "#1b7e46" } },
        { name: "MA5", type: "line", data: bars.map((b) => b.ma5), smooth: true, showSymbol: false, lineStyle: { width: 1.5, color: "#1a5fb4" } },
        { name: "MA20", type: "line", data: bars.map((b) => b.ma20), smooth: true, showSymbol: false, lineStyle: { width: 1.5, color: "#f57c00" } },
        { name: "MA60", type: "line", data: bars.map((b) => b.ma60), smooth: true, showSymbol: false, lineStyle: { width: 1.5, color: "#7b1fa2" } },
        { name: "成交量(手)", type: "bar", xAxisIndex: 1, yAxisIndex: 1, data: vols },
      ],
    };
  }, [kline, dark, textColor, gridColor]);

  return (
    <>
      {error && (
        <div className="error-banner">
          <md-icon>error</md-icon>
          <span>{error}</span>
        </div>
      )}

      <div className="m3-card">
        <div className="m3-card-header">
          <div>
            <h3 className="m3-card-title">
              <md-icon>cloud_download</md-icon> 手动抓取 [{TIMEFRAME_LABELS[timeframe]}] 前复权行情
            </h3>
            <p className="m3-card-subtitle">
              沪 / 深 / 北交所全覆盖 · BaoStock → 腾讯 → Akshare 三源自动容错（右上角可切换 15m / 30m / 60m / 日线）
            </p>
          </div>
          <div className="form-field" style={{ flexDirection: "row", alignItems: "center", gap: 8 }}>
            <span className="form-label">历史范围</span>
            <select className="native-select" style={{ height: 36 }} value={lookbackYears} onChange={(e) => setLookbackYears(Number(e.target.value))}>
              <option value={1}>近 1 年</option>
              <option value={1.5}>近 1.5 年</option>
              <option value={2}>近 2 年</option>
              <option value={3}>近 3 年</option>
              <option value={5}>近 5 年</option>
            </select>
          </div>
        </div>

        <div className="row-actions" style={{ alignItems: "stretch" }}>
          <div className="search-wrap">
            <md-outlined-text-field
              style={{ width: "100%" }}
              label="输入股票代码或搜索名称（支持逗号分隔多股）"
              placeholder="如：603777, 000001.SZ 或 茅台"
              value={query}
              onInput={(e) => {
                setQuery(e.target.value);
                setShowSuggest(true);
              }}
              onFocus={() => setShowSuggest(true)}
              onBlur={() => setTimeout(() => setShowSuggest(false), 180)}
            />
            {showSuggest && suggestions.length > 0 && (
              <div className="search-dropdown">
                {suggestions.map((item) => (
                  <button
                    key={item.code}
                    className="search-option"
                    type="button"
                    onMouseDown={() => {
                      setQuery(item.code);
                      setShowSuggest(false);
                    }}
                  >
                    <span>
                      <strong>{item.code}</strong> · {item.name}
                    </span>
                    <span className="badge badge-neutral">{item.market.toUpperCase()}</span>
                  </button>
                ))}
              </div>
            )}
          </div>

          <md-filled-button disabled={fetching} onClick={() => startFetch("custom")}>
            <md-icon slot="icon">download</md-icon>
            立即抓取
          </md-filled-button>
          <md-filled-tonal-button disabled={fetching} onClick={() => startFetch("local")}>
            <md-icon slot="icon">refresh</md-icon>
            更新本地池 ({stocks.length})
          </md-filled-tonal-button>
          <md-outlined-button disabled={fetching} onClick={() => startFetch("pool")}>
            抓取核心 30 股
          </md-outlined-button>
          {fetching && fetchTaskId && <md-outlined-button onClick={() => api.cancelFetch(fetchTaskId)}>取消</md-outlined-button>}
        </div>

        {(fetching || statusMsg) && (
          <div style={{ marginTop: 14, display: "flex", flexDirection: "column", gap: 8 }}>
            <md-linear-progress value={progress} indeterminate={fetching && progress === 0} />
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 12, color: "var(--md-sys-color-on-surface-variant)" }}>
              <span>{statusMsg}</span>
              <md-text-button onClick={() => setShowLogs((v) => !v)}>{showLogs ? "收起日志" : "展开日志"}</md-text-button>
            </div>
            {showLogs && logs.length > 0 && <div className="log-box">{logs.join("\n")}</div>}
          </div>
        )}
      </div>

      <div className="grid-sidebar-left">
        <div className="m3-card">
          <div className="m3-card-header" style={{ marginBottom: 10 }}>
            <div>
              <h3 className="m3-card-title">[{TIMEFRAME_LABELS[timeframe]}] 股票池 ({stocks.length})</h3>
              <p className="m3-card-subtitle">点击任意标的查看 K 线与均线</p>
            </div>
          </div>
          <md-outlined-text-field style={{ width: "100%", marginBottom: 12 }} label="筛选代码或名称" value={filterText} onInput={(e) => setFilterText(e.target.value)} />
          <div className="stock-list-scroll">
            {filteredStocks.map((s) => (
              <div key={s.code} className={`stock-row ${selectedCode === s.code ? "active" : ""}`} onClick={() => setSelectedCode(s.code)}>
                <div className="stock-row-left">
                  <span className="stock-row-title">
                    {s.name} <span style={{ fontWeight: 400, opacity: 0.72, fontSize: 12 }}>{s.code}</span>
                  </span>
                  <span className="stock-row-sub">
                    {s.rows} 条 · {s.end_date} · {s.source}
                  </span>
                </div>
                <div style={{ textAlign: "right" }}>
                  <div style={{ fontSize: 13, fontWeight: 600 }}>{s.last_close.toFixed(2)}</div>
                  <div className={`badge ${s.last_pct_chg >= 0 ? "badge-up" : "badge-down"}`} style={{ padding: "1px 6px", fontSize: 11 }}>
                    {s.last_pct_chg >= 0 ? "+" : ""}
                    {s.last_pct_chg.toFixed(2)}%
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="m3-card">
          {kline ? (
            <>
              <div className="m3-card-header">
                <div>
                  <h3 className="m3-card-title">
                    {kline.name} ({kline.code}) · {TIMEFRAME_LABELS[timeframe]} K 线
                  </h3>
                  <p className="m3-card-subtitle">共 {kline.total_rows} 根 K 线（展示最近 {kline.bars.length} 根，支持滚轮缩放）</p>
                </div>
                <div className="row-actions">
                  <md-filled-tonal-button disabled={fetching} onClick={() => startFetch("custom", [kline.code])}>
                    <md-icon slot="icon">sync</md-icon>
                    刷新该股
                  </md-filled-tonal-button>
                  <md-outlined-button onClick={() => handleDelete(kline.code, kline.name)}>
                    <md-icon slot="icon">delete</md-icon>
                    删除
                  </md-outlined-button>
                </div>
              </div>
              {loadingKline ? <md-linear-progress indeterminate /> : <EChartBox option={klineOption} height={490} />}
            </>
          ) : (
            <div className="empty-state">
              <md-icon style={{ fontSize: 40 }}>candlestick_chart</md-icon>
              <div>请在左侧选择一只股票查看前复权 K 线</div>
            </div>
          )}
        </div>
      </div>
    </>
  );
}
