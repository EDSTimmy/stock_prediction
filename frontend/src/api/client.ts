export type TimeframeKey = "15m" | "30m" | "60m" | "1d";

export const TIMEFRAME_LABELS: Record<TimeframeKey, string> = {
  "15m": "15 分钟线",
  "30m": "30 分钟线",
  "60m": "60 分钟线",
  "1d": "日线",
};

export interface SystemStatus {
  torch_version: string;
  cuda_available: boolean;
  gpu_name: string;
  gpu_mem_used_mb: number;
  gpu_mem_total_mb: number;
  default_timeframe: TimeframeKey;
  supported_timeframes: TimeframeKey[];
  timeframe_stats: Record<string, { stock_count: number; model_count: number; latest_date: string | null }>;
  stock_count: number;
  catalog_size: number;
  has_market_index: boolean;
  latest_date: string | null;
  model_count: number;
  lookback_years: number;
}

export interface CatalogItem {
  code: string;
  name: string;
  market: string;
}

export interface StockMeta {
  code: string;
  market: string;
  timeframe?: string;
  sector?: string;
  name: string;
  source: string;
  rows: number;
  start_date: string;
  end_date: string;
  last_close: number;
  last_pct_chg: number;
  updated_at: string;
  note?: string;
}

export interface KlineBar {
  date: string;
  open: number;
  close: number;
  low: number;
  high: number;
  volume: number;
  pct_chg: number;
  ma5?: number;
  ma20?: number;
  ma60?: number;
}

export interface MetricSet {
  rmse: number;
  mae: number;
  mape: number;
  naive_mape?: number;
  mape_skill_pct?: number;
  rmse_1d: number;
  mape_1d: number;
  rmse_horizon: number;
  mape_horizon: number;
  price_r2: number;
  ret_r2: number;
  dir_acc_1d: number;
  dir_acc_horizon: number;
  dir_acc_mean: number;
  high_conf_da_30?: number;
  high_conf_da_20?: number;
  high_conf_1d_30?: number;
  hc_cutoff_1d?: number;
  ic: number;
  rank_ic: number;
  ic_1d?: number;
  ic_horizon: number;
  picp: number;
  pred_std_pct: number;
  true_std_pct: number;
  samples: number;
}

export interface FeatureImportanceItem {
  feature: string;
  label: string;
  importance: number;
  share_pct: number;
}

export interface NetBacktestReport {
  net_return_pct: number;
  gross_return_pct: number;
  annualized_net_return_pct: number;
  benchmark_return_pct: number;
  excess_net_return_pct: number;
  net_sharpe: number;
  max_drawdown_pct: number;
  total_cost_pct: number;
  avg_daily_turnover_pct: number;
  trade_count: number;
  win_rate_pct: number;
  active_days?: number;
  total_days?: number;
  buy_cost_bps: number;
  sell_cost_bps: number;
  round_trip_bps: number;
  params?: {
    top_k: number;
    exit_rank: number;
    min_hold: number;
    min_entry_ret: number;
    use_regime_filter: boolean;
  };
  equity_curve: Array<{
    date: string;
    net_nav: number;
    gross_nav: number;
    bench_nav: number;
    exposure: number;
  }>;
}

export interface ModelRunManifest {
  run_id: string;
  created_at: string;
  model_type: "patchtst" | "itransformer" | "bigru_attn" | "lightgbm" | "xgboost" | "catboost" | "ensemble";
  display_name: string;
  timeframe?: TimeframeKey;
  scope: "multi" | "single";
  target_symbol: string | null;
  symbols: string[];
  num_features: number;
  seq_len: number;
  horizon: number;
  device: string;
  duration_sec: number;
  split_dates: {
    train_end: string;
    val_start: string;
    val_end: string;
    test_start: string;
  };
  weights?: Record<string, number>;
  train_history: Array<{
    epoch: number;
    train_loss: number;
    val_loss: number;
    val_da: number;
    val_ic: number;
    gpu_mem_mb?: number;
  }>;
  val_metrics: MetricSet;
  test_metrics: MetricSet;
  baseline_metrics: MetricSet;
  diversity: {
    num_symbols: number;
    mean_pairwise_corr: number;
    max_pairwise_corr: number;
    cross_section_std_pct: number;
    is_diverse: boolean;
  };
  feature_importance: FeatureImportanceItem[];
  net_backtest?: NetBacktestReport;
}

export interface FuturePoint {
  step: number;
  date: string;
  pred_close: number;
  pred_ret_pct: number;
  q10_price: number;
  q90_price: number;
  up_prob_pct: number;
  high_confidence?: boolean;
}

export interface BacktestPoint {
  base_date: string;
  date: string;
  actual_close: number;
  pred_close_1d: number;
  pred_ret_1d_pct: number;
  actual_ret_1d_pct: number;
  up_prob_1d_pct: number;
}

export interface PredictModelResult {
  run_id: string;
  model_type: string;
  display_name: string;
  timeframe?: TimeframeKey;
  scope: string;
  horizon: number;
  seq_len: number;
  weights?: Record<string, number>;
  global_test_metrics: MetricSet;
  stock_test_metrics: MetricSet;
  stock_baseline_metrics: MetricSet;
  future: FuturePoint[];
  backtest: BacktestPoint[];
}

export interface PredictResponse {
  symbol: string;
  market: string;
  timeframe?: TimeframeKey;
  name: string;
  last_date: string;
  last_close: number;
  history: KlineBar[];
  models: PredictModelResult[];
  feature_importance: FeatureImportanceItem[];
  net_backtest?: NetBacktestReport;
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  if (!resp.ok) {
    let msg = `请求失败 (${resp.status})`;
    try {
      const err = await resp.json();
      if (err?.detail) msg = String(err.detail);
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  getStatus: () => requestJson<SystemStatus>("/api/system/status"),
  searchStocks: (q: string) =>
    requestJson<{ items: CatalogItem[] }>(`/api/data/search?q=${encodeURIComponent(q)}&limit=20`),
  listStocks: (timeframe: TimeframeKey) =>
    requestJson<{ timeframe: string; items: StockMeta[]; count: number; has_market_index: boolean; latest_date: string | null }>(
      `/api/data/stocks?timeframe=${encodeURIComponent(timeframe)}`,
    ),
  getKline: (code: string, timeframe: TimeframeKey, limit = 240) =>
    requestJson<{ code: string; market: string; timeframe: string; name: string; total_rows: number; bars: KlineBar[] }>(
      `/api/data/stocks/${encodeURIComponent(code)}/kline?timeframe=${encodeURIComponent(timeframe)}&limit=${limit}`,
    ),
  triggerFetch: (body: {
    codes?: string[];
    mode: "custom" | "pool" | "local";
    timeframe: TimeframeKey;
    lookback_years?: number;
    include_index?: boolean;
    refresh_catalog?: boolean;
  }) =>
    requestJson<{ task_id: string; timeframe: string; total_codes: number }>("/api/data/fetch", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  cancelFetch: (taskId: string) => requestJson<{ ok: boolean }>(`/api/data/tasks/${taskId}/cancel`, { method: "POST" }),
  deleteStock: (code: string, timeframe: TimeframeKey) =>
    requestJson<{ ok: boolean }>(`/api/data/stocks/${encodeURIComponent(code)}?timeframe=${encodeURIComponent(timeframe)}`, {
      method: "DELETE",
    }),
  listModels: (timeframe?: TimeframeKey) =>
    requestJson<{ items: ModelRunManifest[]; count: number }>(
      timeframe ? `/api/models?timeframe=${encodeURIComponent(timeframe)}` : "/api/models",
    ),
  deleteModel: (runId: string) => requestJson<{ ok: boolean }>(`/api/models/${encodeURIComponent(runId)}`, { method: "DELETE" }),
  startTrain: (body: {
    model_types: string[];
    timeframe: TimeframeKey;
    scope: "multi" | "single";
    target_symbol?: string;
    horizon: number;
    seq_len: number;
    epochs: number;
    batch_size: number;
    lr: number;
    use_gpu: boolean;
  }) =>
    requestJson<{ task_id: string; timeframe: string }>("/api/train/start", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  cancelTrain: (taskId: string) => requestJson<{ ok: boolean }>(`/api/train/tasks/${taskId}/cancel`, { method: "POST" }),
  getActiveTrain: () => requestJson<{ task: any | null }>("/api/train/active"),
  predict: (body: { symbol: string; timeframe: TimeframeKey; run_ids?: string[]; history_days?: number }) =>
    requestJson<PredictResponse>("/api/predict", {
      method: "POST",
      body: JSON.stringify(body),
    }),
};

export function subscribeSSE(url: string, onEvent: (evt: any) => void, onError?: () => void): () => void {
  const es = new EventSource(url);
  es.onmessage = (e) => {
    try {
      const payload = JSON.parse(e.data);
      onEvent(payload);
      if (payload?.type === "done") es.close();
    } catch {
      // ignore parse errors
    }
  };
  es.onerror = () => {
    es.close();
    if (onError) onError();
  };
  return () => es.close();
}
