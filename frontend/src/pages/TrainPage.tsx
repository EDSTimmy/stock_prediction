import { useEffect, useMemo, useRef, useState } from "react";
import type * as echarts from "echarts";
import { EChartBox } from "../components/EChartBox";
import { api, subscribeSSE, TIMEFRAME_LABELS, type ModelRunManifest, type StockMeta, type SystemStatus, type TimeframeKey } from "../api/client";

interface TrainPageProps {
  status: SystemStatus | null;
  stocks: StockMeta[];
  models: ModelRunManifest[];
  timeframe: TimeframeKey;
  dark: boolean;
  onModelsChanged: () => void;
}

const MODEL_OPTIONS = [
  { key: "patchtst", label: "PatchTST v2 (GPU)" },
  { key: "itransformer", label: "iTransformer (GPU)" },
  { key: "bigru_attn", label: "BiGRU-TCN-Attn (GPU)" },
  { key: "lightgbm", label: "LightGBM (L1)" },
  { key: "xgboost", label: "XGBoost (GPU)" },
  { key: "catboost", label: "CatBoost (MAE)" },
  { key: "ensemble", label: "Stacking 校准融合" },
];

export function TrainPage({ status, stocks, models, timeframe, dark, onModelsChanged }: TrainPageProps) {
  const [selectedModels, setSelectedModels] = useState<string[]>(MODEL_OPTIONS.map((o) => o.key));
  const [scope, setScope] = useState<"multi" | "single">("multi");
  const [targetSymbol, setTargetSymbol] = useState<string>(stocks[0]?.code || "600519");
  const [horizon, setHorizon] = useState(3);
  const [seqLen, setSeqLen] = useState(48);
  const [epochs, setEpochs] = useState(40);
  const [batchSize, setBatchSize] = useState(256);
  const [lr, setLr] = useState(0.0005);
  const [useGpu, setUseGpu] = useState(true);

  const [training, setTraining] = useState(false);
  const [taskId, setTaskId] = useState<string | null>(null);
  const [progress, setProgress] = useState(0);
  const [currentLabel, setCurrentLabel] = useState("");
  const [activeModel, setActiveModel] = useState("");
  const [gpuMem, setGpuMem] = useState(0);
  const [logs, setLogs] = useState<string[]>([]);
  const [curve, setCurve] = useState<Array<{ x: string; train: number; val: number; da: number }>>([]);
  const [error, setError] = useState<string | null>(null);
  const unsubRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    if (stocks.length > 0 && !stocks.some((s) => s.code === targetSymbol)) setTargetSymbol(stocks[0].code);
  }, [stocks, targetSymbol]);

  useEffect(() => {
    api
      .getActiveTrain()
      .then((res) => {
        if (res.task?.task_id) attachStream(res.task.task_id);
      })
      .catch(() => {});
    return () => unsubRef.current?.();
  }, []);

  const toggleModel = (key: string) => {
    setSelectedModels((prev) => (prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key]));
  };

  const attachStream = (tid: string) => {
    setTraining(true);
    setTaskId(tid);
    unsubRef.current?.();
    unsubRef.current = subscribeSSE(
      `/api/train/tasks/${tid}/stream`,
      (evt) => {
        if (evt.message) {
          setCurrentLabel(evt.message);
          setLogs((prev) => [...prev.slice(-260), `[${evt.ts || ""}] ${evt.message}`]);
        }
        if (evt.type === "epoch") {
          setActiveModel(evt.model || "");
          if (evt.gpu_mem_mb) setGpuMem(evt.gpu_mem_mb);
          if (evt.total_epochs > 0) setProgress(Math.min(0.99, evt.epoch / evt.total_epochs));
          setCurve((prev) => [
            ...prev.slice(-180),
            { x: `${(evt.model || "").slice(0, 5)}-${evt.epoch}`, train: Number(evt.train_loss || 0), val: Number(evt.val_loss || 0), da: Number(evt.val_da || 0) },
          ]);
        }
        if (evt.type === "model_done") onModelsChanged();
        if (evt.type === "done") {
          setTraining(false);
          setTaskId(null);
          setProgress(evt.status === "completed" ? 1 : 0);
          onModelsChanged();
        }
      },
      () => {
        setTraining(false);
        setTaskId(null);
      },
    );
  };

  const handleStart = async () => {
    setError(null);
    if (selectedModels.length === 0) {
      setError("请至少选择一个要训练的模型");
      return;
    }
    setCurve([]);
    setLogs([]);
    setProgress(0);
    setGpuMem(0);
    setCurrentLabel(`正在初始化 [${TIMEFRAME_LABELS[timeframe]}] 严格因果数据集与 GPU...`);
    try {
      const { task_id } = await api.startTrain({
        model_types: selectedModels,
        timeframe,
        scope,
        target_symbol: scope === "single" ? targetSymbol : undefined,
        horizon,
        seq_len: seqLen,
        epochs,
        batch_size: batchSize,
        lr,
        use_gpu: useGpu,
      });
      attachStream(task_id);
    } catch (e: any) {
      setError(e.message || "启动训练失败");
    }
  };

  const handleDeleteModel = async (runId: string) => {
    try {
      await api.deleteModel(runId);
      onModelsChanged();
    } catch (e: any) {
      setError(e.message);
    }
  };

  const textColor = dark ? "#c4c6d0" : "#44474f";
  const gridColor = dark ? "rgba(196,198,208,0.14)" : "rgba(68,71,79,0.14)";

  const curveOption: echarts.EChartsOption = useMemo(
    () => ({
      tooltip: { trigger: "axis" },
      legend: { bottom: 0, textStyle: { color: textColor } },
      grid: { top: 24, left: 52, right: 52, bottom: 44 },
      xAxis: { type: "category", data: curve.map((p) => p.x), axisLabel: { color: textColor, fontSize: 11 }, axisLine: { lineStyle: { color: gridColor } } },
      yAxis: [
        { type: "value", name: "Loss/MAE", nameTextStyle: { color: textColor }, axisLabel: { color: textColor }, splitLine: { lineStyle: { color: gridColor } } },
        { type: "value", name: "DA (%)", min: 35, max: 75, nameTextStyle: { color: textColor }, axisLabel: { color: textColor }, splitLine: { show: false } },
      ],
      series: [
        { name: "Train Loss", type: "line", smooth: true, showSymbol: false, data: curve.map((p) => p.train), lineStyle: { width: 2, color: dark ? "#a9c7ff" : "#1a5fb4" } },
        { name: "Val Loss/MAE", type: "line", smooth: true, showSymbol: false, data: curve.map((p) => p.val), lineStyle: { width: 2, color: dark ? "#ffb4ab" : "#c62828" } },
        { name: "Val DA (%)", type: "line", yAxisIndex: 1, smooth: true, showSymbol: false, data: curve.map((p) => p.da), lineStyle: { width: 2, type: "dashed", color: dark ? "#56d38d" : "#1b7e46" } },
      ],
    }),
    [curve, dark, textColor, gridColor],
  );

  return (
    <>
      {error && (
        <div className="error-banner">
          <md-icon>error</md-icon>
          <span>{error}</span>
        </div>
      )}

      <div className="grid-sidebar-wide">
        <div className="m3-card" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <div>
            <h3 className="m3-card-title">
              <md-icon>tune</md-icon> GPU 训练配置 · {TIMEFRAME_LABELS[timeframe]}
            </h3>
            <p className="m3-card-subtitle">SmoothL1(β=0.25%) + IC 损失 + EMA + 二阶段 Stacking 校准</p>
          </div>

          <div className="form-field">
            <span className="form-label">选择模型（6 大异构模型 + 二阶段融合）</span>
            <md-chip-set>
              {MODEL_OPTIONS.map((opt) => (
                <md-filter-chip key={opt.key} label={opt.label} selected={selectedModels.includes(opt.key)} onClick={() => toggleModel(opt.key)} />
              ))}
            </md-chip-set>
          </div>

          <div className="form-grid">
            <div className="form-field">
              <span className="form-label">训练模式</span>
              <select className="native-select" value={scope} onChange={(e) => setScope(e.target.value as "multi" | "single")}>
                <option value="multi">多股联合训练 ({stocks.length} 只)</option>
                <option value="single">单股独立训练</option>
              </select>
            </div>
            {scope === "single" && (
              <div className="form-field">
                <span className="form-label">目标股票</span>
                <select className="native-select" value={targetSymbol} onChange={(e) => setTargetSymbol(e.target.value)}>
                  {stocks.map((s) => (
                    <option key={s.code} value={s.code}>
                      {s.code} {s.name}
                    </option>
                  ))}
                </select>
              </div>
            )}
            <div className="form-field">
              <span className="form-label">预测未来步长 (Horizon)</span>
              <select className="native-select" value={horizon} onChange={(e) => setHorizon(Number(e.target.value))}>
                {[1, 2, 3, 4, 5].map((h) => (
                  <option key={h} value={h}>
                    未来 {h} 根 K 线
                  </option>
                ))}
              </select>
            </div>
            <div className="form-field">
              <span className="form-label">回看窗口 (Seq Len)</span>
              <select className="native-select" value={seqLen} onChange={(e) => setSeqLen(Number(e.target.value))}>
                {[24, 32, 48, 60].map((l) => (
                  <option key={l} value={l}>
                    {l} 根 K 线
                  </option>
                ))}
              </select>
            </div>
            <div className="form-field">
              <span className="form-label">训练轮数 (Epochs)</span>
              <md-outlined-text-field type="number" value={String(epochs)} onInput={(e) => setEpochs(Math.max(3, Number(e.target.value) || 40))} />
            </div>
            <div className="form-field">
              <span className="form-label">批大小 (Batch Size)</span>
              <select className="native-select" value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))}>
                {[128, 256, 512].map((b) => (
                  <option key={b} value={b}>
                    {b}
                  </option>
                ))}
              </select>
            </div>
            <div className="form-field">
              <span className="form-label">学习率</span>
              <md-outlined-text-field type="number" step="0.0001" value={String(lr)} onInput={(e) => setLr(Number(e.target.value) || 0.0005)} />
            </div>
            <div className="form-field" style={{ justifyContent: "center" }}>
              <span className="form-label">CUDA GPU 加速</span>
              <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <md-switch selected={useGpu && !!status?.cuda_available} disabled={!status?.cuda_available} onChange={(e: any) => setUseGpu(Boolean(e.target.selected))} />
                <span style={{ fontSize: 12, color: "var(--md-sys-color-on-surface-variant)" }}>
                  {status?.cuda_available ? status.gpu_name.replace("NVIDIA GeForce ", "") : "不可用"}
                </span>
              </div>
            </div>
          </div>

          <div className="row-actions" style={{ marginTop: 4 }}>
            <md-filled-button disabled={training || stocks.length === 0} onClick={handleStart} style={{ flex: 1 }}>
              <md-icon slot="icon">rocket_launch</md-icon>
              {training ? "训练运行中..." : `开始 [${TIMEFRAME_LABELS[timeframe]}] 训练`}
            </md-filled-button>
            {training && taskId && <md-outlined-button onClick={() => api.cancelTrain(taskId)}>中止</md-outlined-button>}
          </div>
        </div>

        <div className="m3-card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div className="m3-card-header" style={{ marginBottom: 0 }}>
            <div>
              <h3 className="m3-card-title">
                <md-icon>monitoring</md-icon> 实时训练监控
              </h3>
              <p className="m3-card-subtitle">{currentLabel || "等待启动训练任务"}</p>
            </div>
            <div className="row-actions">
              {activeModel && <span className="badge badge-primary">{activeModel}</span>}
              {gpuMem > 0 && <span className="badge badge-neutral">显存 {gpuMem.toFixed(0)} MB</span>}
            </div>
          </div>

          <md-linear-progress value={progress} indeterminate={training && progress === 0} />

          {curve.length > 0 ? (
            <EChartBox option={curveOption} height={290} />
          ) : (
            <div className="empty-state" style={{ padding: "36px 20px" }}>
              <md-icon style={{ fontSize: 36 }}>show_chart</md-icon>
              <div>启动训练后，此处实时推送 Loss/MAE 与方向准确率曲线</div>
            </div>
          )}

          <div className="log-box">{logs.length > 0 ? logs.join("\n") : "训练日志将在此处实时滚动输出..."}</div>
        </div>
      </div>

      <div className="m3-card">
        <div className="m3-card-header">
          <div>
            <h3 className="m3-card-title">[{TIMEFRAME_LABELS[timeframe]}] 模型仓库 ({models.length})</h3>
            <p className="m3-card-subtitle">含样本外 MAPE、Skill vs Naive、全样本 DA、高置信度 Top-30% DA 与多股独立性校验</p>
          </div>
        </div>
        <div className="table-wrap">
          <table className="m3-table">
            <thead>
              <tr>
                <th>Run ID</th>
                <th>模型</th>
                <th>MAPE</th>
                <th>Skill</th>
                <th>DA</th>
                <th>Top-30% DA</th>
                <th>IC</th>
                <th>RankIC</th>
                <th>多股相关</th>
                <th>耗时</th>
                <th>操作</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => {
                const sk = m.test_metrics.mape_skill_pct ?? 0;
                return (
                  <tr key={m.run_id}>
                    <td style={{ fontFamily: "var(--md-ref-typeface-mono)", fontSize: 11 }}>{m.run_id}</td>
                    <td style={{ fontWeight: 600 }}>{m.display_name}</td>
                    <td>{m.test_metrics.mape.toFixed(3)}%</td>
                    <td>
                      <span className={`badge ${sk >= 0 ? "badge-up" : "badge-neutral"}`}>
                        {sk >= 0 ? "+" : ""}
                        {sk.toFixed(2)}%
                      </span>
                    </td>
                    <td>{m.test_metrics.dir_acc_mean.toFixed(2)}%</td>
                    <td>{(m.test_metrics.high_conf_da_30 ?? m.test_metrics.dir_acc_mean).toFixed(2)}%</td>
                    <td style={{ fontWeight: 600 }}>{m.test_metrics.ic.toFixed(4)}</td>
                    <td>{m.test_metrics.rank_ic.toFixed(4)}</td>
                    <td>
                      <span className={`badge ${m.diversity.is_diverse ? "badge-down" : "badge-up"}`}>
                        {m.diversity.mean_pairwise_corr.toFixed(3)}
                      </span>
                    </td>
                    <td>{m.duration_sec}s</td>
                    <td>
                      <md-text-button onClick={() => handleDeleteModel(m.run_id)}>删除</md-text-button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}
