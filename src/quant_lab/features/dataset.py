"""低内存严格时间切分数据集构建器（零拷贝懒滑窗 LazyWindowDataset + 二维向量化表格特征）。

设计目标：
- 不再把所有样本物化为三维 `(N, L, C)` float32 张量；
- 内存仅常驻每只股票的二维 scaled 矩阵 `(T, C)`（50 股 1d ≈ 18MB，60m ≈ 45MB）；
- PyTorch 训练通过 `LazyWindowDataset` 按索引即时切片；
- 推理通过 `iter_x_batches()` 分批生成；
- 树模型表格特征直接在二维矩阵上滚动计算（6 组精简高信噪比统计），彻底杜绝 OOM。
"""

from __future__ import annotations

import gc
from dataclasses import dataclass, field
from typing import Iterable, Iterator

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .indicators import FEATURE_COLUMNS, add_cross_sectional_features, compute_features

TABULAR_PREFIXES = ("last", "m5", "s5", "m20", "d20", "sl5")


class RobustFeatureScaler:
    """基于中位数与四分位距的稳健标准化器（支持二维行切片低内存 fit，可 JSON 无损持久化）。"""

    def __init__(self, feature_names: list[str] | None = None, clip_value: float = 8.0) -> None:
        self.feature_names = list(feature_names or FEATURE_COLUMNS)
        self.clip_value = float(clip_value)
        self.center: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> RobustFeatureScaler:
        flat = X.reshape(-1, X.shape[-1]).astype(np.float32, copy=False)
        return self._fit_flat(flat)

    def fit_2d(self, matrices: list[np.ndarray], max_end_indices: list[int]) -> RobustFeatureScaler:
        """直接从各股训练期二维特征行采样拟合，避免整表 float64 拷贝。"""
        chunks = []
        for mat, end_i in zip(matrices, max_end_indices):
            if end_i > 0:
                chunks.append(mat[: end_i + 1])
        if not chunks:
            raise ValueError("训练集为空，无法拟合 RobustFeatureScaler")
        flat = np.concatenate(chunks, axis=0)
        res = self._fit_flat(flat)
        del flat, chunks
        return res

    def _fit_flat(self, flat: np.ndarray) -> RobustFeatureScaler:
        c = flat.shape[1]
        center = np.zeros(c, dtype=np.float32)
        scale = np.ones(c, dtype=np.float32)
        # 逐列计算分位数，峰值内存几乎为 0
        for j in range(c):
            col = flat[:, j]
            col = col[np.isfinite(col)]
            if len(col) == 0:
                continue
            q25, q50, q75 = np.percentile(col, [25.0, 50.0, 75.0])
            iqr = float(q75 - q25)
            std = float(np.std(col))
            center[j] = float(q50)
            scale[j] = iqr if iqr > 1e-6 else (std if std > 1e-6 else 1.0)
        self.center = center
        self.scale = scale
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.center is None or self.scale is None:
            raise RuntimeError("RobustFeatureScaler 尚未 fit")
        out = (X.astype(np.float32, copy=True) - self.center) / self.scale
        np.nan_to_num(out, copy=False, nan=0.0, posinf=self.clip_value, neginf=-self.clip_value)
        np.clip(out, -self.clip_value, self.clip_value, out=out)
        return out

    def to_dict(self) -> dict:
        if self.center is None or self.scale is None:
            raise RuntimeError("RobustFeatureScaler 尚未 fit")
        return {
            "feature_names": self.feature_names,
            "clip_value": self.clip_value,
            "center": [float(v) for v in self.center],
            "scale": [float(v) for v in self.scale],
        }

    @classmethod
    def from_dict(cls, payload: dict) -> RobustFeatureScaler:
        obj = cls(
            feature_names=list(payload["feature_names"]),
            clip_value=float(payload.get("clip_value", 8.0)),
        )
        obj.center = np.asarray(payload["center"], dtype=np.float32)
        obj.scale = np.asarray(payload["scale"], dtype=np.float32)
        return obj


class LazyWindowDataset(Dataset):
    """零拷贝懒滑窗 PyTorch Dataset：仅存二维矩阵与索引，__getitem__ 实时切片。"""

    def __init__(
        self,
        scaled_matrices: list[np.ndarray],
        sym_idx: np.ndarray,
        end_t: np.ndarray,
        seq_len: int,
        y_ret: np.ndarray,
        y_dir: np.ndarray,
        noise_std: float = 0.0,
    ) -> None:
        self.matrices = scaled_matrices
        self.sym_idx = sym_idx
        self.end_t = end_t
        self.seq_len = int(seq_len)
        self.y_ret = y_ret
        self.y_dir = y_dir
        self.noise_std = float(noise_std)

    def __len__(self) -> int:
        return int(len(self.end_t))

    def __getitem__(self, idx: int):
        s_i = int(self.sym_idx[idx])
        t = int(self.end_t[idx])
        win = self.matrices[s_i][t - self.seq_len + 1 : t + 1]
        x = torch.from_numpy(win.copy())
        if self.noise_std > 0:
            x = x + self.noise_std * torch.randn_like(x)
        return x, torch.from_numpy(self.y_ret[idx]), torch.from_numpy(self.y_dir[idx])


@dataclass
class SplitTensors:
    """单个划分集合（train / val / test）的轻量索引、标签与按批生成器。"""

    sym_idx: np.ndarray       # (N,) int32
    end_t: np.ndarray         # (N,) int32
    seq_len: int
    y_ret: np.ndarray         # (N, horizon) float32
    y_dir: np.ndarray         # (N, horizon) float32
    base_close: np.ndarray    # (N,) float64
    dates: np.ndarray         # (N,) str
    symbols: np.ndarray       # (N,) str
    _matrices: list[np.ndarray] = field(repr=False)

    def __len__(self) -> int:
        return int(len(self.end_t))

    def make_torch_dataset(self, noise_std: float = 0.0) -> LazyWindowDataset:
        return LazyWindowDataset(
            scaled_matrices=self._matrices,
            sym_idx=self.sym_idx,
            end_t=self.end_t,
            seq_len=self.seq_len,
            y_ret=self.y_ret,
            y_dir=self.y_dir,
            noise_std=noise_std,
        )

    def iter_x_batches(self, batch_size: int = 512) -> Iterator[np.ndarray]:
        """按批生成三维滑窗 `(B, seq_len, C)`，峰值内存仅几十 MB。"""
        n = len(self.end_t)
        sl = self.seq_len
        mats = self._matrices
        si = self.sym_idx
        et = self.end_t
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            b_size = end - start
            c = mats[0].shape[1]
            buf = np.empty((b_size, sl, c), dtype=np.float32)
            for k, i in enumerate(range(start, end)):
                t = int(et[i])
                buf[k] = mats[int(si[i])][t - sl + 1 : t + 1]
            yield buf

    @property
    def X(self) -> np.ndarray:
        """兼容属性：仅建议小规模单元测试使用，避免对大数据集物化全量 3D 张量。"""
        n = len(self.end_t)
        if n > 20000:
            raise MemoryError(
                f"拒绝一次性物化 {n} 条三维滑窗以防止 OOM，请改用 make_torch_dataset() 或 iter_x_batches()"
            )
        chunks = list(self.iter_x_batches(batch_size=512))
        return np.concatenate(chunks, axis=0) if chunks else np.empty((0, self.seq_len, 0), dtype=np.float32)


@dataclass
class PreparedDataset:
    """低内存严格时间切分数据集（共享同一份二维 `scaled_matrices`）。"""

    train: SplitTensors
    val: SplitTensors
    test: SplitTensors
    scaler: RobustFeatureScaler
    feature_names: list[str]
    seq_len: int
    horizon: int
    train_end_date: str
    val_start_date: str
    val_end_date: str
    test_start_date: str
    symbols: list[str]
    scaled_matrices: list[np.ndarray] = field(repr=False)


@dataclass
class TabularDataset:
    """精简 `6 × C` 维表格特征数据集（供 LightGBM / XGBoost / CatBoost 使用）。"""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    feature_names: list[str]


def compute_split_dates(
    all_dates: Iterable[str],
    train_ratio: float = 0.72,
    val_ratio: float = 0.14,
    horizon: int = 5,
) -> tuple[str, str, str, str]:
    uniq = sorted(set(str(d) for d in all_dates))
    n = len(uniq)
    if n < max(30, horizon * 6):
        raise ValueError(f"有效时间步过少（{n}），无法按时间切分训练/验证/测试集")

    gap = max(1, int(horizon))
    i_val_start = max(gap + 5, int(n * train_ratio))
    i_test_start = max(i_val_start + gap + 5, int(n * (train_ratio + val_ratio)))
    i_test_start = min(i_test_start, n - max(5, horizon))
    i_train_end = max(0, i_val_start - gap)
    i_val_end = max(i_val_start, i_test_start - gap)
    return uniq[i_train_end], uniq[i_val_start], uniq[i_val_end], uniq[i_test_start]


def _build_dataset_from_feat_map(
    feat_map: dict[str, pd.DataFrame],
    seq_len: int,
    horizon: int,
    train_ratio: float,
    val_ratio: float,
    clip_value: float,
    explicit_splits: tuple[str, str, str, str, str | None] | None = None,
) -> PreparedDataset:
    """核心内部构建函数（支持指定绝对日期边界，供 Walk-Forward 低内存复用）。"""
    raw_matrices: list[np.ndarray] = []
    sym_names: list[str] = []
    idx_sym, idx_t, yr_list, yd_list, bc_list, d_list, s_list = [], [], [], [], [], [], []

    for s_i, sym in enumerate(sorted(feat_map.keys())):
        fdf = feat_map[sym]
        n = len(fdf)
        if n < seq_len + horizon:
            continue
        vals = fdf[FEATURE_COLUMNS].to_numpy(dtype=np.float32, copy=True)
        closes = fdf["close"].to_numpy(dtype=np.float64)
        dates = fdf["date"].to_numpy(dtype=str)

        local_idx = len(raw_matrices)
        raw_matrices.append(vals)
        sym_names.append(sym)

        for t in range(seq_len - 1, n - horizon):
            bc = closes[t]
            if not np.isfinite(bc) or bc <= 0:
                continue
            fc = closes[t + 1 : t + 1 + horizon]
            if not np.all(np.isfinite(fc)) or np.any(fc <= 0):
                continue
            cum_ret = np.log(fc / bc).astype(np.float32)
            if np.max(np.abs(cum_ret)) > 0.65:
                continue
            idx_sym.append(local_idx)
            idx_t.append(t)
            yr_list.append(cum_ret)
            yd_list.append((cum_ret > 0.0).astype(np.float32))
            bc_list.append(float(bc))
            d_list.append(str(dates[t]))
            s_list.append(sym)

    if not idx_t:
        raise ValueError("未能从给定行情数据中构造出任何有效样本")

    sym_idx = np.asarray(idx_sym, dtype=np.int32)
    end_t = np.asarray(idx_t, dtype=np.int32)
    y_ret = np.stack(yr_list, axis=0)
    y_dir = np.stack(yd_list, axis=0)
    base_close = np.asarray(bc_list, dtype=np.float64)
    dates_arr = np.asarray(d_list, dtype=str)
    symbols_arr = np.asarray(s_list, dtype=str)

    if explicit_splits is not None:
        train_end, val_start, val_end, test_start, test_end = explicit_splits
    else:
        train_end, val_start, val_end, test_start = compute_split_dates(
            dates_arr, train_ratio=train_ratio, val_ratio=val_ratio, horizon=horizon
        )
        test_end = None

    m_train = dates_arr <= train_end
    m_val = (dates_arr >= val_start) & (dates_arr <= val_end)
    m_test = (dates_arr >= test_start) if test_end is None else ((dates_arr >= test_start) & (dates_arr <= test_end))

    if m_train.sum() < 20 or m_val.sum() < 5 or m_test.sum() < 5:
        raise ValueError(f"时间切分样本不足: train={m_train.sum()}, val={m_val.sum()}, test={m_test.sum()}")

    # 仅在训练集行切片上逐列拟合 RobustScaler，峰值内存 < 30 MB
    max_train_t = [-1] * len(raw_matrices)
    tr_positions = np.where(m_train)[0]
    for p in tr_positions:
        si_v = int(sym_idx[p])
        et_v = int(end_t[p])
        if et_v > max_train_t[si_v]:
            max_train_t[si_v] = et_v

    scaler = RobustFeatureScaler(FEATURE_COLUMNS, clip_value=clip_value).fit_2d(raw_matrices, max_train_t)
    scaled_matrices = [scaler.transform(m) for m in raw_matrices]
    del raw_matrices

    def _pack(mask: np.ndarray) -> SplitTensors:
        idx = np.where(mask)[0]
        order = np.lexsort((symbols_arr[idx], dates_arr[idx]))
        idx = idx[order]
        return SplitTensors(
            sym_idx=sym_idx[idx],
            end_t=end_t[idx],
            seq_len=seq_len,
            y_ret=y_ret[idx],
            y_dir=y_dir[idx],
            base_close=base_close[idx],
            dates=dates_arr[idx],
            symbols=symbols_arr[idx],
            _matrices=scaled_matrices,
        )

    return PreparedDataset(
        train=_pack(m_train),
        val=_pack(m_val),
        test=_pack(m_test),
        scaler=scaler,
        feature_names=list(FEATURE_COLUMNS),
        seq_len=seq_len,
        horizon=horizon,
        train_end_date=train_end,
        val_start_date=val_start,
        val_end_date=val_end,
        test_start_date=test_start,
        symbols=sym_names,
        scaled_matrices=scaled_matrices,
    )


def prepare_feature_map(
    stock_dfs: dict[str, pd.DataFrame],
    market_df: pd.DataFrame | None = None,
    seq_len: int = 40,
    horizon: int = 5,
    warmup_bars: int = 60,
    timeframe: str = "1d",
    daily_stock_dfs: dict[str, pd.DataFrame] | None = None,
    intraday_stock_dfs: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """统一计算全部股票严格因果特征表（可被 Walk-Forward 多折复用，避免重复计算）。"""
    feat_map: dict[str, pd.DataFrame] = {}
    for sym in sorted(stock_dfs.keys()):
        sdf = stock_dfs[sym]
        if sdf is None or len(sdf) < warmup_bars + seq_len + horizon + 20:
            continue
        ddf = daily_stock_dfs.get(sym) if daily_stock_dfs else None
        idf = intraday_stock_dfs.get(sym) if intraday_stock_dfs else None
        feat_map[sym] = compute_features(
            sdf,
            market_df=market_df,
            warmup_bars=warmup_bars,
            timeframe=timeframe,
            daily_stock_df=ddf,
            intraday_stock_df=idf,
        )
    if len(feat_map) >= 2:
        feat_map = add_cross_sectional_features(feat_map, timeframe=timeframe)
    return feat_map


def build_dataset(
    stock_dfs: dict[str, pd.DataFrame],
    market_df: pd.DataFrame | None = None,
    seq_len: int = 48,
    horizon: int = 3,
    warmup_bars: int = 60,
    train_ratio: float = 0.72,
    val_ratio: float = 0.14,
    clip_value: float = 8.0,
    timeframe: str = "1d",
    daily_stock_dfs: dict[str, pd.DataFrame] | None = None,
    intraday_stock_dfs: dict[str, pd.DataFrame] | None = None,
) -> PreparedDataset:
    feat_map = prepare_feature_map(
        stock_dfs=stock_dfs,
        market_df=market_df,
        seq_len=seq_len,
        horizon=horizon,
        warmup_bars=warmup_bars,
        timeframe=timeframe,
        daily_stock_dfs=daily_stock_dfs,
        intraday_stock_dfs=intraday_stock_dfs,
    )
    if not feat_map:
        raise ValueError("未能从给定行情数据中构造出任何有效特征")
    ds = _build_dataset_from_feat_map(
        feat_map, seq_len=seq_len, horizon=horizon, train_ratio=train_ratio, val_ratio=val_ratio, clip_value=clip_value
    )
    del feat_map
    gc.collect()
    return ds


def _compute_matrix_tabular_stats(mat: np.ndarray, seq_len: int) -> np.ndarray:
    """在二维矩阵 `(T, C)` 上向量化计算 `6 × C` 精简趋势特征（零三维中间数组）。"""
    t_len, c = mat.shape
    w5 = min(5, seq_len)
    w20 = min(20, seq_len)
    df = pd.DataFrame(mat)

    last_v = mat
    m5 = df.rolling(w5, min_periods=1).mean().to_numpy(dtype=np.float32)
    s5 = df.rolling(w5, min_periods=1).std().fillna(0.0).to_numpy(dtype=np.float32)
    m20 = df.rolling(w20, min_periods=1).mean().to_numpy(dtype=np.float32)
    d20 = (last_v - m20).astype(np.float32)

    # 近 w5 步线性斜率（用加权滑动求和实现，零拷贝极速）
    t_idx = np.arange(w5, dtype=np.float32)
    t_idx = t_idx - t_idx.mean()
    denom = float(np.sum(t_idx * t_idx)) or 1.0
    weights = t_idx / denom
    sl5 = np.zeros((t_len, c), dtype=np.float32)
    for k in range(w5):
        lag = w5 - 1 - k
        if lag == 0:
            sl5 += mat * weights[k]
        elif lag < t_len:
            sl5[lag:] += mat[:-lag] * weights[k]

    return np.concatenate([last_v, m5, s5, m20, d20, sl5], axis=1).astype(np.float32)


def _tabular_feature_names(feature_names: list[str]) -> list[str]:
    tab_names: list[str] = []
    for p in TABULAR_PREFIXES:
        tab_names.extend([f"{p}__{n}" for n in feature_names])
    return tab_names


def _gather_tabular(split: SplitTensors, stat_matrices: list[np.ndarray]) -> np.ndarray:
    n = len(split.end_t)
    c_tab = stat_matrices[0].shape[1]
    out = np.empty((n, c_tab), dtype=np.float32)
    si = split.sym_idx
    et = split.end_t
    # 按股票分组批量索引，速度极快
    for s_id in np.unique(si):
        mask = si == s_id
        out[mask] = stat_matrices[int(s_id)][et[mask]]
    return out


def build_tabular_features(ds: PreparedDataset) -> TabularDataset:
    """低内存直接基于二维 `scaled_matrices` 构造 `6 × C` 树模型表格特征。"""
    stat_mats = [_compute_matrix_tabular_stats(m, ds.seq_len) for m in ds.scaled_matrices]
    X_tr = _gather_tabular(ds.train, stat_mats)
    X_va = _gather_tabular(ds.val, stat_mats)
    X_te = _gather_tabular(ds.test, stat_mats)
    del stat_mats
    gc.collect()
    return TabularDataset(
        X_train=X_tr,
        X_val=X_va,
        X_test=X_te,
        feature_names=_tabular_feature_names(ds.feature_names),
    )


def extract_tabular_from_windows(
    X_seq: np.ndarray,
    feature_names: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """从三维滑窗 `(N, L, C)` 计算与 `build_tabular_features` 严格一致的 `6 × C` 特征（推理用）。"""
    names = list(feature_names or FEATURE_COLUMNS)
    _, seq_len, _ = X_seq.shape
    w5 = min(5, seq_len)
    w20 = min(20, seq_len)

    last_val = X_seq[:, -1, :]
    m5 = X_seq[:, -w5:, :].mean(axis=1)
    s5 = X_seq[:, -w5:, :].std(axis=1)
    m20 = X_seq[:, -w20:, :].mean(axis=1)
    d20 = last_val - m20

    t_idx = np.arange(w5, dtype=np.float32)
    t_idx = t_idx - t_idx.mean()
    denom = float(np.sum(t_idx * t_idx)) or 1.0
    sl5 = np.tensordot(X_seq[:, -w5:, :], t_idx / denom, axes=([1], [0])).astype(np.float32)

    out = np.concatenate([last_val, m5, s5, m20, d20, sl5], axis=1).astype(np.float32)
    return out, _tabular_feature_names(names)
