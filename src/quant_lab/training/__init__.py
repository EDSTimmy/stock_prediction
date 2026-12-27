"""量化评估指标与训练/推理统一管理。"""

from .metrics import compute_metrics, compute_naive_baseline, compute_prediction_diversity
from .trainer import QuantTrainer, delete_model_run, list_model_runs, load_run_manifest

__all__ = [
    "compute_metrics",
    "compute_naive_baseline",
    "compute_prediction_diversity",
    "QuantTrainer",
    "list_model_runs",
    "load_run_manifest",
    "delete_model_run",
]
