"""批量生成所有股票偏置文件"""
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable

codes = ["000001","000333","000725","000858","002415","002594","300750","600036",
         "600276","600519","600887","600900","601318","601899","603777","688981"]

for i, code in enumerate(codes):
    print(f"\n[{i+1}/{len(codes)}] {code} ...", flush=True)
    r = subprocess.run([
        PYTHON, "-u", str(ROOT / "scripts" / "predict.py"),
        "--model", "LSTM", "--test_code", code,
        "--predict_days", "5", "--test_gpu", "1", "--no_plot", "1",
    ], capture_output=True, text=True, timeout=360)
    if "Bias saved" in r.stdout or "Bias saved" in r.stderr:
        print(f"  [OK] {code}", flush=True)
    else:
        print(f"  [FAIL] {code}: {r.stderr[-200:] if r.stderr else r.stdout[-200:]}", flush=True)
