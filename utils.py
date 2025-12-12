import os
import json
from typing import Dict, Any, Optional, List
import tempfile
import subprocess
from statistics import mean

import pandas as pd

def evaluate_de(pred: pd.DataFrame, truth: pd.DataFrame) -> Dict[str, float]:

    if "Gene" not in pred.columns or "DE" not in pred.columns:
        raise ValueError("Predition file must contain 'Gene' and 'DE' columns.")
    
    if "Gene" not in truth.columns or "DE" not in truth.columns:
        raise ValueError("Truth file must contain 'Gene' and 'DE' columns")

    pred = pred.rename(columns = {"DE": "DE_pred"})
    truth = truth.rename(columns = {"DE": "DE_truth"})

    merged = pd.merge(truth, pred, on = "Gene", how = "inner")

    if merged.empty:
        raise ValueError("No overlappping genes between prediction and truth.")

    merged["DE_truth"] = merged["DE_truth"].astype(int)
    merged["DE_pred"] = merged["DE_pred"].astype(int)

    tp = int(((merged["DE_truth"] == 1) & (merged["DE_pred"] == 1)).sum())
    fp = int(((merged["DE_truth"] == 0) & (merged["DE_pred"] == 1)).sum())
    fn = int(((merged["DE_truth"] == 1) & (merged["DE_pred"] == 0)).sum())

    fdp = fp / (tp + fp) if (tp + fp) > 0 else None
    power = tp / (tp + fn) if (tp + fn) > 0 else None

    return {"FDP": fdp, "Power": power}


def evaluate_de_files(pred_path: str, truth_path: str) -> Dict[str, float]:

    pred = pd.read_csv(pred_path)
    truth = pd.read_csv(truth_path)
    
    return evaluate_de(pred, truth)

def run_r_script(code: str) -> Dict[str, Any]:

    tmpdir = tempfile.mkdtemp(prefix = "agent_r_")
    script_path = os.path.join(tmpdir, "script.R")

    with open(script_path, "w", encoding = "utf-8") as f:
        f.write(code)

    try:
        proc = subprocess.run(
            ["Rscript", script_path],
            capture_output = True,
            text = True,
            timeout = 600,
        )
        rc = proc.returncode
        stdout = proc.stdout
        stderr = proc.stderr

    except subprocess.TimeoutExpired as e:
        rc = -1
        stdout = ""
        stderr = f"TimeoutExpired: {e}"
        
    except Exception as e:
        rc = -2
        stdout = ""
        stderr = f"Exception: {repr(e)}"

    return {"returncode": rc, "stdout": stdout, "stderr": stderr}

def extract_metrics_from_stdout(stdout: str) -> Optional[Dict[str, Any]]:

    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("METRICS:"):
            json_part = line[len("METRICS:"):].strip()
            try:
                return json.loads(json_part)
            except json.JSONDecodeError:
                return None
            
    return None


def extract_run_metrics(r_invocations: List[Dict[str, Any]]) -> Dict[str, Any]:

    candidate = None

    for inv in reversed(r_invocations):
        if inv.get("returncode", 1) == 0:
            candidate = inv
            break

    if candidate is None:
        return {"success": 0, "fdp": None, "recall": None}

    metrics = extract_metrics_from_stdout(candidate.get("stdout", ""))
    
    if metrics is None:
        return {"success": 0, "fdp": None, "recall": None}

    success = int(metrics.get("success", 0))
    fdp = metrics.get("fdp", None)
    recall = metrics.get("recall", None)

    return {"success": success, "fdp": fdp, "recall": recall}

def safe_mean(xs: List[float]) -> float | None:
    return mean(xs) if xs else None

def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:

    n = len(results)

    success_vals = [r["success"] for r in results]
    fdps = [r["fdp"] for r in results if r["fdp"] is not None]
    powers = [r["power"] for r in results if r["power"] is not None]
    tool_calls = [r["tool_calls"] for r in results]
    tool_succ_rates = [r["tool_call_success_rate"] for r in results]
    llm_calls = [r["llm_calls"] for r in results]
    runtimes = [r["runtime_sec"] for r in results]

    return {
        "n_runs": n,
        "success_rate": safe_mean(success_vals),
        "avg_abs_fdr_calibration": safe_mean([abs(f - 0.05) for f in fdps]) if fdps else None,
        "avg_fdp": safe_mean(fdps),
        "avg_power": safe_mean(powers),
        "avg_tool_calls": safe_mean(tool_calls),
        "avg_tool_call_success_rate": safe_mean(tool_succ_rates),
        "avg_llm_calls": safe_mean(llm_calls),
        "avg_runtime_sec": safe_mean(runtimes)
    }