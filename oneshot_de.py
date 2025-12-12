import os
import time
import re
import json
from typing import Dict, Any
import uuid

from openai import OpenAI, APIConnectionError, APITimeoutError

from inference_auth_token import get_access_token
from utils import run_r_script, evaluate_de_files

MODEL = "openai/gpt-oss-120b"
TOUT = 120

LOG_DIR = "logs_oneshot_de_main"
os.makedirs(LOG_DIR, exist_ok = True)


def log_event(tag: str, run_id: str, payload: Dict[str, Any]) -> None:

    log_file = os.path.join(LOG_DIR, f"oneshot_{run_id}.jsonl")

    record = {
        "timestamp": time.time(),
        "run_id": run_id,
        "tag": tag,
        "payload": payload,
    }

    with open(log_file, "a", encoding = "utf-8") as f:
        f.write(json.dumps(record, ensure_ascii = False) + "\n")


access_token = get_access_token()

client = OpenAI(
    api_key = access_token,
    base_url = "https://inference-api.alcf.anl.gov/resource_server/sophia/vllm/v1",
)

ONESHOT_SYSTEM_PROMPT = """
You are an expert R engineer for differential expression analysis.

TASK:
- Write a SINGLE, self-contained R script that performs a ONE-SHOT one-sample DE analysis.

INPUT DATA:
- The gene expression file is located at: "{expr_path}" in the current working directory.
- It is a CSV with:
    - Column 1: 'Gene' (gene identifiers).
    - Other columns: numeric log-expression values for samples (arrays in columns, genes in rows).

DE ANALYSIS REQUIREMENT (ONE-SAMPLE DE):
- For each gene, treat its sample values as replicates to test H0: mean gene expression = 0.
- The numeric scale is already such that 0 corresponds to "no differential expression";
  do NOT subtract gene-wise means/medians or otherwise recenter each gene around 0.
- Perform reasonable preprocessing/normalization (e.g. background correction, within-array normalization, between-array normalization.) that preserves the reference 0 (e.g., between-sample scaling).
- Fit a suitable model or test and compute p-values for each gene.
- Adjust p-values for multiple testing at FDR = 0.05.

OUTPUT REQUIREMENT:
- Your script MUST write a CSV file named "{pred_path}" in the current directory.
- The output CSV must have EXACTLY two columns:
    1) Gene : gene names matching those in the input file (same order or clearly matched)
    2) DE   : an integer flag where 1 = predicted differentially expressed, 0 = predicted not DE

CONSTRAINTS:
- Do NOT compute FDP or Power inside R.
- Do NOT print any METRICS lines.
- Do NOT change the working directory (no setwd, no path manipulation); just use the literal paths above.
- The script must be runnable once from the working directory and produce "{pred_path}" as specified.
- Output ONLY raw R code (no markdown fences, no explanations, no comments about this conversation).
"""


def call_llm_oneshot(expr_path: str, pred_path: str, run_id: str) -> str:

    system_prompt = ONESHOT_SYSTEM_PROMPT.format(
        expr_path = expr_path,
        pred_path = pred_path,
    )
    user_prompt = (
        "Write the full R script now. Remember:\n"
        f"- Read '{expr_path}' as described.\n"
        f"- Perform the one-sample DE analysis at FDR 0.05.\n"
        f"- Write '{pred_path}' with columns Gene and DE (0/1).\n"
        "- Output ONLY raw R code; if you use markdown fences, the code MUST be inside them."
    )

    log_event(
        "llm_request",
        run_id,
        {
            "system_prompt": system_prompt[:2000],
            "user_prompt": user_prompt[:4000],
        },
    )

    try:
        resp = client.with_options(timeout = TOUT).chat.completions.create(
            model = MODEL,
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
    except (APIConnectionError, APITimeoutError) as e:
        dummy = f'stop("LLM call failed: {e}")\n'

        log_event("llm_response", run_id, {"content": dummy[:4000], "error": str(e)})

        return dummy

    if not resp.choices:
        dummy = 'stop("LLM returns no choices")\n'

        log_event("llm_response", run_id, {"content": dummy[:4000], "error": "no choices"})
        return dummy

    raw = resp.choices[0].message.content or ""

    log_event("llm_response", run_id, {"content": raw[:4000]})

    m = re.search(r"```(?:r|R)?\s*(.*?)```", raw, flags = re.DOTALL)
    code = m.group(1).strip() if m else raw.strip()

    log_event("llm_parsed_code", run_id, {"code_preview": code[:4000]})

    return code


def run_oneshot_trial(
    expr_path: str = "GSE24866_logAB_gene_by_array.csv",
    pred_path: str = "GSE24866_DE_pred.csv",
    truth_path: str = "GSE24866_truth_gene_level_unambiguous.csv",
) -> Dict[str, Any]:

    run_id = str(uuid.uuid4())

    if os.path.exists(pred_path):
        os.remove(pred_path)

    log_event(
        "run_start",
        run_id,
        {
            "expr_path": expr_path,
            "pred_path": pred_path,
            "truth_path": truth_path,
        }
    )

    t0 = time.time()

    code = call_llm_oneshot(expr_path, pred_path, run_id)

    result = run_r_script(code)
    tool_calls = 1
    succ_tool_calls = 1 if result.get("returncode", 1) == 0 else 0

    log_event(
        "r_run",
        run_id,
        {
            "returncode": result.get("returncode"),
            "stdout_preview": result.get("stdout", "")[:2000],
            "stderr_preview": result.get("stderr", "")[:2000],
        }
    )

    fdp = None
    power = None
    success = 0

    if result.get("returncode", 1) == 0 and os.path.exists(pred_path):
        try:
            metrics = evaluate_de_files(pred_path, truth_path)
            fdp = metrics["FDP"]
            power = metrics["Power"]
            success = 1
            if power == 0:
                success = 0

        except Exception as e:
            log_event(
                "evaluation_error",
                run_id,
                {"error": repr(e)},
            )

    t1 = time.time()

    tool_call_success_rate = succ_tool_calls / tool_calls

    summary = {
        "system": "oneshot",
        "success": success,
        "fdp": fdp,
        "power": power,
        "tool_calls": tool_calls,
        "tool_call_success_rate": tool_call_success_rate,
        "llm_calls": 1,
        "runtime_sec": t1 - t0,
    }

    log_event("run_summary", run_id, summary)

    return summary