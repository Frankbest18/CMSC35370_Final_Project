import os
import json
import time
from typing import Dict, Any, List, Optional, Literal, TypedDict
import uuid

from openai import OpenAI, APIConnectionError, APITimeoutError
from langgraph.graph import StateGraph, END

from inference_auth_token import get_access_token
from utils import run_r_script, evaluate_de_files

MODEL = "openai/gpt-oss-120b"
TOUT = 120
MAX_ITERS = 6

LOG_DIR = "logs_single_agent_de_main"
os.makedirs(LOG_DIR, exist_ok = True)


def log_event(tag: str, run_id: str, payload: Dict[str, Any]) -> None:

    log_file = os.path.join(LOG_DIR, f"single_agent_{run_id}.jsonl")

    record = {
        "timestamp": time.time(),
        "run_id": run_id,
        "tag": tag,
        "payload": payload,
    }

    with open(log_file, "a", encoding = "utf-8") as f:
        f.write(json.dumps(record, ensure_ascii = False) + "\n")

class AgentMessage(TypedDict):
    role: Literal["system", "user", "assistant"]
    name: Optional[str]
    content: str

class SingleAgentState(TypedDict):
    messages: List[AgentMessage]
    code: str
    execution_result: Dict[str, Any]
    r_invocations: List[Dict[str, Any]]
    iteration: int
    llm_calls: int
    tool_calls: int
    successful_tool_calls: int
    last_action: str
    final_summary: str
    system_prompt: str
    expr_path: str
    pred_path: str
    run_id: str
    stopped_due_to_max_iters: bool


access_token = get_access_token()
client = OpenAI(
    api_key = access_token,
    base_url = "https://inference-api.alcf.anl.gov/resource_server/sophia/vllm/v1",
)

AGENT_SYSTEM_PROMPT_TEMPLATE = """
You are a single-agent system for differential expression analysis on Agilent microarrays (GSE24866).

INPUT DATA:
- The gene expression file is located at: "{expr_path}" in the current working directory.
- It is a CSV with:
    - Column 1: 'Gene' (gene identifiers).
    - Other Columns: numeric log-expression values for samples.

OUTPUT REQUIREMENT:
- Your R script MUST write a CSV file named "{pred_path}" in the current directory.
- The output CSV must have exactly two columns:
    1) Gene : gene names matching those in the input file
    2) DE   : an integer flag where 1 = predicted differentially expressed, 0 = predicted not DE

ANALYSIS REQUIREMENT (ONE-SAMPLE DE analysis):
- Treat each gene's sample values as replicates to test H0: mean gene expression = 0.
- Read the CSV
- extract a numeric matrix X with genes in rows and arrays in columns.
- perform data preprocess and transformation. e.g. background correction, within-array normalization, between-array normalization.
- fit suitable model and compute p-values
- adjust p-values for multiple testing at FDR = 0.05.

CONSTRAINTS:
- Do NOT compute FDP or Power inside R.
- Do NOT print any METRICS lines. Only produce the DE predictions CSV.
- The final R script must be self-contained and runnable once to produce "{pred_path}".

TOOL:
- You have ONE tool: Run-R-Script, which executes a full R script you provide as a string.

INTERACTION PROTOCOL (NO NOOP):
At EACH step you must respond with a SINGLE JSON object and NOTHING else.

1. To run an R script via Run-R-Script, respond with:
   {{"action": "run_r", "r_code": "<full self-contained R script here>"}}

2. When you are completely satisfied that the analysis succeeded and that the output CSV "{pred_path}" is correctly produced,
   respond with:
   {{"action": "finish", "summary": "<short natural language summary of the analysis and DE calls>"}}

You MUST choose ONLY 'run_r' or 'finish' as the action. Do NOT use any other action name.
You MUST follow this JSON protocol exactly. Do NOT write markdown, code fences, or extra text outside the JSON.
"""

def call_llm_single(state: SingleAgentState, user_prompt: str) -> str:

    system_prompt = state["system_prompt"]
    run_id = state["run_id"]

    log_event(
        "llm_request",
        run_id,
        {
            "role": "single_agent",
            "iteration": state["iteration"],
            "system_prompt": system_prompt[:2000],
            "user_prompt": user_prompt[:4000],
        }
    )

    try:
        resp = client.with_options(timeout = TOUT).chat.completions.create(
            model = MODEL,
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        state["llm_calls"] += 1

    except (APIConnectionError, APITimeoutError) as e:
        content = json.dumps({
            "action": "finish",
            "summary": f"LLM call failed with error: {e}"
        })

        log_event("llm_response", run_id, {"iteration": state["iteration"], "content": content[:4000]})
        return content

    if not resp.choices:
        content = json.dumps({
            "action": "finish",
            "summary": "LLM returned no choices; aborting."
        })

        log_event("llm_response", run_id, {"iteration": state["iteration"], "content": content[:4000]})
        return content

    content = resp.choices[0].message.content or ""

    log_event("llm_response", run_id, {"iteration": state["iteration"], "content": content[:4000]})
    return content

def agent_node(state: SingleAgentState) -> SingleAgentState:

    base_task = (
        f"Task: Perform a full DE analysis on the GSE24866 Agilent dataset from '{state['expr_path']}', "
        f"and write the DE prediction CSV to '{state['pred_path']}' with columns Gene and DE (1/0)."
    )

    iteration = state["iteration"]
    tool_calls = state["tool_calls"]
    exec_res = state["execution_result"]
    returncode = exec_res.get("returncode", None)

    if tool_calls == 0:
        user_prompt = (
            base_task
            + f"\n\nThis is iteration {iteration}. So far you have NOT run any R scripts (tool_calls = 0)."
              " You MUST now respond with action='run_r' and provide a complete, self-contained R script"
              f" that reads '{state['expr_path']}', performs a one-sample DE analysis as described"
              f" in the system instructions, and writes '{state['pred_path']}' with columns Gene and DE (1/0)."
              " You are NOT allowed to use any other action name."
        )
    else:
        if returncode is None or returncode != 0:
            user_prompt = (
                base_task
                + f"\n\nThis is iteration {iteration}. Your last R run FAILED (returncode = {returncode})."
                  " You MUST now respond with action='run_r' and provide a corrected, self-contained R script"
                  f" that fixes the error shown below and still writes '{state['pred_path']}'."
                  " You are NOT allowed to respond with action = 'finish' unless you have already verified"
                  f" that '{state['pred_path']}' is correctly produced.\n\n"
                  "Most recent execution result:\n"
                  f"STDOUT:\n{exec_res.get('stdout', '')[:2000]}\n"
                  f"STDERR:\n{exec_res.get('stderr', '')[:2000]}\n"
            )
        else:
            user_prompt = (
                base_task
                + f"\n\nThis is iteration {iteration}. Your last R run SUCCEEDED (returncode = {returncode})."
                  f" Check whether '{state['pred_path']}' was written correctly. If yes, respond with  = 'finish'"
                  " and provide a short summary of the analysis. If you want to refine the script instead,"
                  " respond with action='run_r' and a revised complete script."
                  " Do NOT use any other action name."
            )

    raw = call_llm_single(state, user_prompt)
    state["messages"].append({"role": "assistant", "name": "agent", "content": raw})
    state["iteration"] += 1

    run_id = state["run_id"]
    state["last_action"] = "finish"

    try:
        obj = json.loads(raw)

    except json.JSONDecodeError:

        log_event("agent_action_parse_error", run_id, {"iteration": state["iteration"], "raw": raw[:4000]})
        return state

    action = str(obj.get("action", "finish")).lower()

    if action == "run_r":
        r_code = obj.get("r_code", "")
        state["code"] = r_code
        state["last_action"] = "run_r"

        log_event(
            "agent_action",
            run_id,
            {
                "iteration": state["iteration"],
                "action": "run_r",
                "code_preview": r_code[:4000],
            },
        )

    elif action == "finish":
        summary = obj.get("summary", "")
        state["final_summary"] = summary
        state["last_action"] = "finish"

        log_event(
            "agent_action",
            run_id,
            {
                "iteration": state["iteration"],
                "action": "finish",
                "summary": summary[:4000],
            },
        )
    else:
        log_event(
            "agent_ilegal_action",
            run_id,
            {
                "iteration": state["iteration"],
                "raw_action": action,
                "raw": raw[:4000],
            },
        )
        state["last_action"] = "finish"

    return state


def runner_node(state: SingleAgentState) -> SingleAgentState:

    code = state.get("code", "").strip()
    run_id = state["run_id"]

    if not code:
        result = {
            "returncode": -1,
            "stdout": "",
            "stderr": "No R code to run.",
        }
        state["execution_result"] = result
        state["r_invocations"].append(result)

        log_event("r_run", run_id, {"code_present": False, "result": result})
        return state

    result = run_r_script(code)

    state["tool_calls"] += 1
    if result.get("returncode", 1) == 0:
        state["successful_tool_calls"] += 1

    state["execution_result"] = result
    state["r_invocations"].append(result)

    log_event(
        "r_run",
        run_id,
        {
            "code_preview": code[:4000],
            "returncode": result.get("returncode"),
            "stdout_preview": result.get("stdout", "")[:2000],
            "stderr_preview": result.get("stderr", "")[:2000],
        },
    )

    return state


def route_after_agent(state: SingleAgentState) -> str:

    if state["iteration"] >= MAX_ITERS:
        state["stopped_due_to_max_iters"] = True
        return END

    action = state.get("last_action", "finish").lower()

    if action == "run_r":
        return "runner"
    
    if action == "finish":
        return END
    
    return END


def build_graph():
    graph = StateGraph(SingleAgentState)

    graph.add_node("agent", agent_node)
    graph.add_node("runner", runner_node)

    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", route_after_agent)
    graph.add_edge("runner", "agent")

    return graph.compile()

def run_single_trial(
    expr_path: str = "GSE24866_logAB_gene_by_array.csv",
    pred_path: str = "GSE24866_DE_pred.csv",
    truth_path: str = "GSE24866_truth_gene_level_unambiguous.csv",
) -> Dict[str, Any]:

    run_id = str(uuid.uuid4())

    if os.path.exists(pred_path):
        os.remove(pred_path)

    system_prompt = AGENT_SYSTEM_PROMPT_TEMPLATE.format(
        expr_path = expr_path,
        pred_path = pred_path,
    )

    initial_state: SingleAgentState = {
        "messages": [],
        "code": "",
        "execution_result": {"returncode": None, "stdout": "", "stderr": ""},
        "r_invocations": [],
        "iteration": 0,
        "llm_calls": 0,
        "tool_calls": 0,
        "successful_tool_calls": 0,
        "last_action": "finish",
        "final_summary": "",
        "system_prompt": system_prompt,
        "expr_path": expr_path,
        "pred_path": pred_path,
        "run_id": run_id,
        "stopped_due_to_max_iters": False,
    }

    log_event(
        "run_start",
        run_id,
        {
            "expr_path": expr_path,
            "pred_path": pred_path,
            "truth_path": truth_path,
        },
    )

    app = build_graph()

    t0 = time.time()
    final_state = app.invoke(initial_state)
    t1 = time.time()

    fdp = None
    power = None
    success = 0

    stopped_max = final_state.get("stopped_due_to_max_iters", False)

    if (not stopped_max) and os.path.exists(pred_path):
        try:
            metrics = evaluate_de_files(pred_path, truth_path)
            fdp = metrics["FDP"]
            power = metrics["Power"]
            success = 1
            if power == 0:
                success = 0

        except Exception as e:

            log_event("evaluation_error", run_id, {"error": repr(e)})

    tool_calls = final_state["tool_calls"]
    succ_tool_calls = final_state["successful_tool_calls"]
    tool_call_success_rate = succ_tool_calls / tool_calls if tool_calls > 0 else 0.0

    summary = {
        "system": "single",
        "success": success,
        "fdp": fdp,
        "power": power,
        "tool_calls": tool_calls,
        "tool_call_success_rate": tool_call_success_rate,
        "llm_calls": final_state["llm_calls"],
        "runtime_sec": t1 - t0,
        "final_summary": final_state["final_summary"],
        "stopped_due_to_max_iters": stopped_max,
    }

    log_event("run_summary", run_id, summary)

    return summary