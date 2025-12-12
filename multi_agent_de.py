import os
import json
import time
import re
from typing import TypedDict, List, Optional, Literal, Dict, Any
import uuid

from openai import OpenAI, APIConnectionError, APITimeoutError
from langgraph.graph import StateGraph, END

from inference_auth_token import get_access_token
from utils import run_r_script, evaluate_de_files

MODEL = "openai/gpt-oss-120b"
TOUT = 120

MAX_PLAN_ROUNDS = 2
MAX_CODE_ROUNDS = 6
MAX_DEBUG_CYCLES = 6

BASE_LOG_DIR = "logs_multi_agent_de_main"
NO_PLAN_LOG_DIR = "logs_multi_agent_no_plan_review_de_main"
NO_CODE_REVIEW_LOG_DIR = "logs_multi_agent_no_code_review_de_main"

os.makedirs(BASE_LOG_DIR, exist_ok = True)

NO_PLAN_RUN_IDS: set[str] = set()
NO_CODE_REVIEW_RUN_IDS: set[str] = set()


def log_event(tag: str, run_id: str, payload: Dict[str, Any]) -> None:

    if run_id in NO_PLAN_RUN_IDS:
        log_dir = NO_PLAN_LOG_DIR
        prefix = "multi_agent_no_plan_review"

    elif run_id in NO_CODE_REVIEW_RUN_IDS:
        log_dir = NO_CODE_REVIEW_LOG_DIR
        prefix = "multi_agent_no_code_review"

    else:
        log_dir = BASE_LOG_DIR
        prefix = "multi_agent"

    os.makedirs(log_dir, exist_ok = True)

    log_file = os.path.join(log_dir, f"{prefix}_{run_id}.jsonl")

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

class AgentState(TypedDict):
    messages: List[AgentMessage]
    plan: str
    code: str
    execution_result: Dict[str, Any]
    plan_round: int
    code_round: int
    debug_cycle: int
    llm_calls: int
    tool_calls: int
    successful_tool_calls: int
    expr_path: str
    pred_path: str
    run_id: str
    last_supervisor_decision: str
    stopped_due_to_debug_limits: bool


access_token = get_access_token()

client = OpenAI(
    api_key = access_token,
    base_url = "https://inference-api.alcf.anl.gov/resource_server/sophia/vllm/v1",
)

def call_llm(role_name: str, system_prompt: str, user_prompt: str, state: AgentState) -> str:

    run_id = state["run_id"]

    log_event(
        "llm_request",
        run_id,
        {
            "role": role_name,
            "system_prompt": system_prompt[:2000],
            "user_prompt": user_prompt[:4000],
            "plan_round": state["plan_round"],
            "code_round": state["code_round"],
            "debug_cycle": state["debug_cycle"],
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
        state["llm_calls"] += 1

    except (APIConnectionError, APITimeoutError) as e:
        content = f"[{role_name}] LLM call failed: {e}"

        log_event("llm_response", run_id, {"role": role_name, "content": content[:4000]})
        return content

    if not resp.choices:
        content = f"[{role_name}] No chooce returned."

        log_event("llm_response", run_id, {"role": role_name, "content": content[:4000]})
        return content

    content = resp.choices[0].message.content or ""

    log_event("llm_response", run_id, {"role": role_name, "content": content[:4000]})
    return content

def planner_node(state: AgentState) -> AgentState:

    expr_path = state["expr_path"]
    pred_path = state["pred_path"]

    system_prompt = (
        "You are the Planner for a one-sample differential expression (DE) analysis on an Agilent microarray "
        "expression matrix. You design a CONCEPTUAL step-by-step plan that another agent will "
        "implement in R.\n\n"
        f"INPUT: CSV '{expr_path}' with first column 'Gene' (gene IDs) and remaining columns numeric "
        "log-expression values (samples in columns, genes in rows).\n"
        f"OUTPUT: CSV '{pred_path}' with exactly two columns: 'Gene' and 'DE' (1 if called DE, 0 otherwise).\n\n"
        "CONSTRAINTS:\n"
        "- Do NOT mention working directories, file-system paths, or placeholder paths (like '/path/to/...').\n"
        "- Do NOT write any R code or pseudo-code; only describe steps in natural language.\n"
        "- Do NOT compute FDP or Power; those are handled elsewhere.\n"
        "- The log-expression values are already on a log-ratio scale where 0 represents 'no differential expression'.\n"
        "- Do NOT include per-gene centering or shifting (e.g., subtracting each gene's mean or median across samples),\n"
        "  because that changes the null value and destroys DE signal; any transformation must preserve the reference point 0.\n"
    )

    task = (
        "Produce 6-12 numbered steps that:\n"
        "- Treat each gene's sample values as replicates to test H0: mean gene expression = 0"
        "- read the CSV with the schema above and perform basic sanity checks,\n"
        "- perform data transformation and preprocessing. e.g. background correction, within-array normalization, between-array normalization."
        "- fit suitable model on the data and compute p-values"
        "- adjust p-values for multiple testing at FDR 0.05,\n"
        "- convert adjusted p-values into DE calls (1/0) for every gene,\n"
        f"- and save the final table with columns Gene and DE to '{pred_path}'.\n"
        "Keep each step compact and high-level, and avoid implementation details."
    )

    plan = call_llm("planner", system_prompt, task, state)
    state["plan"] = plan
    state["messages"].append({"role": "assistant", "name": "planner", "content": plan})

    log_event("planner_plan", state["run_id"], {"plan": plan[:4000]})
    return state


def supervisor_review_plan_node(state: AgentState) -> AgentState:

    system_prompt = (
        "You are the Supervisor reviewing a one-sample DE analysis PLAN (text only).\n\n"
        "Your job is to decide if the plan is:\n"
        "- treating each gene's sample values as replicates to test H0: mean gene expression = 0,\n"
        "- consistent with the input schema (Gene column + numeric sample columns),\n"
        "- consistent with the required output (CSV with columns Gene and DE),\n"
        "- includes all key phases: read data, basic checks, transformation (e.g. background correction, within-array normalization, between-array normalization), model, p-value adjustment, DE calls, write CSV,\n"
        "- and does NOT contain implementation details like R code, function calls, or file-system paths.\n"
        "- and does NOT include per-gene centering or shifting that would move the null value away from 0.\n\n"
        "If the plan is acceptable, reply starting with 'APPROVE:' followed by a brief reason.\n"
        "If changes are needed, reply starting with 'REVISE:' followed by 2-6 concise bullet points on what to fix.\n"
        "Treat any inclusion of code snippets, placeholder paths (e.g. '/path/to/...'), or per-gene centering "
        "(e.g., subtracting each gene's mean/median across samples) as grounds for REVISE."
    )

    user_prompt = (
        "Here is the Planner's current plan:\n\n"
        f"{state['plan']}\n\n"
        "Decide whether to APPROVE or REVISE it according to the criteria above."
    )

    review = call_llm("supervisor_plan", system_prompt, user_prompt, state)
    state["messages"].append({"role": "assistant", "name": "supervisor_plan_review", "content": review})
    state["plan_round"] += 1

    log_event("supervisor_plan_review", state["run_id"], {"review": review[:4000], "plan_round": state["plan_round"]})

    if "REVISE" in review.upper() and state["plan_round"] < MAX_PLAN_ROUNDS:
        return planner_node(state)
    
    return state


def coder_node(state: AgentState) -> AgentState:

    expr_path = state["expr_path"]
    pred_path = state["pred_path"]

    system_prompt = (
        "You are the Coder, an expert R engineer for microarray DE analysis.\n"
        "Turn the Planner's conceptual plan into a single self-contained R script.\n\n"
        f"HARD CONSTRAINTS:\n"
        f"- Input: read the CSV at '{expr_path}' (first column 'Gene', remaining columns numeric expression values).\n"
        f"- Output: write a CSV to '{pred_path}' with EXACTLY two columns: 'Gene' and 'DE' (integers 0 or 1).\n"
        "- Do NOT change the working directory (no setwd, no path manipulation); always use the literal paths above.\n"
        "- Do NOT invent placeholder paths like '/path/to/...'.\n"
        "- Do NOT compute FDP or Power in R.\n"
        "- The numeric values are already on a scale where 0 is the null; do NOT subtract gene-wise means/medians or "
        "  otherwise recentre each gene around 0. Basic NA-handling is allowed, but the mean relative to 0 must be preserved.\n"
        "- The output must be ONLY raw R code (no comments about the plan, no markdown, no prose)."
    )

    plan_texts = [m["content"] for m in state["messages"] if m.get("name") == "planner"]
    planner_plan = plan_texts[-1] if plan_texts else state["plan"]

    sup_plan_reviews = [m["content"] for m in state["messages"] if m.get("name") == "supervisor_plan_review"]
    sup_code_reviews = [m["content"] for m in state["messages"] if m.get("name") == "supervisor_code_review"]

    user_prompt = (
        "[Planner Plan]\n"
        f"{planner_plan}\n\n"
        "[Recent Supervisor Feedback on Plan]\n"
        f"{chr(10).join(sup_plan_reviews[-2:])}\n\n"
        "[Recent Supervisor Feedback on Code]\n"
        f"{chr(10).join(sup_code_reviews[-2:])}\n\n"
        "Write the full R script that follows the plan and respects ALL hard constraints. "
        "Do not include any explanation text, comments about this conversation, or markdown fences."
    )

    raw = call_llm("coder", system_prompt, user_prompt, state)
    m = re.search(r"```(?:r|R)?\s*(.*?)```", raw, flags = re.DOTALL)
    code = m.group(1).strip() if m else raw.strip()

    state["code"] = code
    state["messages"].append({"role": "assistant", "name": "coder", "content": raw})
    state["code_round"] += 1

    log_event(
        "coder_code",
        state["run_id"],
        {
            "code_round": state["code_round"],
            "raw_preview": raw[:2000],
            "code_preview": code[:2000],
        },
    )

    return state


def executor_node(state: AgentState) -> AgentState:

    code = state.get("code", "").strip()
    run_id = state["run_id"]

    if not code:
        result = {"returncode": -1, "stdout": "", "stderr": "No R code to run."}
        state["execution_result"] = result

        log_event(
            "executor_result",
            run_id,
            {"code_present": False, "result": result},
        )
        return state

    result = run_r_script(code)

    state["tool_calls"] += 1
    if result.get("returncode", 1) == 0:
        state["successful_tool_calls"] += 1

    state["execution_result"] = result

    log_event(
        "executor_result",
        run_id,
        {
            "returncode": result.get("returncode"),
            "stdout_preview": result.get("stdout", "")[:2000],
            "stderr_preview": result.get("stderr", "")[:2000],
        },
    )
    return state


def supervisor_code_review_node(state: AgentState) -> AgentState:
    expr_path = state["expr_path"]
    pred_path = state["pred_path"]
    exec_res = state.get("execution_result", {})
    run_id = state["run_id"]

    plan_texts = [m["content"] for m in state["messages"] if m.get("name") == "planner"]
    planner_plan = plan_texts[-1] if plan_texts else state["plan"]

    code_preview = state.get("code", "")[:4000]
    stdout_preview = exec_res.get("stdout", "")[:2000]
    stderr_preview = exec_res.get("stderr", "")[:2000]

    system_prompt = (
        "You are the Supervisor for the DE analysis implementation.\n\n"
        "Your job is to decide whether the CURRENT R SCRIPT is acceptable.\n\n"
        "CHECK:\n"
        f"- Reads '{expr_path}' with first column 'Gene' and remaining columns numeric.\n"
        f"- Fits a DE model consistent with the Planner's plan and performs FDR 0.05 adjustment.\n"
        f"- Writes '{pred_path}' with exactly two columns: Gene and DE, with DE in {{0,1}} only.\n"
        "- Does NOT compute FDP or Power.\n"
        "- Does NOT change the working directory and does NOT use fake paths like '/path/to/...'.\n"
        "- Does not crash at runtime (return code 0 and no fatal errors).\n\n"
        "DECISION:\n"
        "- If ALL checks pass, reply starting with 'FINISH:' and give a one-sentence summary.\n"
        "- Otherwise, reply starting with 'REVISE:' and list 2-6 concise bullet points on what must be fixed "
        "(focus on schema, model, p-value logic, DE output, file paths, and runtime errors)."
    )

    user_prompt = f"""
    [Planner Plan]
    {planner_plan}

    [Current R code] (truncated)
    {code_preview}

    [Execution result]
    Return code: {exec_res.get("returncode")}
    STDOUT:
    {stdout_preview}
    STDERR:
    {stderr_preview}

    Decide FINISH or REVISE according to the criteria in your instructions.
    """

    review = call_llm("supervisor_code", system_prompt, user_prompt, state)
    state["messages"].append({"role": "assistant", "name": "supervisor_code_review", "content": review})

    decision = "FINISH" if review.strip().upper().startswith("FINISH") else "REVISE"
    state["last_supervisor_decision"] = decision

    log_event(
        "supervisor_code_review",
        run_id,
        {
            "review": review[:4000],
            "decision": decision,
            "code_round": state["code_round"],
            "debug_cycle": state["debug_cycle"],
        },
    )

    if (decision == "REVISE" and state["code_round"] < MAX_CODE_ROUNDS and state["debug_cycle"] < MAX_DEBUG_CYCLES):
        state["debug_cycle"] += 1

    return state


def route_after_supervisor(state: AgentState) -> str:

    decision = state.get("last_supervisor_decision", "").upper()

    if decision.startswith("FINISH"):
        return END

    if decision.startswith("REVISE"):
        if state["code_round"] < MAX_CODE_ROUNDS and state["debug_cycle"] <= MAX_DEBUG_CYCLES:
            return "coder"
        
        state["stopped_due_to_debug_limits"] = True
        return END

    return END

def route_after_executor_no_code_review(state: AgentState) -> str:

    exec_res = state.get("execution_result", {})
    rc = exec_res.get("returncode", None)

    if rc == 0:
        return END

    if state["code_round"] < MAX_CODE_ROUNDS and state["debug_cycle"] < MAX_DEBUG_CYCLES:
        state["debug_cycle"] += 1
        return "coder"

    state["stopped_due_to_debug_limits"] = True
    return END


def build_graph():

    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("supervisor_plan_review", supervisor_review_plan_node)
    graph.add_node("coder", coder_node)
    graph.add_node("executor", executor_node)
    graph.add_node("supervisor_code_review", supervisor_code_review_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "supervisor_plan_review")
    graph.add_edge("supervisor_plan_review", "coder")
    graph.add_edge("coder", "executor")
    graph.add_edge("executor", "supervisor_code_review")
    graph.add_conditional_edges("supervisor_code_review", route_after_supervisor)

    return graph.compile()

def build_graph_no_plan_review():

    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("coder", coder_node)
    graph.add_node("executor", executor_node)
    graph.add_node("supervisor_code_review", supervisor_code_review_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "coder")
    graph.add_edge("coder", "executor")
    graph.add_edge("executor", "supervisor_code_review")
    graph.add_conditional_edges("supervisor_code_review", route_after_supervisor)

    return graph.compile()

def build_graph_no_code_review():

    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("supervisor_plan_review", supervisor_review_plan_node)
    graph.add_node("coder", coder_node)
    graph.add_node("executor", executor_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "supervisor_plan_review")
    graph.add_edge("supervisor_plan_review", "coder")
    graph.add_edge("coder", "executor")
    graph.add_conditional_edges("executor", route_after_executor_no_code_review)

    return graph.compile()

def run_multi_trial(
    expr_path: str = "GSE24866_logAB_gene_by_array.csv",
    pred_path: str = "GSE24866_DE_pred.csv",
    truth_path: str = "GSE24866_truth_gene_level_unambiguous.csv",
) -> Dict[str, Any]:
    
    run_id = str(uuid.uuid4())

    if os.path.exists(pred_path):
        os.remove(pred_path)

    initial_state: AgentState = {
        "messages": [],
        "plan": "",
        "code": "",
        "execution_result": {"returncode": None, "stdout": "", "stderr": ""},
        "plan_round": 0,
        "code_round": 0,
        "debug_cycle": 0,
        "llm_calls": 0,
        "tool_calls": 0,
        "successful_tool_calls": 0,
        "expr_path": expr_path,
        "pred_path": pred_path,
        "run_id": run_id,
        "last_supervisor_decision": "",
        "stopped_due_to_debug_limits": False,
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

    stopped_debug = final_state.get("stopped_due_to_debug_limits", False)

    if not stopped_debug and os.path.exists(pred_path):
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
        "system": "multi",
        "success": success,
        "fdp": fdp,
        "power": power,
        "tool_calls": tool_calls,
        "tool_call_success_rate": tool_call_success_rate,
        "llm_calls": final_state["llm_calls"],
        "runtime_sec": t1 - t0,
        "plan_round": final_state["plan_round"],
        "code_round": final_state["code_round"],
        "debug_cycle": final_state["debug_cycle"],
        "stopped_due_to_debug_limits": stopped_debug,
    }

    log_event("run_summary", run_id, summary)

    return summary

def run_multi_trial_no_plan_review(
    expr_path: str = "GSE24866_logAB_gene_by_array.csv",
    pred_path: str = "GSE24866_DE_pred.csv",
    truth_path: str = "GSE24866_truth_gene_level_unambiguous.csv",
) -> Dict[str, Any]:
    
    run_id = str(uuid.uuid4())

    NO_PLAN_RUN_IDS.add(run_id)

    if os.path.exists(pred_path):
        os.remove(pred_path)

    initial_state: AgentState = {
        "messages": [],
        "plan": "",
        "code": "",
        "execution_result": {"returncode": None, "stdout": "", "stderr": ""},
        "plan_round": 0,               # will stay 0 because we don't use plan review here
        "code_round": 0,
        "debug_cycle": 0,
        "llm_calls": 0,
        "tool_calls": 0,
        "successful_tool_calls": 0,
        "expr_path": expr_path,
        "pred_path": pred_path,
        "run_id": run_id,
        "last_supervisor_decision": "",
        "stopped_due_to_debug_limits": False,
    }

    log_event(
        "run_start_no_plan_review",
        run_id,
        {
            "expr_path": expr_path,
            "pred_path": pred_path,
            "truth_path": truth_path,
        },
    )

    app = build_graph_no_plan_review()

    t0 = time.time()
    final_state = app.invoke(initial_state)
    t1 = time.time()

    fdp = None
    power = None
    success = 0

    stopped_debug = final_state.get("stopped_due_to_debug_limits", False)

    if not stopped_debug and os.path.exists(pred_path):
        try:
            metrics = evaluate_de_files(pred_path, truth_path)
            fdp = metrics["FDP"]
            power = metrics["Power"]
            success = 1
            if power == 0:
                success = 0

        except Exception as e:

            log_event("evaluation_error_no_plan_review", run_id, {"error": repr(e)})

    tool_calls = final_state["tool_calls"]
    succ_tool_calls = final_state["successful_tool_calls"]
    tool_call_success_rate = succ_tool_calls / tool_calls if tool_calls > 0 else 0.0

    summary = {
        "system": "multi_no_plan_review",
        "success": success,
        "fdp": fdp,
        "power": power,
        "tool_calls": tool_calls,
        "tool_call_success_rate": tool_call_success_rate,
        "llm_calls": final_state["llm_calls"],
        "runtime_sec": t1 - t0,
        "plan_round": final_state["plan_round"],
        "code_round": final_state["code_round"],
        "debug_cycle": final_state["debug_cycle"],
        "stopped_due_to_debug_limits": stopped_debug,
    }

    log_event("run_summary_no_plan_review", run_id, summary)

    return summary

def run_multi_trial_no_code_review(
    expr_path: str = "GSE24866_logAB_gene_by_array.csv",
    pred_path: str = "GSE24866_DE_pred.csv",
    truth_path: str = "GSE24866_truth_gene_level_unambiguous.csv",
) -> Dict[str, Any]:
    
    run_id = str(uuid.uuid4())

    NO_CODE_REVIEW_RUN_IDS.add(run_id)

    if os.path.exists(pred_path):
        os.remove(pred_path)

    initial_state: AgentState = {
        "messages": [],
        "plan": "",
        "code": "",
        "execution_result": {"returncode": None, "stdout": "", "stderr": ""},
        "plan_round": 0,
        "code_round": 0,
        "debug_cycle": 0,
        "llm_calls": 0,
        "tool_calls": 0,
        "successful_tool_calls": 0,
        "expr_path": expr_path,
        "pred_path": pred_path,
        "run_id": run_id,
        "last_supervisor_decision": "",
        "stopped_due_to_debug_limits": False,
    }

    log_event(
        "run_start_no_code_review",
        run_id,
        {
            "expr_path": expr_path,
            "pred_path": pred_path,
            "truth_path": truth_path,
        },
    )

    app = build_graph_no_code_review()

    t0 = time.time()
    final_state = app.invoke(initial_state)
    t1 = time.time()

    fdp = None
    power = None
    success = 0

    stopped_debug = final_state.get("stopped_due_to_debug_limits", False)

    if not stopped_debug and os.path.exists(pred_path):
        try:
            metrics = evaluate_de_files(pred_path, truth_path)
            fdp = metrics["FDP"]
            power = metrics["Power"]
            success = 1
            if power == 0:
                success = 0

        except Exception as e:

            log_event("evaluation_error_no_code_review", run_id, {"error": repr(e)})

    tool_calls = final_state["tool_calls"]
    succ_tool_calls = final_state["successful_tool_calls"]
    tool_call_success_rate = succ_tool_calls / tool_calls if tool_calls > 0 else 0.0

    summary = {
        "system": "multi_no_code_review",
        "success": success,
        "fdp": fdp,
        "power": power,
        "tool_calls": tool_calls,
        "tool_call_success_rate": tool_call_success_rate,
        "llm_calls": final_state["llm_calls"],
        "runtime_sec": t1 - t0,
        "plan_round": final_state["plan_round"],
        "code_round": final_state["code_round"],
        "debug_cycle": final_state["debug_cycle"],
        "stopped_due_to_debug_limits": stopped_debug,
    }

    log_event("run_summary_no_code_review", run_id, summary)

    return summary