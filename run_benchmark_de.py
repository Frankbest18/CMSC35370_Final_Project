import json
from typing import List, Dict, Any

from oneshot_de import run_oneshot_trial
from single_agent_de import run_single_trial
from multi_agent_de import run_multi_trial, run_multi_trial_no_plan_review, run_multi_trial_no_code_review
from utils import summarize

EXPR_PATH = "GSE24866_gene_by_array.csv"
PRED_PATH = "GSE24866_DE_pred.csv"
TRUTH_PATH = "GSE24866_truth_gene_level_unambiguous.csv"


if __name__ == "__main__":

    N = 300

    oneshot_res: List[Dict[str, Any]] = []
    single_res: List[Dict[str, Any]] = []
    multi_res: List[Dict[str, Any]] = []
    multi_noplan_res: List[Dict[str, Any]] = []
    multi_nocode_res: List[Dict[str, Any]] = []
    
    print("Running one-shot tirals...")

    for i in range(N):

        r = run_oneshot_trial(EXPR_PATH, PRED_PATH, TRUTH_PATH)
        oneshot_res.append(r)

        print(
            f"[oneshot] {i+1}/{N}: sucess = {r['success']}, "
            f"fdp = {r['fdp']}, power = {r['power']}, tool_calls = {r['tool_calls']}"
        )

        if (i + 1) % 5 == 0:
            oneshot_summary = summarize(oneshot_res)

            print("\n--- One-shot summary ---")
            print(json.dumps(oneshot_summary, indent = 2))

            with open("results_oneshot_main.json", "w") as f:
                json.dump(oneshot_res, f, indent = 2)

    
    print("Running single-agent trials...")

    for i in range(N):

        r = run_single_trial(EXPR_PATH, PRED_PATH, TRUTH_PATH)
        single_res.append(r)

        print(
            f"[single] {i+1} / {N}: sucess = {r['success']}, "
            f"fdp={r['fdp']}, power = {r['power']}, tool_calls = {r['tool_calls']}"
        )

        if (i + 1) % 5 == 0:
            single_summary = summarize(single_res)

            print("\n--- Single-agent summary ---")
            print(json.dumps(single_summary, indent = 2))

            with open("results_single_main.json", "w") as f:
                json.dump(single_res, f, indent = 2)

    print("Running multi-agent trials...")

    for i in range(N):

        r = run_multi_trial(EXPR_PATH, PRED_PATH, TRUTH_PATH)
        multi_res.append(r)

        print(
            f"[multi] {i+1}/{N}: sucess = {r['success']}, "
            f"fdp={r['fdp']}, power = {r['power']}, tool_calls = {r['tool_calls']}"
        )

        if (i + 1) % 5 == 0:
            multi_summary = summarize(multi_res)

            print("\n--- Multi-agent summary ---")
            print(json.dumps(multi_summary, indent = 2))

            with open("results_multi_main.json", "w") as f:
                json.dump(multi_res, f, indent = 2)

    print("Running multi-agent without Plan Review trials...")

    for i in range(N):

        r = run_multi_trial_no_plan_review(EXPR_PATH, PRED_PATH, TRUTH_PATH)
        multi_noplan_res.append(r)

        print(
            f"[multi without Plan Review] {i+1}/{N}: sucess = {r['success']}, "
            f"fdp = {r['fdp']}, power = {r['power']}, tool_calls = {r['tool_calls']}"
        )

        if (i + 1) % 5 == 0:
            multi_noplan_summary = summarize(multi_noplan_res)

            print("\n--- Multi-agent without Plan Review summary ---")
            print(json.dumps(multi_noplan_summary, indent = 2))

            with open("results_multi_noplan_main.json", "w") as f:
                json.dump(multi_noplan_res, f, indent = 2)

    print("Running multi-agent without Code Review trials...")

    for i in range(N):

        r = run_multi_trial_no_code_review(EXPR_PATH, PRED_PATH, TRUTH_PATH)
        multi_nocode_res.append(r)

        print(
            f"[multi without Code Review] {i+1}/{N}: sucess = {r['success']}, "
            f"fdp = {r['fdp']}, power = {r['power']}, tool_calls = {r['tool_calls']}"
        )

        if (i + 1) % 5 == 0:
            multi_nocode_summary = summarize(multi_nocode_res)

            print("\n--- Multi-agent without Code Review summary ---")
            print(json.dumps(multi_nocode_summary, indent = 2))

            with open("results_multi_nocode_main.json", "w") as f:
                json.dump(multi_nocode_res, f, indent = 2)