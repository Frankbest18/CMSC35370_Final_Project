# Agentic LLM Systems for Differential Expression on GSE24866

This repository benchmarks following LLM-based systems for differential expression (DE) analysis on the Agilent spike-in microarray dataset **GSE24866**:

- **LLM-only (one-shot)**  
  A single call to an LLM that directly produces an R DE pipeline.
- **Single-agent ReACT**  
  One agent that iteratively plans, writes R code, executes, and debugs via a ReACT-style loop.
- **Multi-agent SPCE**  
  A Supervisor–Planner–Coder–Executor architecture built on LangGraph with explicit plan and code review.
- **SPCE (no Plan Review)**  
  Ablation variant that removes the Supervisor–Planner plan-review loop.
- **SPCE (no Code Review)**  
  Ablation variant that removes the Supervisor–Coder code-review/debug loop.

---

## Repository Structure

- `run_benchmark_de.py`  
  Main entry point. Runs all systems for `N` trials and logs per-run metrics plus periodic summaries.

- `oneshot_de.py`  
  Implements `run_oneshot_trial` for the one-shot LLM-only system.

- `single_agent_de.py`  
  Implements `run_single_trial` for the single-agent ReACT system.

- `multi_agent_de.py`  
  Implements:
  - `run_multi_trial` for the full SPCE system.  
  - `run_multi_trial_no_plan_review` for the  SPCE without plan review (NPR).
  - `run_multi_trial_no_code_review` for the  SPCE without code review (NCR).

- `utils.py`  

- `inference_auth_token.py`  
  Helper for acquiring an LLM access token.

- **Data files**:
  - `GSE24866_gene_by_array.csv` – expression matrix, genes × arrays.
  - `GSE24866_truth_gene_level_unambiguous.csv` – gene-level ground truth.

---

## Experiment Start

python run_benchmark_de.py
