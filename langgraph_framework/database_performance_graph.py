# =============================================================================
# Database Performance Advisor (DB2) -- A LangGraph Learning Project
# =============================================================================
#
# WHAT THIS DOES:
# A user supplies a slow-query description, SQL, or execution details
# (e.g. an EXPLAIN / db2exfmt snippet, elapsed time, row counts). The system
# runs 3 DB2 specialist analyses in PARALLEL (query structure, index strategy,
# database load), then a decision node classifies the issue and routes to
# either a QUICK optimization plan or a DEEP performance investigation.
#
# LANGGRAPH CONCEPTS COVERED:
# 1. State Management (Pydantic) -- the query details flow through the graph
# 2. Nodes -- each function does one job (analyze structure, indexes, load)
# 3. Parallel Execution -- 3 specialist nodes run at the same time
# 4. Fan-in -- waiting for all 3 analyses before classifying the issue
# 5. Conditional Edges -- routing on performance_complexity
# 6. Graph Compilation -- turning the graph definition into a runnable app
#
# GRAPH STRUCTURE:
#
#   START
#     |
#     +---> analyze_query_structure --+
#     |                               |
#     +---> analyze_index_strategy ---+---> classify_performance_issue
#     |                               |         |
#     +---> analyze_database_load ----+    (conditional: performance_complexity)
#                                        /                  \
#                               straightforward?            deep?
#                                     |                        |
#                         quick_optimization_plan   deep_performance_investigation
#                                     |                        |
#                                    END                      END
#
# HOW TO RUN:
#   python database_performance_graph.py
#
# DEPENDENCIES (same as requirements.txt):
#   langgraph, langchain-openai, python-dotenv, pydantic
#
# =============================================================================

import sys
import operator
import json
from typing import Annotated

from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()


class DatabasePerformanceState(BaseModel):
    query_details: str = ""
    query_structure_analysis: str = ""
    index_strategy_analysis: str = ""
    database_load_analysis: str = ""
    performance_complexity: str = ""      # "straightforward" or "deep"
    complexity_reason: str = ""
    final_plan: str = ""
    messages: Annotated[list, operator.add] = []


llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.2)


def analyze_query_structure(state: DatabasePerformanceState) -> dict:
    response = llm.invoke(
        f"You are an IBM DB2 SQL tuning specialist. "
        f"A user reports this slow query / execution details:\n\n{state.query_details}\n\n"
        f"Review the query STRUCTURE only: joins (type, order, missing join predicates), "
        f"filters (sargable vs non-sargable predicates, functions on columns, implicit casts), "
        f"aggregations (GROUP BY, DISTINCT, sorts), subqueries (correlated vs uncorrelated, "
        f"EXISTS vs IN), and result volume (SELECT *, missing FETCH FIRST n ROWS ONLY). "
        f"List the top 3 problems found, each with a one-line DB2-specific fix. "
        f"Keep it under 8 sentences."
    )
    return {
        "query_structure_analysis": response.content,
        "messages": ["[analyze_query_structure] Done"]
    }


def analyze_index_strategy(state: DatabasePerformanceState) -> dict:
    response = llm.invoke(
        f"You are an IBM DB2 indexing specialist. "
        f"A user reports this slow query / execution details:\n\n{state.query_details}\n\n"
        f"Review the INDEX strategy only: identify useful indexes, missing indexes "
        f"(suggest exact CREATE INDEX statements with column order), redundant or "
        f"overlapping indexes, and poorly targeted ones (low cardinality, wrong column order). "
        f"Consider DB2 features such as INCLUDE columns on unique indexes, clustering indexes, "
        f"index-only access, and stale statistics (RUNSTATS). Mention db2advis (Design Advisor) "
        f"if useful. Keep it under 8 sentences."
    )
    return {
        "index_strategy_analysis": response.content,
        "messages": ["[analyze_index_strategy] Done"]
    }


def analyze_database_load(state: DatabasePerformanceState) -> dict:
    response = llm.invoke(
        f"You are an IBM DB2 database performance and workload specialist. "
        f"A user reports this slow query / execution details:\n\n{state.query_details}\n\n"
        f"Review DATABASE LOAD conditions only: locks (lock waits, lock escalation, "
        f"LOCKLIST/MAXLOCKS, isolation level UR/CS/RS/RR), concurrency, memory "
        f"(buffer pool hit ratio, SORTHEAP, sort overflows), I/O (table scans, tablespace "
        f"containers, prefetch), and workload conditions (batch jobs, peak hours). "
        f"Name the DB2 monitoring tools to confirm each risk (e.g. MON_GET_* table functions, "
        f"db2pd, db2top). Keep it under 8 sentences."
    )
    return {
        "database_load_analysis": response.content,
        "messages": ["[analyze_database_load] Done"]
    }


def classify_performance_issue(state: DatabasePerformanceState) -> dict:
    response = llm.invoke(
        f"You are a DB2 performance decision system. The user reported:\n\n{state.query_details}\n\n"
        f"Here are three specialist analyses:\n\n"
        f"QUERY STRUCTURE:\n{state.query_structure_analysis}\n\n"
        f"INDEX STRATEGY:\n{state.index_strategy_analysis}\n\n"
        f"DATABASE LOAD:\n{state.database_load_analysis}\n\n"
        f"Decide: is the optimization STRAIGHTFORWARD (clear fix such as rewriting a predicate, "
        f"adding an index, or running RUNSTATS) or does it need DEEP investigation (locking or "
        f"concurrency problems, memory/I-O pressure, unclear root cause, or several interacting causes)?\n\n"
        f"Reply STRICTLY in this JSON format (no other text):\n"
        f'{{"performance_complexity": "straightforward" or "deep", "reason": "one sentence explanation"}}'
    )
    try:
        text = response.content.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
        result = json.loads(text)
        complexity = result["performance_complexity"].strip().lower()
        reason = result["reason"]
        if complexity not in ("straightforward", "deep"):
            raise ValueError(complexity)
    except (json.JSONDecodeError, KeyError, ValueError, AttributeError):
        complexity = "deep"
        reason = "Could not parse decision, defaulting to deep investigation to be safe."

    return {
        "performance_complexity": complexity,
        "complexity_reason": reason,
        "messages": [f"[classify_performance_issue] performance_complexity={complexity}"]
    }


def quick_optimization_plan(state: DatabasePerformanceState) -> dict:
    response = llm.invoke(
        f"You are a DB2 performance tuning expert. The user reported:\n\n{state.query_details}\n\n"
        f"Decision: straightforward fix. Reason: {state.complexity_reason}\n\n"
        f"Based on these specialist analyses, create a SHORT optimization plan:\n\n"
        f"QUERY STRUCTURE: {state.query_structure_analysis}\n"
        f"INDEX STRATEGY: {state.index_strategy_analysis}\n"
        f"DATABASE LOAD: {state.database_load_analysis}\n\n"
        f"Format it as a numbered list of 3-5 concrete steps, most impactful first. "
        f"Include ready-to-run DB2 statements where relevant (rewritten SQL, CREATE INDEX, "
        f"RUNSTATS ON TABLE ... WITH DISTRIBUTION AND DETAILED INDEXES ALL). "
        f"End with how to verify the improvement (db2exfmt / EXPLAIN before vs after)."
    )
    return {
        "final_plan": f"QUICK OPTIMIZATION PLAN (DB2)\n{'='*45}\n{response.content}",
        "messages": ["[quick_optimization_plan] Generated quick plan"]
    }


def deep_performance_investigation(state: DatabasePerformanceState) -> dict:
    response = llm.invoke(
        f"You are a senior DB2 performance engineer. The user reported:\n\n{state.query_details}\n\n"
        f"Decision: deep investigation needed. Reason: {state.complexity_reason}\n\n"
        f"Based on these specialist analyses, create a DEEP investigation plan:\n\n"
        f"QUERY STRUCTURE: {state.query_structure_analysis}\n"
        f"INDEX STRATEGY: {state.index_strategy_analysis}\n"
        f"DATABASE LOAD: {state.database_load_analysis}\n\n"
        f"Structure it in 4 phases: "
        f"1) Collect evidence (EXPLAIN / db2exfmt, MON_GET_* functions, db2pd, snapshot timing), "
        f"2) Diagnose (rank likely root causes), "
        f"3) Fix (SQL, index, configuration and workload changes, with DB2 statements), "
        f"4) Validate and monitor (before/after metrics, what to keep watching). "
        f"Give clear steps for each phase."
    )
    return {
        "final_plan": f"DEEP PERFORMANCE INVESTIGATION (DB2)\n{'='*45}\n{response.content}",
        "messages": ["[deep_performance_investigation] Generated deep investigation"]
    }


def route_after_classification(state: DatabasePerformanceState) -> str:
    if state.performance_complexity == "deep":
        return "deep"
    else:
        return "straightforward"


graph = StateGraph(DatabasePerformanceState)

graph.add_node("analyze_query_structure", analyze_query_structure)
graph.add_node("analyze_index_strategy", analyze_index_strategy)
graph.add_node("analyze_database_load", analyze_database_load)
graph.add_node("classify_performance_issue", classify_performance_issue)
graph.add_node("quick_optimization_plan", quick_optimization_plan)
graph.add_node("deep_performance_investigation", deep_performance_investigation)

graph.add_edge(START, "analyze_query_structure")
graph.add_edge(START, "analyze_index_strategy")
graph.add_edge(START, "analyze_database_load")

graph.add_edge("analyze_query_structure", "classify_performance_issue")
graph.add_edge("analyze_index_strategy", "classify_performance_issue")
graph.add_edge("analyze_database_load", "classify_performance_issue")

graph.add_conditional_edges(
    "classify_performance_issue",
    route_after_classification,
    {
        "straightforward": "quick_optimization_plan",
        "deep": "deep_performance_investigation",
    }
)

graph.add_edge("quick_optimization_plan", END)
graph.add_edge("deep_performance_investigation", END)

app = graph.compile()


def run_performance_check(query_details: str):
    print("=" * 55)
    print("  DB2 DATABASE PERFORMANCE ADVISOR")
    print(f"  You said: \"{query_details[:100]}{'...' if len(query_details) > 100 else ''}\"")
    print("=" * 55)

    result = app.invoke({
        "query_details": query_details,
        "messages": [],
    })

    print("\n" + "=" * 55)
    print(f"  CLASSIFICATION: {result['performance_complexity'].upper()}")
    print(f"  Reason: {result['complexity_reason']}")
    print("=" * 55)
    print(f"\n{result['final_plan']}")

    print("\n" + "-" * 55)
    print("  MESSAGE LOG")
    print("-" * 55)
    for msg in result["messages"]:
        print(f"  {msg}")

    return result


if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  DB2 DATABASE PERFORMANCE ADVISOR")
    print("=" * 55)
    print("\n  Paste a slow query, SQL, or execution details")
    print("  (end with an empty line). Type 'quit' to exit.\n")

    while True:
        print("  Describe the slow query > ")
        lines = []
        while True:
            line = input()
            if line.strip().lower() in ("quit", "exit", "q") and not lines:
                print("\n  Goodbye!\n")
                sys.exit(0)
            if not line.strip():
                break
            lines.append(line)

        query_details = "\n".join(lines).strip()
        if not query_details:
            continue

        run_performance_check(query_details)
        print("\n")
