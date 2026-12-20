"""
LangGraph State
Workflow: retrieve -> search_eval -> (rewrite_query -> retrieve)* -> generate
          -> answer_eval -> (generate in strict mode)* -> finalize
"""
import operator
from typing import TypedDict, List, Dict, Optional, Annotated
from langchain.schema import Document


class GraphState(TypedDict):
    # --- input ---
    question: str                         # the user's question (never changed)
    relevant_sources: Optional[List[Dict]]  # test mode only: expected pages (enables Recall)
    reference_answer: Optional[str]       # test mode only: expected answer (enables ROUGE)

    # --- retrieval ---
    search_query: str                     # what is sent to FAISS (rewritten on search retry)
    candidate_context: List[Document]     # chunks from the latest retrieval
    context: List[Document]               # best chunks so far (used for generation)
    sources: List[Dict]                   # citations for `context`
    search_scores: Dict                   # metrics of `context`
    search_attempts: int                  # retrievals done (1 = no retry)
    search_passed: bool

    # --- generation ---
    answer: str
    answer_scores: Dict
    answer_attempts: int                  # generations done (1 = no retry)
    answer_passed: bool
    strict_mode: bool                     # True on answer retry: stricter source-only prompt
    feedback: str                         # why the previous answer failed (used in strict mode)

    # --- scores of EVERY attempt (first vs final shows what retries changed) ---
    search_history: Annotated[List[Dict], operator.add]
    answer_history: Annotated[List[Dict], operator.add]

    # --- log of what happened, appended by every node ---
    trace: Annotated[List[str], operator.add]
