"""
Import-Export Trade Policy RAG Agent (LangGraph)

    question
       │
       ▼
    retrieve ──► search_eval ──(fail, retries left)──► rewrite_query ──► retrieve
                     │ pass / out of retries
                     ▼
                 generate ──► answer_eval ──(fail, retries left)──► generate (strict mode)
                                  │ pass / out of retries
                                  ▼
                              finalize ──► END

Search retry  = ONE change: the LLM rewrites the search query in trade-policy terms.
Answer retry  = ONE change: regenerate with a stricter source-only prompt that lists
                the unsupported claims / judge feedback from the failed attempt.
Thresholds and retry limits come from config.yaml -> evaluation.
"""
import yaml
from typing import List, Dict, Optional
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import Document
from langgraph.graph import StateGraph, END
from colorama import Fore, Style

from app.graph import GraphState
from app.embeddings import embeddings_from_config
from app.evaluation import (
    search_metrics, judge_chunk_relevance, search_metrics_from_flags,
    answer_metrics, is_refusal,
)

load_dotenv()

REFUSAL_ANSWER = "This is not covered in the provided trade policy documents."

SYSTEM_PROMPT = """You are an Import-Export Trade Policy Assistant for Indian exporters and importers.
Your knowledge base is India's Foreign Trade Policy (FTP) 2023, the Handbook of Procedures (HBP) 2023,
the CBIC Customs Manual 2023, and an FAQ on the RoDTEP export incentive scheme.

Answer the user's question using ONLY the context below. Never use outside knowledge.

RULES:
1. Quote paragraph numbers whenever the context shows them (e.g. "Para 4.03 of FTP 2023",
   "Para 5.10 of HBP 2023") and name the document and page you took the answer from.
2. For PROCEDURE questions, give the steps as a numbered list in the order they happen.
3. For DOCUMENT questions, list every required document/form as bullet points, exactly as named in the context.
4. For SCHEME questions (Advance Authorisation, EPCG, RoDTEP, drawback, etc.), state the eligibility
   conditions, obligations (e.g. export obligation and its period), and any exclusions or exceptions.
5. Keep exact values as written: amounts, percentages, time limits, form names, and paragraph numbers.
6. If the context answers only part of the question, answer that part and clearly say which part
   is not covered in the provided documents.
7. If the context does not contain the answer, reply exactly:
   "This is not covered in the provided trade policy documents."
   Do not guess, and do not give general trade advice instead.
{strict_block}
Context:
{context}
"""

# Added on an answer retry (the "one change" for generation).
STRICT_BLOCK = """
STRICT MODE - your previous answer FAILED the quality check:
{feedback}
Write a new answer that:
- contains ONLY statements copied or closely paraphrased from the context, each with its source;
- drops every claim listed above as unsupported;
- answers the question directly; if the context really lacks the answer, use the exact refusal sentence.
"""

REWRITE_PROMPT = """You rewrite a user's question into a better search query for a vector database
of Indian import-export rules (trade policy, procedures, customs, export incentives).

Write ONE search query that:
- uses the official technical terms for the thing being asked about, e.g. "Shipping Bill",
  "Let Export Order", "examination of export goods", "Advance Authorisation", "export obligation
  period", "EPCG Authorisation", "IEC", "Brand Rate of drawback", "RoDTEP";
- adds 2-4 closely related terms an official rulebook would use near the answer
  (synonyms, the procedure step, the officer or form involved);
- does NOT contain any document names, abbreviations of document names, years or edition numbers
  (never write "Foreign Trade Policy", "FTP", "Handbook of Procedures", "HBP", "Customs Manual", "2023");
- does not answer the question.

Use clearly different wording from these earlier queries, which retrieved poor results:
{previous}

QUESTION: {question}

Return only the new search query."""


def format_context(docs: List[Document]) -> str:
    return "\n\n".join(
        f"[Document: {d.metadata.get('doc_title', 'Unknown')} | Part: {d.metadata.get('part', 'N/A')} | "
        f"File: {d.metadata.get('source', 'Unknown')} | Page: {d.metadata.get('page', 'N/A')}]\n{d.page_content}"
        for d in docs
    )


def sources_of(docs: List[Document]) -> List[Dict]:
    return [{
        "source": d.metadata.get("source", "Unknown"),
        "doc_title": d.metadata.get("doc_title", "Unknown"),
        "part": d.metadata.get("part", "N/A"),
        "page": d.metadata.get("page", "N/A"),
    } for d in docs]


def fmt_scores(scores: Dict, keys) -> str:
    return " | ".join(f"{k}={scores[k]:.2f}" if isinstance(scores.get(k), float) else f"{k}={scores.get(k)}"
                      for k in keys if k in scores)


class RAGAgent:
    def __init__(self, config_path: str = "config.yaml", verbose: bool = True):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        self.verbose = verbose

        self.embeddings = embeddings_from_config(self.config)
        self.vectorstore = FAISS.load_local(
            self.config["vectordb"]["persist_directory"],
            self.embeddings,
            allow_dangerous_deserialization=True,  # safe: loading our own local index
        )
        self.llm = ChatOpenAI(model=self.config["llm"]["model"], temperature=self.config["llm"]["temperature"])
        self.prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")])

        ev = self.config["evaluation"]
        self.th = ev["thresholds"]
        self.max_search_retries = ev["max_search_retries"]
        self.max_answer_retries = ev["max_answer_retries"]
        self.top_k = self.config["retrieval"]["top_k"]

        self.graph = self.build_graph()

    def log(self, msg: str, color=Fore.MAGENTA):
        if self.verbose:
            print(f"{color}   {msg}{Style.RESET_ALL}")
        return [msg]

    # ------------------------------------------------------------------ nodes

    def retrieve_node(self, state: GraphState) -> Dict:
        attempt = state["search_attempts"] + 1
        docs = self.vectorstore.similarity_search(state["search_query"], k=self.top_k)
        pages = ", ".join(f"{d.metadata['source'].replace('.pdf', '')} p{d.metadata['page']}" for d in docs)
        trace = self.log(f"[retrieve #{attempt}] query: \"{state['search_query']}\" -> {pages}")
        return {"candidate_context": docs, "search_attempts": attempt, "trace": trace}

    def search_eval_node(self, state: GraphState) -> Dict:
        """Search evaluation: Precision, MRR, NDCG (+ Recall in test mode)."""
        docs = state["candidate_context"]
        if state.get("relevant_sources"):          # test mode: ground-truth pages
            scores = search_metrics([d.metadata for d in docs], state["relevant_sources"])
            scores["judge"] = "ground truth"
        else:                                       # live mode: LLM judges each chunk
            flags = judge_chunk_relevance(self.llm, state["question"], docs)
            scores = search_metrics_from_flags(flags)
            scores["flags"] = flags
            scores["judge"] = "llm"

        passed = scores["precision"] >= self.th["precision"] and scores["mrr"] >= self.th["mrr"]

        # Keep the best retrieval seen so far, so a worse retry never replaces a better one.
        best = state.get("search_scores") or {}
        better = not best or (scores["mrr"], scores["precision"]) > (best["mrr"], best["precision"])
        update = {"search_passed": passed}
        if better:
            update.update({"context": docs, "sources": sources_of(docs), "search_scores": scores})

        verdict = "PASS" if passed else "FAIL"
        trace = self.log(f"[search_eval] {fmt_scores(scores, ['precision', 'recall', 'mrr', 'ndcg'])} "
                         f"(thresholds: precision>={self.th['precision']}, mrr>={self.th['mrr']}) -> {verdict}"
                         + ("" if better else " (kept earlier, better retrieval)"),
                         Fore.GREEN if passed else Fore.YELLOW)
        update["trace"] = trace
        update["search_history"] = [dict(scores, passed=passed, query=state["search_query"])]
        return update

    def rewrite_query_node(self, state: GraphState) -> Dict:
        """Search retry: rewrite the query in official trade-policy terms."""
        previous = [state["question"]] + [t.split('query: "', 1)[1].rsplit('" ->', 1)[0]
                                          for t in state["trace"] if t.startswith("[retrieve") and 'query: "' in t]
        previous = list(dict.fromkeys(previous))  # unique, in order
        new_query = self.llm.invoke(REWRITE_PROMPT.format(
            question=state["question"], previous="\n".join(f"- {p}" for p in previous))).content.strip().strip('"')
        trace = self.log(f"[rewrite_query] retry {state['search_attempts']}/{self.max_search_retries}: \"{new_query}\"",
                         Fore.YELLOW)
        return {"search_query": new_query, "trace": trace}

    def generate_node(self, state: GraphState) -> Dict:
        attempt = state["answer_attempts"] + 1
        if not state["context"]:
            return {"answer": REFUSAL_ANSWER, "answer_attempts": attempt,
                    "trace": self.log("[generate] no context -> refusal")}

        strict_block = STRICT_BLOCK.format(feedback=state["feedback"]) if state["strict_mode"] else ""
        response = (self.prompt | self.llm).invoke({
            "context": format_context(state["context"]),
            "question": state["question"],
            "strict_block": strict_block,
        })
        mode = "strict" if state["strict_mode"] else "normal"
        trace = self.log(f"[generate #{attempt}] {mode} prompt")
        return {"answer": response.content, "answer_attempts": attempt, "trace": trace}

    def answer_eval_node(self, state: GraphState) -> Dict:
        """Answer evaluation: Grounding %, FP % (hallucination), Relevance (+ ROUGE in test mode)."""
        scores = answer_metrics(self.llm, state["question"], state["answer"],
                                format_context(state["context"]), reference=state.get("reference_answer"))
        passed = (scores["grounding_pct"] >= self.th["grounding_pct"]
                  and scores["fp_pct"] <= self.th["fp_pct"]
                  and scores["relevance"] >= self.th["relevance"])

        feedback = ""
        if not passed:
            parts = []
            if scores["unsupported_claims"]:
                parts.append("Unsupported claims (not found in the context):\n"
                             + "\n".join(f"  - {c}" for c in scores["unsupported_claims"]))
            if scores["relevance"] < self.th["relevance"]:
                parts.append(f"Relevance judge: {scores['relevance_reason']}")
            feedback = "\n".join(parts)

        verdict = "PASS" if passed else "FAIL"
        trace = self.log(f"[answer_eval] {fmt_scores(scores, ['grounding_pct', 'fp_pct', 'relevance', 'rouge_1', 'rouge_2', 'rouge_l'])} "
                         f"(thresholds: grounding>={self.th['grounding_pct']}, fp<={self.th['fp_pct']}, "
                         f"relevance>={self.th['relevance']}) -> {verdict}",
                         Fore.GREEN if passed else Fore.YELLOW)
        trace += self.log(f"   judge: {scores['relevance_reason']}", Fore.GREEN if passed else Fore.YELLOW)
        for claim in scores["unsupported_claims"]:
            trace += self.log(f"   unsupported claim: {claim}", Fore.YELLOW)
        history = {k: v for k, v in scores.items() if k not in ("claims",)}
        return {"answer_scores": scores, "answer_passed": passed, "feedback": feedback, "trace": trace,
                "answer_history": [dict(history, passed=passed, strict=state["strict_mode"])]}

    def prepare_strict_retry_node(self, state: GraphState) -> Dict:
        trace = self.log(f"[answer retry] {state['answer_attempts']}/{self.max_answer_retries}: "
                         f"regenerating with strict source-only prompt", Fore.YELLOW)
        return {"strict_mode": True, "trace": trace}

    def finalize_node(self, state: GraphState) -> Dict:
        update = {}
        # A refusal should not list unrelated pages as "sources".
        if state["answer_scores"].get("pure_refusal"):
            update["sources"] = []
        status = "PASSED" if state["answer_passed"] else "RETURNED WITH WARNING (failed checks after retries)"
        update["trace"] = self.log(f"[finalize] {status} | search attempts={state['search_attempts']}, "
                                   f"answer attempts={state['answer_attempts']}",
                                   Fore.GREEN if state["answer_passed"] else Fore.RED)
        return update

    # ------------------------------------------------------------- decisions

    def after_search_eval(self, state: GraphState) -> str:
        if state["search_passed"]:
            return "generate"
        if state["search_attempts"] <= self.max_search_retries:
            return "rewrite_query"
        return "generate"   # out of retries: answer from the best retrieval (may correctly refuse)

    def after_answer_eval(self, state: GraphState) -> str:
        if state["answer_passed"]:
            return "finalize"
        if state["answer_attempts"] <= self.max_answer_retries:
            return "prepare_strict_retry"
        return "finalize"

    # ----------------------------------------------------------------- graph

    def build_graph(self):
        g = StateGraph(GraphState)
        g.add_node("retrieve", self.retrieve_node)
        g.add_node("search_eval", self.search_eval_node)
        g.add_node("rewrite_query", self.rewrite_query_node)
        g.add_node("generate", self.generate_node)
        g.add_node("answer_eval", self.answer_eval_node)
        g.add_node("prepare_strict_retry", self.prepare_strict_retry_node)
        g.add_node("finalize", self.finalize_node)

        g.set_entry_point("retrieve")
        g.add_edge("retrieve", "search_eval")
        g.add_conditional_edges("search_eval", self.after_search_eval,
                                {"generate": "generate", "rewrite_query": "rewrite_query"})
        g.add_edge("rewrite_query", "retrieve")
        g.add_edge("generate", "answer_eval")
        g.add_conditional_edges("answer_eval", self.after_answer_eval,
                                {"finalize": "finalize", "prepare_strict_retry": "prepare_strict_retry"})
        g.add_edge("prepare_strict_retry", "generate")
        g.add_edge("finalize", END)
        return g.compile()

    def query(self, question: str, relevant_sources: Optional[List[Dict]] = None,
              reference_answer: Optional[str] = None) -> dict:
        """Run the graph. Pass relevant_sources / reference_answer for test-set evaluation."""
        result = self.graph.invoke({
            "question": question,
            "relevant_sources": relevant_sources,
            "reference_answer": reference_answer,
            "search_query": question,
            "candidate_context": [], "context": [], "sources": [], "search_scores": {},
            "search_attempts": 0, "search_passed": False,
            "answer": "", "answer_scores": {}, "answer_attempts": 0, "answer_passed": False,
            "strict_mode": False, "feedback": "",
            "search_history": [], "answer_history": [],
            "trace": [],
        })
        return {
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"],
            "search_scores": result["search_scores"],
            "answer_scores": result["answer_scores"],
            "search_attempts": result["search_attempts"],
            "answer_attempts": result["answer_attempts"],
            "passed": result["answer_passed"],
            "final_query": result["search_query"],
            "search_history": result["search_history"],
            "answer_history": result["answer_history"],
            "trace": result["trace"],
        }
