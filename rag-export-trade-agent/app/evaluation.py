"""
Evaluation metrics for the Trade Policy RAG agent.

Search metrics (this file, part 1):
    A retrieved chunk counts as RELEVANT when its (source file, page) is listed
    in the question's `relevant_sources` in evaluation_questions.json.

    - precision_at_k : share of the k retrieved chunks that are relevant
    - recall_at_k    : share of the relevant pages that were found in the top k
    - mrr            : 1 / rank of the first relevant chunk (ranking-order metric)
    - ndcg_at_k      : position-weighted ranking quality (ranking-order metric)
"""
import math
from typing import List, Dict


def is_relevant(chunk_meta: Dict, relevant_sources: List[Dict]) -> bool:
    """True if the chunk's file and page match one of the relevant sources."""
    return any(
        chunk_meta.get("source") == r["source"] and chunk_meta.get("page") == r["page"]
        for r in relevant_sources
    )


def relevance_flags(retrieved_metas: List[Dict], relevant_sources: List[Dict]) -> List[int]:
    """1/0 flag per retrieved chunk, in rank order."""
    return [1 if is_relevant(m, relevant_sources) else 0 for m in retrieved_metas]


def precision_at_k(flags: List[int]) -> float:
    return sum(flags) / len(flags) if flags else 0.0


def recall_at_k(retrieved_metas: List[Dict], relevant_sources: List[Dict]) -> float:
    """Share of the relevant PAGES found (several chunks of one page count once)."""
    if not relevant_sources:
        return 0.0
    found = {
        (r["source"], r["page"])
        for r in relevant_sources
        for m in retrieved_metas
        if m.get("source") == r["source"] and m.get("page") == r["page"]
    }
    return len(found) / len(relevant_sources)


def mrr(flags: List[int]) -> float:
    """Reciprocal rank of the first relevant chunk: 1.0 if rank 1, 0.5 if rank 2, ..."""
    for rank, flag in enumerate(flags, start=1):
        if flag:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(flags: List[int]) -> float:
    """Binary NDCG: relevant chunks ranked higher score more."""
    dcg = sum(flag / math.log2(rank + 1) for rank, flag in enumerate(flags, start=1))
    ideal = sorted(flags, reverse=True)
    idcg = sum(flag / math.log2(rank + 1) for rank, flag in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def search_metrics(retrieved_metas: List[Dict], relevant_sources: List[Dict]) -> Dict[str, float]:
    """All search metrics for one question."""
    flags = relevance_flags(retrieved_metas, relevant_sources)
    return {
        "precision": precision_at_k(flags),
        "recall": recall_at_k(retrieved_metas, relevant_sources),
        "mrr": mrr(flags),
        "ndcg": ndcg_at_k(flags),
    }


# =============================================================================
# Answer metrics (part 2)
#
#   Reference-based (need the expected answer -> used on the test set):
#     - rouge_1, rouge_2, rouge_l : F1 overlap with the reference answer (0-1)
#
#   Reference-free (work on live questions too -> used inside the LangGraph):
#     - grounding_pct : % of the answer's claims supported by retrieved context
#     - fp_pct        : % of claims NOT supported (hallucination rate)
#     - relevance     : 1 if the answer directly addresses the question, else 0
#     (computed by an LLM judge: gpt-4.1-mini, temperature 0)
# =============================================================================
import re
from collections import Counter
from typing import Optional

from pydantic import BaseModel, Field

# The exact refusal sentence the agent is instructed to use (see agent.py prompt).
REFUSAL_TEXT = "not covered in the provided trade policy documents"


def is_refusal(answer: str) -> bool:
    return REFUSAL_TEXT in answer.lower()


# ---------- ROUGE (hand-written, no extra package) ----------

def _tokens(text: str) -> List[str]:
    """Lower-case words and numbers; '4.40(a)' -> ['4', '40', 'a']."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _f1(overlap: int, pred_total: int, ref_total: int) -> float:
    if overlap == 0 or pred_total == 0 or ref_total == 0:
        return 0.0
    precision, recall = overlap / pred_total, overlap / ref_total
    return 2 * precision * recall / (precision + recall)


def rouge_n(answer: str, reference: str, n: int) -> float:
    """ROUGE-N F1: overlap of n-word sequences (n=1 words, n=2 phrases)."""
    a, r = _tokens(answer), _tokens(reference)
    a_ngrams = Counter(tuple(a[i:i + n]) for i in range(len(a) - n + 1))
    r_ngrams = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
    overlap = sum((a_ngrams & r_ngrams).values())
    return _f1(overlap, sum(a_ngrams.values()), sum(r_ngrams.values()))


def rouge_l(answer: str, reference: str) -> float:
    """ROUGE-L F1: longest common subsequence of words (word order matters)."""
    a, r = _tokens(answer), _tokens(reference)
    if not a or not r:
        return 0.0
    prev = [0] * (len(r) + 1)
    for wa in a:
        cur = [0] * (len(r) + 1)
        for j, wr in enumerate(r, start=1):
            cur[j] = prev[j - 1] + 1 if wa == wr else max(prev[j], cur[j - 1])
        prev = cur
    return _f1(prev[-1], len(a), len(r))


def rouge_scores(answer: str, reference: str) -> Dict[str, float]:
    return {
        "rouge_1": rouge_n(answer, reference, 1),
        "rouge_2": rouge_n(answer, reference, 2),
        "rouge_l": rouge_l(answer, reference),
    }


# ---------- LLM judge: grounding / hallucination ----------

class ClaimCheck(BaseModel):
    claim: str = Field(description="One factual claim taken from the answer")
    supported: bool = Field(description="True only if the context explicitly supports this claim")


class GroundingResult(BaseModel):
    claims: List[ClaimCheck] = Field(description="Every factual claim in the answer, each checked")


GROUNDING_PROMPT = """You are a strict fact-checker for an Indian trade policy assistant.

Split the ANSWER into its individual factual claims (rules, time limits, amounts,
document names, paragraph numbers, conditions). For each claim decide if the CONTEXT
explicitly supports it. A claim is NOT supported if it is missing from the context,
contradicts it, or changes a number, period, document name or paragraph number.
Ignore polite filler and statements that something is not covered.

CONTEXT:
{context}

ANSWER:
{answer}"""


def grounding_check(llm, answer: str, context: str) -> Dict:
    """Grounding % and FP % from one LLM call.

    A refusal ("not covered...") makes no factual claims, so it cannot hallucinate:
    grounding 100, FP 0. Whether refusing was RIGHT is judged by relevance_check.
    """
    if is_refusal(answer) and len(_tokens(answer)) < 30:
        return {"grounding_pct": 100.0, "fp_pct": 0.0, "claims": [], "unsupported_claims": []}

    judge = llm.with_structured_output(GroundingResult)
    result = judge.invoke(GROUNDING_PROMPT.format(context=context, answer=answer))
    claims = result.claims
    if not claims:
        return {"grounding_pct": 100.0, "fp_pct": 0.0, "claims": [], "unsupported_claims": []}

    supported = sum(c.supported for c in claims)
    return {
        "grounding_pct": 100.0 * supported / len(claims),
        "fp_pct": 100.0 * (len(claims) - supported) / len(claims),
        "claims": [c.model_dump() for c in claims],
        "unsupported_claims": [c.claim for c in claims if not c.supported],
    }


# ---------- LLM judge: relevance ----------

class RelevanceResult(BaseModel):
    relevant: bool = Field(description="True if the answer is a direct, helpful response to the question")
    reason: str = Field(description="One short sentence explaining the decision")


RELEVANCE_PROMPT = """You judge answers from an Indian trade policy assistant.

Decide if the ANSWER is a direct and helpful response to the QUESTION.
- relevant = true  if it addresses what was asked (the procedure, documents,
  condition, period, etc.), not something merely related.
- If the ANSWER says the information is not covered in the documents:
  relevant = true only if the CONTEXT really does not contain the answer;
  relevant = false if the CONTEXT does contain it (a wrong refusal).

QUESTION:
{question}

CONTEXT:
{context}

ANSWER:
{answer}"""


class AnswerPresenceResult(BaseModel):
    context_has_answer: bool = Field(description="True if the context states the specific information asked for")
    reason: str = Field(description="One short sentence explaining the decision")


ANSWER_PRESENCE_PROMPT = """You check an Indian trade policy assistant that REFUSED to answer a question.

Does the CONTEXT explicitly state the specific information the QUESTION asks for
(the actual rule, procedure, document list, period, amount or condition)?
Only answer true if a reader could answer the question from the context alone.
Related topics, titles, or general mentions do NOT count.

QUESTION:
{question}

CONTEXT:
{context}"""


def relevance_check(llm, question: str, answer: str, context: str, pure_refusal: bool = False) -> Dict:
    """Relevance 0/1.

    Normal answer -> "is it a direct, helpful response to the question?"
    Pure refusal  -> "does the context contain the answer?" A refusal is correct
                     (relevance 1) exactly when the context does NOT contain it.
    """
    if pure_refusal:
        judge = llm.with_structured_output(AnswerPresenceResult)
        result = judge.invoke(ANSWER_PRESENCE_PROMPT.format(question=question, context=context))
        if result.context_has_answer:
            return {"relevance": 0, "relevance_reason": f"Wrong refusal: {result.reason}"}
        return {"relevance": 1, "relevance_reason": f"Correct refusal: {result.reason}"}

    judge = llm.with_structured_output(RelevanceResult)
    result = judge.invoke(RELEVANCE_PROMPT.format(question=question, context=context, answer=answer))
    return {"relevance": 1 if result.relevant else 0, "relevance_reason": result.reason}


def answer_metrics(llm, question: str, answer: str, context: str,
                   reference: Optional[str] = None) -> Dict:
    """All answer metrics. ROUGE only when a reference answer is given."""
    scores = {}
    scores.update(grounding_check(llm, answer, context))
    # A "pure refusal" says "not covered" and makes no factual claims (the grounding
    # judge ignores "not covered" statements, so a wordy refusal also has 0 claims).
    scores["pure_refusal"] = is_refusal(answer) and not scores["claims"]
    scores.update(relevance_check(llm, question, answer, context, pure_refusal=scores["pure_refusal"]))
    if reference is not None:
        scores.update(rouge_scores(answer, reference))
    return scores


# ---------- LLM judge: chunk relevance (for the live search_eval node) ----------
#
# A live question has no list of "correct pages", so the search_eval node asks the
# LLM which retrieved chunks are relevant. Those 1/0 flags feed the same
# precision / MRR / NDCG functions used in the offline experiments.

class ChunkJudgement(BaseModel):
    index: int = Field(description="Chunk number as shown in [Chunk N]")
    relevant: bool = Field(description="True if this chunk contains information that helps answer the question")


class ChunkRelevanceResult(BaseModel):
    judgements: List[ChunkJudgement]


CHUNK_RELEVANCE_PROMPT = """You check search results for an Indian trade policy assistant.

For EACH chunk below, decide if it is RELEVANT to the QUESTION.

RELEVANT = the chunk itself STATES the specific rule, procedure step, document list,
period, amount or condition the question asks about, so it could be quoted in the answer.

NOT relevant (mark false):
- it only mentions the same topic, scheme or term without stating what was asked;
- it is a title, heading, table of contents, index or list of chapter names;
- it is about a different scheme, document or procedure.

Be strict: when in doubt, mark false.

QUESTION:
{question}

CHUNKS:
{chunks}"""


def judge_chunk_relevance(llm, question: str, docs) -> List[int]:
    """1/0 relevance flag per retrieved chunk, in rank order."""
    if not docs:
        return []
    chunks = "\n\n".join(f"[Chunk {i}]\n{d.page_content}" for i, d in enumerate(docs, start=1))
    judge = llm.with_structured_output(ChunkRelevanceResult)
    result = judge.invoke(CHUNK_RELEVANCE_PROMPT.format(question=question, chunks=chunks))
    by_index = {j.index: j.relevant for j in result.judgements}
    return [1 if by_index.get(i, False) else 0 for i in range(1, len(docs) + 1)]


def search_metrics_from_flags(flags: List[int]) -> Dict[str, float]:
    """Precision, MRR, NDCG from relevance flags (Recall needs the full relevant list)."""
    return {"precision": precision_at_k(flags), "mrr": mrr(flags), "ndcg": ndcg_at_k(flags)}
