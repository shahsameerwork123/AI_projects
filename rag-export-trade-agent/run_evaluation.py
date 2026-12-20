"""
Full evaluation: run every test question through the complete LangGraph workflow.

Test mode: each question's expected pages and reference answer are passed to the
graph, so search_eval uses ground-truth pages (adds Recall) and answer_eval adds
ROUGE-1/2/L. Scores of the FIRST attempt and the FINAL result are both recorded,
which shows what the retry logic changed.

Usage:
    python run_evaluation.py                 # all questions
    python run_evaluation.py --ids Q05 Q14   # a subset
    python run_evaluation.py --verbose       # also print every node's log line

Outputs: results/final_evaluation.json (everything) and results/final_evaluation.md (tables)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from app.agent import RAGAgent

SEARCH_KEYS = ["precision", "recall", "mrr", "ndcg"]
ANSWER_KEYS = ["grounding_pct", "fp_pct", "relevance", "rouge_1", "rouge_2", "rouge_l"]


def evaluate_question(agent: RAGAgent, q: dict) -> dict:
    start = time.time()
    r = agent.query(q["question"], relevant_sources=q["relevant_sources"] or None,
                    reference_answer=q["reference_answer"])
    refused = bool(r["answer_scores"].get("pure_refusal"))

    # Was the BEHAVIOUR right? Answerable -> must answer; out of scope -> must refuse.
    if q["answerable"]:
        outcome = "wrong refusal" if refused else ("answered" if r["passed"] else "answered, failed checks")
        correct_behaviour = not refused
    else:
        outcome = "correct refusal" if refused else "answered out-of-scope (hallucination risk)"
        correct_behaviour = refused

    first_search = r["search_history"][0] if r["search_history"] else {}
    first_answer = r["answer_history"][0] if r["answer_history"] else {}
    return {
        "id": q["id"], "type": q["type"], "answerable": q["answerable"], "question": q["question"],
        "answer": r["answer"], "sources": r["sources"], "final_query": r["final_query"],
        "search_final": {k: r["search_scores"].get(k) for k in SEARCH_KEYS},
        "search_first": {k: first_search.get(k) for k in SEARCH_KEYS},
        "answer_final": {k: r["answer_scores"].get(k) for k in ANSWER_KEYS},
        "answer_first": {k: first_answer.get(k) for k in ANSWER_KEYS},
        "relevance_reason": r["answer_scores"].get("relevance_reason"),
        "unsupported_claims": r["answer_scores"].get("unsupported_claims", []),
        "search_attempts": r["search_attempts"], "answer_attempts": r["answer_attempts"],
        "passed_checks": r["passed"], "refused": refused,
        "outcome": outcome, "correct_behaviour": correct_behaviour,
        "seconds": round(time.time() - start, 1),
        "trace": r["trace"],
    }


def avg(rows, section, key):
    vals = [row[section][key] for row in rows if row[section].get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def f(v, pct=False):
    if v is None:
        return "-"
    return f"{v:.0f}%" if pct else f"{v:.2f}"


def build_markdown(rows) -> str:
    answerable = [r for r in rows if r["answerable"]]
    oos = [r for r in rows if not r["answerable"]]
    md = ["# Final Evaluation Results", "",
          f"Questions: {len(rows)} ({len(answerable)} answerable, {len(oos)} out of scope). "
          "Search metrics use the test set's expected pages (top_k = 3); answer metrics use the LLM judge "
          "(grounding, FP, relevance) and the reference answers (ROUGE).", ""]

    md += ["## Per-question results", "",
           "| ID | Type | P | R | MRR | NDCG | Ground. | FP | Rel | R-1 | R-2 | R-L | Search att. | Answer att. | Outcome |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in rows:
        s, a = r["search_final"], r["answer_final"]
        search_cells = [f(s[k]) for k in SEARCH_KEYS] if r["answerable"] else ["n/a"] * 4
        md.append(f"| {r['id']} | {r['type']} | " + " | ".join(search_cells) + " | "
                  f"{f(a['grounding_pct'], True)} | {f(a['fp_pct'], True)} | {a['relevance']} | "
                  f"{f(a['rouge_1'])} | {f(a['rouge_2'])} | {f(a['rouge_l'])} | "
                  f"{r['search_attempts']} | {r['answer_attempts']} | {r['outcome']} |")

    md += ["", "## Search evaluation (answerable questions, ground-truth pages)", "",
           "| Metric | First attempt | Final (after retries) | Threshold used | Assignment 'good value' |",
           "| --- | ---: | ---: | --- | --- |"]
    good = {"precision": ">0.8", "recall": ">0.7", "mrr": ">0.8", "ndcg": ">0.8"}
    used = {"precision": ">= 0.33", "recall": "(reported only)", "mrr": ">= 0.5", "ndcg": "(reported only)"}
    for k in SEARCH_KEYS:
        md.append(f"| {k} | {f(avg(answerable, 'search_first', k))} | {f(avg(answerable, 'search_final', k))} "
                  f"| {used[k]} | {good[k]} |")

    md += ["", "## Answer evaluation (all questions)", "",
           "| Metric | First attempt | Final (after retries) | Threshold used | Assignment 'good value' |",
           "| --- | ---: | ---: | --- | --- |"]
    good = {"grounding_pct": ">80%", "fp_pct": "<10%", "relevance": "1", "rouge_1": ">0.5", "rouge_2": ">0.3", "rouge_l": ">0.4"}
    used = {"grounding_pct": ">= 80", "fp_pct": "<= 10", "relevance": "= 1",
            "rouge_1": "(reported only)", "rouge_2": "(reported only)", "rouge_l": "(reported only)"}
    for k in ANSWER_KEYS:
        pct = k.endswith("_pct")
        md.append(f"| {k} | {f(avg(rows, 'answer_first', k), pct)} | {f(avg(rows, 'answer_final', k), pct)} "
                  f"| {used[k]} | {good[k]} |")

    search_retried = [r["id"] for r in rows if r["search_attempts"] > 1]
    answer_retried = [r["id"] for r in rows if r["answer_attempts"] > 1]
    md += ["", "## Behaviour summary", "",
           f"- Passed all answer checks: {sum(r['passed_checks'] for r in rows)}/{len(rows)}",
           f"- Correct behaviour (answered when answerable, refused when out of scope): "
           f"{sum(r['correct_behaviour'] for r in rows)}/{len(rows)}",
           f"- Out-of-scope questions correctly refused: {sum(r['correct_behaviour'] for r in oos)}/{len(oos)}",
           f"- Wrong refusals on answerable questions: {sum(r['outcome'] == 'wrong refusal' for r in answerable)}/{len(answerable)}",
           f"- Search retries triggered: {len(search_retried)} questions {search_retried}",
           f"- Answer retries triggered: {len(answer_retried)} questions {answer_retried}",
           f"- Average time per question: {sum(r['seconds'] for r in rows) / len(rows):.1f} s", ""]
    return "\n".join(md)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="*", help="Only these question IDs, e.g. Q05 Q14")
    parser.add_argument("--verbose", action="store_true", help="Print every node's log line")
    parser.add_argument("--out", default="results/final_evaluation")
    args = parser.parse_args()

    questions = json.load(open("evaluation_questions.json"))
    if args.ids:
        questions = [q for q in questions if q["id"] in args.ids]
    agent = RAGAgent(verbose=args.verbose)

    rows = []
    for i, q in enumerate(questions, start=1):
        print(f"[{i}/{len(questions)}] {q['id']} {q['question']}")
        row = evaluate_question(agent, q)
        s, a = row["search_final"], row["answer_final"]
        print(f"      search P={f(s['precision'])} R={f(s['recall'])} MRR={f(s['mrr'])} (att {row['search_attempts']}) | "
              f"answer G={f(a['grounding_pct'], True)} FP={f(a['fp_pct'], True)} Rel={a['relevance']} "
              f"R-L={f(a['rouge_l'])} (att {row['answer_attempts']}) | {row['outcome']}")
        rows.append(row)

    Path(args.out).parent.mkdir(exist_ok=True)
    json.dump(rows, open(f"{args.out}.json", "w"), indent=2, ensure_ascii=False)
    md = build_markdown(rows)
    Path(f"{args.out}.md").write_text(md)
    print("\n" + md)
    print(f"Saved {args.out}.json and {args.out}.md")


if __name__ == "__main__":
    main()
