"""
Retrieval experiment: compare embedding models and chunking strategies.

For every (model, strategy) pair it builds an in-memory FAISS index (the real
./vectorstore is NOT touched), runs every answerable question from
evaluation_questions.json, and reports MRR, Precision@k, Recall@k and NDCG@k.

Usage:
    python compare_retrieval.py --models all-MiniLM-L6-v2 BAAI/bge-small-en-v1.5 --strategies semantic
    python compare_retrieval.py --models all-MiniLM-L6-v2 BAAI/bge-small-en-v1.5 BAAI/bge-small-en-v1.5+prefix
      ("+prefix" = add the official BGE query instruction to questions only)
    python compare_retrieval.py --models BAAI/bge-small-en-v1.5 --strategies semantic token_based
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from langchain_community.vectorstores import FAISS

from app.ingest import DocumentIngestion
from app.evaluation import search_metrics
from app.embeddings import make_embeddings

# Official BGE v1.5 instruction, added to QUESTIONS only (documents unchanged).
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def build_chunks(strategy: str):
    """Load PDFs and chunk them with the given strategy (reuses ingest.py code)."""
    ing = DocumentIngestion.__new__(DocumentIngestion)  # skip __init__: no embedding model needed here
    import yaml
    ing.config = yaml.safe_load(open("config.yaml"))
    ing.pdf_dir = Path("data/pdfs")
    ing.strategy_name = strategy
    ing.text_splitter = ing._get_chunking_strategy(strategy)
    return ing.chunk_documents(ing.load_pdfs())


def make_embeddings_from_spec(model_spec: str):
    """'name' -> plain model; 'name+prefix' -> same model with the BGE query prefix."""
    model_name, _, option = model_spec.partition("+")
    return make_embeddings(model_name, query_prefix=BGE_QUERY_PREFIX if option == "prefix" else "")


def evaluate(model_name: str, chunks, questions, k: int):
    embeddings = make_embeddings_from_spec(model_name)
    start = time.time()
    index = FAISS.from_documents(chunks, embeddings)
    build_secs = time.time() - start

    rows = []
    for q in questions:
        docs = index.similarity_search(q["question"], k=k)
        metas = [d.metadata for d in docs]
        m = search_metrics(metas, q["relevant_sources"])
        m["id"] = q["id"]
        m["retrieved"] = [f"{d.metadata['source']} p{d.metadata['page']}" for d in docs]
        rows.append(m)

    avg = {key: sum(r[key] for r in rows) / len(rows) for key in ("mrr", "precision", "recall", "ndcg")}
    return avg, rows, build_secs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"])
    parser.add_argument("--strategies", nargs="+", default=["semantic"])
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--out", default="results/retrieval_comparison.json")
    args = parser.parse_args()

    questions = [q for q in json.load(open("evaluation_questions.json")) if q["answerable"]]
    print(f"Evaluating on {len(questions)} answerable questions, top_k={args.k}\n")

    results = []
    for strategy in args.strategies:
        chunks = build_chunks(strategy)
        for model in args.models:
            print(f"--> {model} + {strategy} ...")
            avg, rows, secs = evaluate(model, chunks, questions, args.k)
            results.append({"model": model, "strategy": strategy, "chunks": len(chunks),
                            "index_build_seconds": round(secs, 1), "average": avg, "per_question": rows})

    # Summary table
    print(f"\n{'Model':<32}{'Strategy':<13}{'Chunks':>7}{'MRR':>7}{'P@k':>7}{'R@k':>7}{'NDCG':>7}")
    print("-" * 80)
    for r in results:
        a = r["average"]
        print(f"{r['model']:<32}{r['strategy']:<13}{r['chunks']:>7}"
              f"{a['mrr']:>7.3f}{a['precision']:>7.3f}{a['recall']:>7.3f}{a['ndcg']:>7.3f}")

    # Per-question MRR, so we can see WHICH questions each setup gets right
    print(f"\nPer-question MRR:")
    print(f"{'ID':<5}" + "".join(f"{r['model'].replace('BAAI/','')[:22] + '/' + r['strategy'][:4]:>30}" for r in results))
    for i, q in enumerate(questions):
        print(f"{q['id']:<5}" + "".join(f"{r['per_question'][i]['mrr']:>30.2f}" for r in results))

    Path(args.out).parent.mkdir(exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2)
    print(f"\nSaved full results (incl. retrieved pages per question) to {args.out}")


if __name__ == "__main__":
    main()
