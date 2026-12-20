# Import-Export Trade Policy Assistant (RAG + LangGraph)

A backend RAG agent that answers questions about Indian import-export rules (procedures, required documents and export scheme conditions) **only** from official trade documents. It cites the document, part and page, and says so when something is not covered.

Every answer passes through a LangGraph workflow that **evaluates the search results and the answer**, and **retries** when quality falls below set thresholds.

See **[PROJECT_REPORT.md](PROJECT_REPORT.md)** for the experiments and results.

```text
PDFs -> semantic chunking (1000/200) -> bge-small-en-v1.5 embeddings -> FAISS
     -> LangGraph: retrieve -> search_eval -> (rewrite_query -> retrieve)
                   -> generate -> answer_eval -> (strict regenerate) -> answer + sources + scores
```

## Knowledge base (`data/pdfs/`)

| Document | Files |
| --- | --- |
| Foreign Trade Policy 2023 (DGFT) | Chapters 1, 2, 4, 5 |
| Handbook of Procedures 2023 (DGFT) | Chapters 2, 4, 5 |
| CBIC Customs Manual 2023 | Full manual |
| RoDTEP Scheme FAQ (PHDCCI) | Full FAQ |

## Setup

Requires Python 3.10+ and an OpenAI API key. Embeddings run locally.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

echo 'OPENAI_API_KEY=sk-...' > .env   # never commit this file (.env is in .gitignore)
```

## Run

```bash
# 1. Build the vector store (first run downloads the embedding model, ~130 MB)
python app/ingest.py semantic

# 2. Ask questions interactively (prints evaluation scores after each answer)
python -m app.main
```

Example questions:
- What documents are required to obtain an IEC?
- What is the export obligation period under an Advance Authorisation?
- When is the Let Export Order given on a Shipping Bill?
- Which exports are ineligible for RoDTEP benefits?

## Evaluate

```bash
# Full test set (15 questions) through the complete graph -> results/final_evaluation.{md,json}
python run_evaluation.py
python run_evaluation.py --ids Q05 Q14 --verbose      # subset, with every node's log line

# Retrieval experiments (local, no API cost)
python compare_retrieval.py --models all-MiniLM-L6-v2 BAAI/bge-small-en-v1.5 BAAI/bge-small-en-v1.5+prefix --strategies semantic
python compare_retrieval.py --models BAAI/bge-small-en-v1.5+prefix --strategies semantic token_based
```

## Configuration (`config.yaml`)

| Section | Setting |
| --- | --- |
| `embeddings` | `BAAI/bge-small-en-v1.5`, BGE query prefix (added to questions only), normalized vectors |
| `chunking` | 1000 characters, overlap 200 (`semantic` strategy) |
| `retrieval` | top_k = 3 |
| `llm` | `gpt-4.1-mini`, temperature 0 (answers and judges) |
| `evaluation` | Thresholds: precision ≥ 0.33, MRR ≥ 0.5, grounding ≥ 80%, FP ≤ 10%, relevance = 1; max 2 search retries, 1 answer retry |

## Project structure

```text
app/
  ingest.py               load PDFs, tag document/part, chunk, embed, build FAISS
  embeddings.py           embedding model from config (model, query prefix, normalization)
  chunking_strategies.py  semantic, token_based, recursive, agentic splitters
  graph.py                LangGraph state
  agent.py                LangGraph nodes, retry decisions, prompts
  evaluation.py           search metrics, ROUGE, LLM judges (chunk relevance, grounding, relevance)
  main.py                 interactive CLI
data/pdfs/                knowledge base
evaluation_questions.json 15 test questions (reference answers, expected pages, 2 out of scope)
compare_retrieval.py      embedding / chunking experiments
run_evaluation.py         full evaluation through the graph
results/                  experiment log, raw results, final evaluation tables
PROJECT_REPORT.md         final report
```

## Credits

Built on the structure of the [rag-fitness-agent](https://github.com/NisargKadam/rag-fitness-agent) project by Nisarg Kadam (MIT License, see `LICENSE`), adapted to a new domain with new evaluation and retry logic.
