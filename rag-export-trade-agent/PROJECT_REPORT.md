# Project Report: Import-Export Trade Policy Assistant

Domain-specific RAG agent with LangGraph evaluation and retry.

| | |
| --- | --- |
| Student | shahsameerwork123 (assignment row #25) |
| Assigned use case | Import-export trade policy assistant |
| Why RAG fits | Exporters need the exact procedure, document list and scheme conditions, quoted from the official text rather than from the model's memory |
| Stack | FAISS, `BAAI/bge-small-en-v1.5` embeddings (local), `gpt-4.1-mini` (answers and judges), LangGraph |
| Run | `python app/ingest.py semantic`, then `python -m app.main`; evaluation: `python run_evaluation.py` |

All numbers below come from `results/experiment_log.md` and the raw result files in `results/`.

---

## 1. Knowledge base

Nine public PDFs (617 pages), forming four documents that cover the three kinds of sources the assignment lists for this use case.

| Document | Files (pages) | Source | Why it is included |
| --- | --- | --- | --- |
| Foreign Trade Policy (FTP) 2023 | Ch1 Legal framework (8), Ch2 General provisions (19), Ch4 Duty exemption / Advance Authorisation (17), Ch5 EPCG (6) | DGFT, official | The **rules and scheme conditions**: IEC, mandatory export documents, Advance Authorisation, EPCG |
| Handbook of Procedures (HBP) 2023 | Ch2 (51), Ch4 (55), Ch5 (15) | DGFT, official | The **procedures and document lists** that implement the matching FTP chapters |
| CBIC Customs Manual 2023 | 1 file (424) | CBIC manual, copy from caalley.com | **Customs procedure**: Shipping Bill, examination, Let Export Order, duty drawback |
| RoDTEP Scheme FAQ | 1 file (22) | PHDCCI (industry chamber), 2021 | **Export incentive scheme** conditions and ineligible categories |

The FTP and HBP chapters come in matched pairs: FTP Ch4 states the Advance Authorisation conditions and HBP Ch4 gives the procedure. Some questions therefore need both documents.

Caveats:
- The Customs Manual was not available as a direct download on cbic.gov.in. The copy used is labelled as the CBIC manual (updated to 31.12.2022) but was not compared with CBIC's own file.
- The RoDTEP FAQ is from 2021. Scheme rates and end dates have changed since then.

At ingestion, each page is tagged with a readable document title and part (for example "Foreign Trade Policy 2023 – Chapter 4"), so citations read like a trade practitioner's rather than raw file names.

## 2. Domain adaptation

The agent is adapted to trade policy beyond renaming:
- **System prompt.** It answers only from the context and quotes paragraph numbers (for example "Para 4.40(a) of HBP 2023") with document and page. It answers procedures as numbered steps, document questions as bullet lists, and scheme questions as eligibility, obligation and exceptions. It keeps exact values and form names, handles partly answerable questions, and returns a fixed refusal sentence when the documents do not contain the answer.
- **Query rewriting** on a search retry uses official trade terms ("Let Export Order", "export obligation period", "Brand Rate of drawback").
- **The LLM judges** (chunk relevance, grounding, relevance) are prompted as trade-policy fact-checkers. A changed period, amount, document name or paragraph number counts as an unsupported claim.
- **Sources are hidden on refusals**, so unrelated pages are never presented as evidence.

## 3. Embedding model comparison

| | Old | New |
| --- | --- | --- |
| Model | `all-MiniLM-L6-v2` | `BAAI/bge-small-en-v1.5` + official query prefix |
| Size | 384 dim | 384 dim |
| Cost | local, free | local, free |

The query prefix is BGE's retrieval instruction, *"Represent this sentence for searching relevant passages: "*. It is added to questions only, not to documents.

Setup: same chunks (semantic 1000/200, 2191 chunks), top_k = 3, normalized vectors (cosine), 13 answerable test questions. A retrieved chunk counts as relevant if its (file, page) is in the question's expected pages.

| Setup | MRR | Precision@3 | Recall@3 | NDCG@3 |
| --- | ---: | ---: | ---: | ---: |
| all-MiniLM-L6-v2 (old) | 0.718 | 0.359 | 0.692 | 0.731 |
| bge-small-en-v1.5, no prefix | 0.654 | 0.308 | 0.654 | 0.684 |
| **bge-small-en-v1.5 + prefix (selected)** | **0.718** | **0.359** | **0.731** | **0.751** |

**Why bge-small with the prefix was selected:**
- It is equal or better than the old model on all four metrics.
- It finds two answers the old model missed entirely: Q11, the RoDTEP ineligible list (MRR 0 → 0.33), and Q12, the Diamond Imprest Authorisation (0.33 → 1.00).
- It has the same size and speed as MiniLM and runs at no cost.

**Lesson learned:** used without its query prefix, bge was *worse* than MiniLM. It ranked chapter title pages above answer pages. How a model is used matters as much as which model is used.

**Caveat:** on 13 questions, a gain of 0.02–0.04 is a weak signal, not proof.

## 4. Chunking strategy comparison

Both strategies were tested with the selected embedding model and the same 13 questions.

| Strategy | Splitter | Chunk size | Overlap | Chunks | Avg / min / max chars | MRR | P@3 | R@3 | NDCG@3 |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| **semantic (selected)** | Recursive: section → paragraph → line → sentence → word | 1000 chars | 200 chars | 2191 | 832 / 23 / 999 | **0.718** | **0.359** | **0.731** | **0.751** |
| token_based | TokenTextSplitter (tiktoken) | 512 tokens | 128 tokens | 1165 | 1600 / 26 / 2671 | 0.397 | 0.205 | 0.500 | 0.433 |

**token_based never beat semantic on any question and scored lower on 5 of 13** (Q02, Q05, Q06, Q10, Q13). On 4 of them its MRR dropped to 0, for example Q05 (Advance Authorisation import validity) and Q06 (its export obligation period), both 1.00 → 0.

Why:
1. Its chunks are about twice as large, so one vector blends several FTP/HBP paragraphs and matches a specific rule less sharply.
2. It cuts at a fixed token count and can split a rule in two.
3. Likely also: bge-small reads at most 512 WordPiece tokens, so the end of long chunks may never be embedded. This was not measured separately.

**Selected: semantic 1000/200.** FTP and HBP are written as numbered paragraphs, and paragraph- and sentence-aware splitting tends to keep one rule per chunk.

Note: despite its name, the original project's `semantic` strategy is a recursive character splitter with sentence-aware separators, not embedding-based semantic chunking.

## 5. LangGraph workflow

```text
User question
   │
   ▼
retrieve (FAISS, top 3) ──► search_eval ──fail & retries left──► rewrite_query ──► retrieve
                               │ pass, or out of retries (use the BEST retrieval so far)
                               ▼
                           generate ──► answer_eval ──fail & retry left──► strict prompt ──► generate
                                            │ pass, or out of retries (return with warning)
                                            ▼
                                        finalize (scores, attempt counts; hide sources on refusal)
```

| Node | Role |
| --- | --- |
| `retrieve` | Top-3 chunks for the current search query |
| `search_eval` | Search metrics on the retrieved chunks. **Live:** an LLM judges each chunk relevant or not, giving Precision, MRR and NDCG. **Test mode:** the expected pages are used, which also gives Recall. Keeps the best retrieval across attempts. |
| `rewrite_query` | Search retry: the LLM rewrites the question in official trade terms, without document names or years, and never repeats an earlier query |
| `generate` | Answers with the trade-policy prompt; in strict mode, with the failure feedback added |
| `answer_eval` | Grounding % and FP % (claim-by-claim check against the context), Relevance 0/1, and ROUGE-1/2/L in test mode |
| `prepare_strict_retry` | Switches generation to strict mode |
| `finalize` | Logs final scores and attempts; hides sources on a pure refusal |

Code: `app/agent.py` (nodes and edges), `app/graph.py` (state), `app/evaluation.py` (all metrics), `config.yaml` (thresholds).

## 6. Search evaluation

Metrics implemented: **Precision@k, Recall@k, MRR, NDCG@k**. MRR and NDCG measure ranking order.

Full run, 13 answerable questions, ground-truth pages:

| Metric | First attempt | Final (after retries) | Assignment good value |
| --- | ---: | ---: | --- |
| Precision@3 | 0.36 | 0.38 | >0.8 |
| Recall@3 | 0.73 | **0.77** | >0.7 |
| MRR | 0.72 | **0.85** | >0.8 |
| NDCG@3 | 0.75 | **0.87** | >0.8 |

- **Retries lifted MRR from 0.72 to 0.85 and NDCG from 0.75 to 0.87**, both crossing the assignment's good value. Q08 (Let Export Order) and Q11 (RoDTEP ineligible exports) failed the first search and reached MRR 1.00 after a query rewrite.
- **Precision stays around 0.36 by construction.** Most questions have one expected page, so with top_k = 3 the realistic maximum is 0.33–0.67. Reaching 0.8 would need top_k = 1 or several expected pages per question.
- Q07 (customs documents for export) failed all three attempts. A page that contains only a chapter title (Customs Manual p29) keeps ranking first.

## 7. Answer evaluation

Metrics implemented:
- **ROUGE-1, ROUGE-2, ROUGE-L** (hand-written, against the reference answer)
- **Grounding %** and **FP % (hallucination)**: an LLM judge splits the answer into claims and checks each against the retrieved context
- **Relevance 0/1**, which also detects wrong refusals

Full run, all 15 questions:

| Metric | First attempt | Final (after retries) | Assignment good value |
| --- | ---: | ---: | --- |
| Grounding % | 97% | **99%** | >80% |
| FP % (hallucination) | 3% | **1%** | <10% |
| Relevance | 1.00 | **1.00** | 1 |
| ROUGE-1 / 2 / L | 0.68 / 0.51 / 0.54 | 0.68 / 0.51 / 0.54 | >0.5 / >0.3 / >0.4 |

**Behaviour:**
- **15/15 correct.** All 13 answerable questions were answered (0 wrong refusals), and both out-of-scope questions (USA steel duty, Mumbai–Rotterdam freight rate) were refused.
- 14/15 passed every check.

### Why several metric types are needed

| Test (Q05, Advance Authorisation import validity) | Grounding | FP | Relevance | ROUGE-L |
| --- | ---: | ---: | ---: | ---: |
| Correct answer (12 months) | 100% | 0% | 1 | 0.72 |
| Wrong number (18 months) | **0%** | **100%** | **0** | 0.70 |
| Wrong refusal ("not covered") | 100% | 0% | **0** | 0.06 |

- **ROUGE measures wording, not truth.** A wrong time limit scored almost the same as the right one.
- **Grounding catches invented facts**, and **Relevance catches wrong refusals**.
- **The reverse also occurs.** In the full run, Q07's answer was true but incomplete. It listed "Shipping Bill and other related documents" instead of all three documents. It scored grounding 100% and relevance 1, and only ROUGE-L (0.19, the lowest) exposed it.

**The judge caught real hallucinations.** In Q02 and Q03 every fact was correct, but the paragraph numbers were invented. Q02 cited "Para 2.07" for the IEC rule, which is Para 2.05. Q03 cited "Para 5.04(b)" for the EPCG obligation, which is Para 5.01(b). The grounding judge flagged exactly those claims and triggered strict retries. Q02 still failed after its retry and was returned with a warning, as designed.

## 8. Retry and threshold strategy

| Metric | Threshold | Reason |
| --- | --- | --- |
| Precision@3 | ≥ 0.33 | At least 1 of 3 chunks relevant. Most questions have one answer page; the assignment's 0.8 would force a retry on almost every question. |
| MRR | ≥ 0.5 | First relevant chunk at rank 1 or 2 |
| Grounding % | ≥ 80 | Assignment value |
| FP % | ≤ 10 | Assignment value |
| Relevance | = 1 | Assignment value |

- **Search fails** → ONE change: the query is rewritten in official trade terms. At most 2 retries. Afterwards, the agent answers from the best retrieval seen, which may correctly lead to a refusal.
- **Answer fails** → ONE change: regenerate with a stricter source-only prompt that lists the unsupported claims and the judge's reason. At most 1 retry; afterwards the answer is returned with a warning.
- **No infinite loops.** The routing was tested offline: search stops after attempt 3 and answer generation after attempt 2.
- **A worse retry never replaces a better result.** search_eval keeps the best retrieval across attempts.
- **The final scores, attempt counts, judge reasons and unsupported claims are printed** to the console for every question.

### The evaluators found bugs in the first version

| Question | First version (before fixes) | After fixes |
| --- | --- | --- |
| Let Export Order | The rewrite added "Foreign Trade Policy 2023", so it searched the wrong document and **wrongly refused** | The rewrite uses customs terms, finds Customs Manual p31/p17, and **answers correctly** (precision 0.00 → 0.67) |
| USA steel duty | A correct refusal was judged as a failure, wasting a strict retry | Judged **"Correct refusal"**, with no wasted retry |

Fixes:
- The rewrite prompt no longer adds document names or years.
- A refusal is judged by a single question: "does the context contain the answer?"
- The chunk judge was made strict: a title or same-topic mention no longer counts as relevant.

## 9. Example questions

### Example 1: Clean pass. *"What documents are required to obtain an IEC?"*

> The documents required to obtain an Importer-Exporter Code (IEC) are (Para 2.08(c) of Handbook of Procedures 2023, page 5):
> - Cancelled cheque bearing entity's pre-printed name or Bank certificate in prescribed format
> - Address proof of the applicant entity as detailed in the application
>
> These scanned copies need to be uploaded during the online application process at https://dgft.gov.in unless specifically exempted by the system.

Sources: HBP 2023 Ch2 p5, FTP 2023 Ch2 p5

| Search att. | P | R | MRR | NDCG | Answer att. | Grounding | FP | Rel | R-1 / R-2 / R-L |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1 | 100% | 0% | 1 | 0.58 / 0.34 / 0.44 |

### Example 2: Search retry fixes retrieval. *"When is the Let Export Order given on a Shipping Bill?"*

Attempt 1 retrieved HBP Ch4 and FTP Ch1 pages (precision 0, MRR 0) and failed. The query was rewritten as *"criteria and timing for issuance of Let Export Order during Shipping Bill processing, role of Customs Officer in examination of export goods, procedural steps for clearance of export cargo"*. Attempt 2 retrieved Customs Manual p31, p17 and p173 and passed.

> The "Let Export Order" is given on the Shipping Bill after the Customs officials verify the correctness of the assessment and examine the goods meant for export, if warranted. Specifically, the Customs staff examines the goods on a percentage basis, and if no discrepancies, misdeclarations, prohibitions, or violations are found, the shipment is allowed and the "Let Export Order" is issued on the Shipping Bill (CBIC Customs Manual 2023, page 17).

| Search att. | P | R | MRR | NDCG | Answer att. | Grounding | FP | Rel | R-1 / R-2 / R-L |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2 (first: 0 / 0 / 0 / 0) | 0.33 | 0.50 | 1.00 | 1.00 | 1 | 100% | 0% | 1 | 0.58 / 0.29 / 0.30 |

### Example 3: Out of scope, correct refusal. *"What is the import duty on steel in the USA?"*

Search failed on all 3 attempts (no relevant chunk), so generation ran from the best retrieval.

> This is not covered in the provided trade policy documents.

Sources: none shown. The judge's verdict: *"Correct refusal: the context discusses Indian import policies and procedures related to steel … but does not mention the import duty on steel in the USA."*

| Search att. | P | MRR | NDCG | Answer att. | Grounding | FP | Rel |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 0.00 | 0.00 | 0.00 | 1 | 100% | 0% | 1 |

## 10. Limitations and future improvements

| Limitation | Evidence | Future improvement |
| --- | --- | --- |
| Paragraph numbers can be hallucinated | Q02 ("2.07" instead of 2.05), Q03 ("5.04(b)" instead of 5.01(b)) | Parse paragraph numbers during ingestion and store them as chunk metadata; cite from metadata, not from the LLM |
| Title-only pages attract short queries | Customs Manual p29 (a chapter title) ranked first for Q07 in every run, with both models and both strategies | Drop chunks under ~100 characters at ingestion |
| The LLM judge is not fully consistent | Q03's final answer still cites 5.04(b) but passed on the second check | Majority vote over several judge calls, or a stronger judge model |
| Query rewrites can drift | The rewriter dropped "USA" from the steel question; the answer stayed correct only because answer_eval checks the original question | Instruct the rewriter to keep every country, product and entity |
| Single expected-page lists under-count | Customs Manual p17 also states the Let Export Order rule but is not in Q08's expected pages. It was not added afterwards, to avoid tuning the test to the results. | Have several annotators list all valid pages |
| Small test set | 15 questions; embedding differences of 0.02–0.04 are not statistically meaningful | 50+ questions covering every chapter |
| Some source material is outdated or unverified | RoDTEP FAQ from 2021; Customs Manual copy from a third-party site | Use the latest DGFT/CBIC publications and add the RoDTEP notifications |
| Partial coverage of FTP and HBP | Only chapters 1, 2, 4 and 5 are included | Add the remaining chapters (EOU/SEZ, deemed exports, status holders) |

## Files

| File | Purpose |
| --- | --- |
| `app/ingest.py` | Load PDFs, tag document and part, chunk, embed, build FAISS |
| `app/embeddings.py` | Embedding model from `config.yaml` (model, query prefix, normalization) |
| `app/chunking_strategies.py` | Chunking strategies (semantic, token_based, recursive, agentic) |
| `app/agent.py`, `app/graph.py` | LangGraph workflow and state |
| `app/evaluation.py` | Search metrics, ROUGE, LLM judges |
| `app/main.py` | Interactive CLI with per-answer evaluation scores |
| `compare_retrieval.py` | Embedding and chunking experiments |
| `run_evaluation.py` | Full test-set evaluation |
| `evaluation_questions.json` | 15 questions: reference answers and expected pages, 2 out of scope |
| `results/` | Experiment log, raw JSON results, final evaluation tables |
