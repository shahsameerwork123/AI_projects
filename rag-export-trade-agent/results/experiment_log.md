# Experiment Log

Raw numbers collected while building the project. Used to write PROJECT_REPORT.md.

## Run 1 — Baseline (original project settings)

- Date: 2026-12-18
- Embedding model: `all-MiniLM-L6-v2` (384 dim)
- Chunking: `semantic` (RecursiveCharacterTextSplitter with sentence-aware separators), chunk_size 1000, overlap 200 characters
- top_k: 3

| Item | Value |
| --- | --- |
| PDFs | 9 (4 documents) |
| Pages loaded | 617 |
| Chunks created | 2191 |
| Avg / min / max chunk size | 832 / 23 / 999 characters |

### Manual smoke test

| Question | Result | Sources retrieved |
| --- | --- | --- |
| What documents are required to obtain an IEC? | Correct. Cited Para 2.08(c) HBP 2023: cancelled cheque or bank certificate, address proof | FTP Ch2 p5, HBP Ch2 p5 |
| What is the export obligation period under the EPCG scheme? | Correct. 6 years from date of issue (Para 5.01(b) FTP), plus block-wise EO detail from HBP Para 5.13 | FTP Ch5 p3-4, HBP Ch5 p7 |
| What is the import duty on steel in the USA? (out of scope) | Correctly refused: "This is not covered in the provided trade policy documents." | Customs Manual p89, p190; HBP Ch2 p21 (irrelevant, still listed) |

Observation: on out-of-scope questions the irrelevant sources are still shown — to be handled by the answer evaluation node.

## Run 2 — Embedding model comparison (assignment task 3)

- Date: 2026-12-18
- Script: `python compare_retrieval.py --models all-MiniLM-L6-v2 BAAI/bge-small-en-v1.5 BAAI/bge-small-en-v1.5+prefix --strategies semantic`
- Fixed for all runs: `semantic` chunking 1000/200 (2191 chunks), top_k = 3, normalized embeddings (cosine), 13 answerable questions from `evaluation_questions.json`
- Raw data: `results/retrieval_comparison.json` (first 2-model run), `results/retrieval_comparison_embeddings.json` (3-way run)
- Relevance rule: a retrieved chunk is relevant if its (file, page) is in the question's `relevant_sources`

| Setup | MRR | Precision@3 | Recall@3 | NDCG@3 |
| --- | ---: | ---: | ---: | ---: |
| all-MiniLM-L6-v2 (old) | 0.718 | 0.359 | 0.692 | 0.731 |
| bge-small-en-v1.5, no prefix | 0.654 | 0.308 | 0.654 | 0.684 |
| **bge-small-en-v1.5 + query prefix (selected)** | **0.718** | **0.359** | **0.731** | **0.751** |

Per-question MRR:

| ID | Question (short) | MiniLM | bge | bge + prefix |
| --- | --- | ---: | ---: | ---: |
| Q01 | IEC documents | 1.00 | 1.00 | 1.00 |
| Q02 | IEC annual update | 1.00 | 1.00 | 1.00 |
| Q03 | EPCG export obligation | 1.00 | 0.50 | 1.00 |
| Q04 | What EPCG allows to import | 1.00 | 0.00 | 0.50 |
| Q05 | AA import validity | 1.00 | 1.00 | 1.00 |
| Q06 | AA EO period | 1.00 | 1.00 | 1.00 |
| Q07 | Customs documents for export | 0.00 | 0.00 | 0.00 |
| Q08 | Let Export Order | 0.00 | 0.00 | 0.00 |
| Q09 | Brand rate drawback time limit | 1.00 | 1.00 | 1.00 |
| Q10 | What is RoDTEP | 1.00 | 0.50 | 0.50 |
| Q11 | RoDTEP ineligible exports | 0.00 | 0.50 | 0.33 |
| Q12 | Diamond Imprest Authorisation | 0.33 | 1.00 | 1.00 |
| Q13 | Mandatory export documents | 1.00 | 1.00 | 1.00 |

### Findings

1. **bge without its query prefix lost to MiniLM** (MRR 0.654 vs 0.718). It ranked chapter title / first pages (e.g. FTP Ch5 p1, HBP Ch5 p1) above the answer page. BGE v1.5 is trained with the instruction "Represent this sentence for searching relevant passages: " on short queries.
2. **With the prefix, bge ties or beats MiniLM on all 4 metrics** (Recall +0.04, NDCG +0.02) and fixes two questions MiniLM missed completely (Q11, Q12). It is worse at rank 1 on Q04 and Q10, but still finds the right page at rank 2.
3. **Both models fail Q07 and Q08.**
   - Q07: rank 1 for both models is Customs Manual p29, a page that contains only the chapter title "Procedure for Clearance of Imported and Export Goods". Tiny title-only chunks (smallest chunk is 23 characters) attract short questions. This is a chunking problem -> addressed in the chunking experiment.
   - Q08: both models rank an HBP Ch4 page first (p44 for MiniLM, p25 for bge) and then Customs Manual pages about export procedure (p47, p177, p179), but not p31/p41 where the Let Export Order rule is stated. "Let Export Order" appears on many Customs Manual pages, so the specific answer page is hard to rank first.
4. Caveat: 13 questions is a small set; a 0.02-0.04 difference is a weak signal, not proof.

### Decision

Selected **BAAI/bge-small-en-v1.5 with the query prefix** (in `config.yaml`):
- equal or better than the old model on every metric, and finds answers the old model missed (Q11, Q12);
- same size (384 dimensions) and speed as MiniLM, free and local, no API cost;
- the no-prefix run shows that *how* a model is used (its query instruction) matters as much as *which* model is used.

Implementation: `app/embeddings.py` builds the model from `config.yaml` (`model_name`, `query_prefix`, `normalize`) and is used by ingestion, the agent and the experiment, so documents and questions are always embedded consistently. The prefix is added to questions only.

### Smoke test after switching to bge-small + prefix (re-ingested, 2191 chunks)

| Question | Result | Sources retrieved |
| --- | --- | --- |
| What documents are required to obtain an IEC? | Correct, Para 2.08(c) HBP | HBP Ch2 p5, FTP Ch2 p5 (exact pages) |
| What is the export obligation period under the EPCG scheme? | Correct (6 years) + extension rules | Customs Manual p224, HBP Ch5 p1, p10 — FTP Ch5 p3 (Para 5.01(b), the primary rule) no longer in top 3 |
| What is the import duty on steel in the USA? | Correctly refused | Customs Manual p89, p193; HBP Ch2 p16 (irrelevant) |

Observation: answer quality held, but the EPCG question shows retrieval is sensitive to wording (the test-set phrasing, Q03, still ranks FTP Ch5 p3 first). HBP Ch5 p1 (chapter title page) appears again. Motivates the query-rewrite retry in the LangGraph workflow.

## Run 3 — Chunking strategy comparison (assignment task 4)

- Date: 2026-12-18
- Script: `python compare_retrieval.py --models BAAI/bge-small-en-v1.5+prefix --strategies semantic token_based`
- Fixed: embedding model bge-small-en-v1.5 + query prefix, top_k = 3, same 13 answerable questions
- Raw data: `results/retrieval_comparison_chunking.json`

| Strategy | Splitter | Chunk size | Overlap | Chunks | Avg / min / max chars | MRR | Precision@3 | Recall@3 | NDCG@3 |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| **semantic (selected)** | RecursiveCharacterTextSplitter, separators: section, paragraph, line, sentence, word | 1000 characters | 200 characters | 2191 | 832 / 23 / 999 | **0.718** | **0.359** | **0.731** | **0.751** |
| token_based | TokenTextSplitter (tiktoken cl100k_base) | 512 tokens | 128 tokens | 1165 | 1600 / 26 / 2671 | 0.397 | 0.205 | 0.500 | 0.433 |

Per-question MRR:

| ID | Question (short) | semantic | token_based |
| --- | --- | ---: | ---: |
| Q01 | IEC documents | 1.00 | 1.00 |
| Q02 | IEC annual update | 1.00 | 0.33 |
| Q03 | EPCG export obligation | 1.00 | 1.00 |
| Q04 | What EPCG allows to import | 0.50 | 0.50 |
| Q05 | AA import validity | 1.00 | 0.00 |
| Q06 | AA EO period | 1.00 | 0.00 |
| Q07 | Customs documents for export | 0.00 | 0.00 |
| Q08 | Let Export Order | 0.00 | 0.00 |
| Q09 | Brand rate drawback time limit | 1.00 | 1.00 |
| Q10 | What is RoDTEP | 0.50 | 0.00 |
| Q11 | RoDTEP ineligible exports | 0.33 | 0.33 |
| Q12 | Diamond Imprest Authorisation | 1.00 | 1.00 |
| Q13 | Mandatory export documents | 1.00 | 0.00 |

### Findings

1. **semantic is better on every metric** (MRR 0.718 vs 0.397, Recall 0.731 vs 0.500). token_based never beats semantic on any question and scores lower on 5 of 13 (Q02, Q05, Q06, Q10, Q13); 4 of them drop to MRR 0 (Q05, Q06, Q10, Q13), Q02 drops to 0.33.
2. **Why token_based loses:**
   - Its chunks are about twice as large (avg 1600 vs 832 chars). One chunk mixes several FTP/HBP paragraphs, so its single vector is a blend of topics and matches a specific question less sharply. Precise rules like "validity 12 months" (Q05) and "EO period 18 months" (Q06) sit inside long mixed chunks.
   - It cuts at a fixed token count, ignoring sentence and paragraph boundaries, so a rule can be split across two chunks.
   - Likely also: bge-small reads at most 512 of its own (WordPiece) tokens. A 512-token tiktoken chunk is often longer than that in WordPiece tokens, so the end of the chunk may be truncated and never embedded. (Not measured separately.)
3. Q07 and Q08 fail with both strategies. Q07 again ranks the title-only Customs Manual p29 first with both — chunking size alone does not fix title pages (a minimum-chunk-length filter would; listed as a future improvement, not done).

### Decision

Selected **semantic chunking, 1000 characters / 200 overlap** for the final agent:
- clearly better retrieval on all 4 metrics;
- paragraph/sentence-aware splitting suits FTP and HBP, which are written as numbered paragraphs (4.39, 4.40, ...), so one chunk tends to hold one rule;
- smaller chunks also give the LLM a more focused context and cite pages more precisely.

`config.yaml` and `vectorstore/` already use this setup (semantic + bge-small + prefix), so no re-ingestion was needed.

## Run 4 — Answer metrics sanity check (assignment task 6)

- Date: 2026-12-18
- Metrics in `app/evaluation.py` part 2: ROUGE-1/2/L (hand-written), Grounding % and FP % (LLM judge splits the answer into claims and checks each against the retrieved context), Relevance 0/1 (LLM judge; also flags wrong refusals). Judge: gpt-4.1-mini, temperature 0.

### ROUGE alone (offline, reference = Q05 style sentence)

| Answer | R-1 | R-2 | R-L |
| --- | ---: | ---: | ---: |
| identical | 1.00 | 1.00 | 1.00 |
| same facts, reworded | 0.59 | 0.41 | 0.49 |
| wrong number (18 instead of 12 months) | 0.95 | 0.89 | 0.95 |
| same words, shuffled | 1.00 | 0.11 | 0.35 |
| unrelated | 0.00 | 0.00 | 0.00 |

### Full answer metrics on Q05 (real retrieved context: HBP Ch4 p21, HBP Ch2 p7, HBP Ch4 p54)

| Answer | Grounding % | FP % | Relevance | R-L | Judge's reason (short) |
| --- | ---: | ---: | ---: | ---: | --- |
| correct (12 months) | 100 | 0 | 1 | 0.72 | states 12 months, as in Para 4.39(a) |
| wrong number (18 months) | 0 | 100 | 0 | 0.70 | context says 12 months, not 18 |
| wrong refusal ("not covered") | 100 | 0 | 0 | 0.06 | context clearly contains the answer |

### Findings

1. ROUGE measures wording, not truth: a wrong time limit scores almost as high as the correct one (R-L 0.70 vs 0.72). For trade rules where one number changes the answer, a grounding/hallucination check is essential.
2. Grounding % and FP % catch invented or changed facts; Relevance catches wrong refusals. Each metric covers a different failure mode, so the graph uses them together.
3. A correct refusal makes no claims, so grounding = 100 / FP = 0 by design; whether refusing was right is decided by Relevance.

## Run 5 — LangGraph workflow with evaluation + retry (assignment tasks 5, 6, 7)

- Date: 2026-12-18
- Graph: retrieve -> search_eval -> [fail: rewrite_query -> retrieve, max 2 retries] -> generate -> answer_eval -> [fail: strict-prompt regenerate, max 1 retry] -> finalize
- Thresholds (config.yaml): precision >= 0.33, MRR >= 0.5, grounding >= 80%, FP <= 10%, relevance = 1
- Live search_eval: LLM judges each retrieved chunk relevant/not -> precision, MRR, NDCG. Best retrieval across attempts is kept.

### 5a. First run (sub-step 8.2) — problems found

| Question | Path | Result |
| --- | --- | --- |
| IEC documents | search PASS (P 0.33, MRR 1.0) -> answer PASS (G 100, FP 0, Rel 1) | Correct |
| Let Export Order | search FAIL -> rewrite "...Shipping Bill conditions **Foreign Trade Policy 2023**" -> FTP pages -> search judged PASS -> answer "not covered" | **Wrong refusal**: rewrite steered to the wrong document; chunk judge too lenient (passed FTP Ch1 p3) |
| USA steel duty | search FAIL x3 (2 rewrites) -> refusal -> answer FAIL (Rel 0) -> strict retry -> FAIL -> returned with warning | Correct refusal but **judged as failure** (relevance prompt mixed "helpful?" with "was refusing right?") |

### Fixes (sub-step 8.3)

1. Rewrite prompt: never add document names/abbreviations/years; use official terms for the thing asked + related rulebook terms; sees all earlier queries.
2. Pure refusals (says "not covered", zero factual claims) judged by one question: "does the context contain the answer?" -> no = correct refusal (1), yes = wrong refusal (0).
3. Chunk judge made strict: relevant only if the chunk STATES the asked rule/fact; titles, contents, same-topic mentions = not relevant.
4. Sources hidden for any pure refusal; judge reason and unsupported claims printed on every answer check.

### 5b. Re-run after fixes (sub-step 8.4)

| Question | Search (attempts) | Answer (attempts) | Result |
| --- | --- | --- | --- |
| IEC documents | P 0.33, MRR 1.00, NDCG 1.00 (1) | G 100%, FP 0%, Rel 1 (1) | PASSED, correct, Para 2.08(c) HBP p5 |
| Let Export Order | attempt 1: P 0.00 FAIL -> rewrite "criteria and timing for issuance of Let Export Order during Shipping Bill processing, role of Customs Officer in export clearance, examination and verification of export goods..." -> attempt 2: Customs Manual p31, p17, p173: P 0.67, MRR 1.00 PASS (2) | G 100%, FP 0%, Rel 1 (1) | PASSED, **now correct**: LEO given after verification of assessment and examination (if warranted), no discrepancies (Customs Manual p17/p31) |
| USA steel duty | P 0.00 on all 3 attempts (3) | G 100%, FP 0%, Rel 1 "Correct refusal" (1) | PASSED, refusal, no sources listed, no wasted answer retry |

### Findings

1. The search retry turned a wrong refusal into a correct, grounded answer (Let Export Order): retrieval precision 0.00 -> 0.67.
2. The evaluator nodes exposed real prompt-design bugs (rewrite steering, lenient chunk judge, refusal judging) that a plain retrieve->generate pipeline would never reveal.
3. Limitation: the rewriter dropped "USA" from the steel question (searched for Indian steel duty). The final answer was still right because answer_eval checks against the ORIGINAL question, but rewrites can drift; future fix: instruct it to keep all countries/products/entities.
4. Limitation: Customs Manual p17 also states the Let Export Order rule but is not in the test set's relevant pages for Q08 (p31, p41). Not added after the fact, to avoid tuning the test to the results; single relevant-page lists can under-count valid retrievals.

## Run 6 — Full evaluation, all 15 questions through the LangGraph workflow (sub-step 9.2)

- Date: 2026-12-18
- Script: `python run_evaluation.py` (test mode: search_eval uses the expected pages, answer_eval adds ROUGE)
- Full tables: `results/final_evaluation.md`; everything incl. answers and traces: `results/final_evaluation.json`

### Headline numbers

| Metric | First attempt | Final (after retries) | Assignment good value |
| --- | ---: | ---: | --- |
| Precision@3 | 0.36 | 0.38 | >0.8 |
| Recall@3 | 0.73 | 0.77 | >0.7 |
| MRR | 0.72 | 0.85 | >0.8 |
| NDCG@3 | 0.75 | 0.87 | >0.8 |
| Grounding % | 97% | 99% | >80% |
| FP % | 3% | 1% | <10% |
| Relevance | 1.00 | 1.00 | 1 |
| ROUGE-1 / 2 / L | 0.68 / 0.51 / 0.54 | 0.68 / 0.51 / 0.54 | >0.5 / >0.3 / >0.4 |

- Correct behaviour 15/15 (answered all 13 answerable, refused both out-of-scope); passed all checks 14/15; wrong refusals 0/13.
- Search retries on Q07, Q08, Q11, Q14, Q15; answer retries on Q02, Q03. Avg 8.7 s per question.
- Retries lifted MRR 0.72 -> 0.85 and NDCG 0.75 -> 0.87 (both cross the assignment's good value).
- Precision stays ~0.36: with top_k = 3 and usually ONE expected page per question, the realistic maximum is 0.33-0.67; the 0.8 target would need several relevant pages per question or top_k = 1.

### Case notes

1. **Q02 / Q03 — citation hallucination caught.** Facts correct, paragraph numbers invented: Q02 cited "Para 2.07" (IEC rule is Para 2.05; 2.07 is Principles of Restrictions), Q03 cited "Para 5.04(b)" (EPCG obligation is Para 5.01(b)). Grounding judge flagged exactly those claims (Q02 83% -> retry 80%, FP 20% -> returned with warning; Q03 67% -> retry 100%).
   - Caveat: Q03's final answer still says 5.04(b) but the judge passed it on the second check -> the LLM judge is not fully consistent.
   - Likely cause: FTP Ch2 p5 holds Paras 2.04-2.07; chunking can separate a paragraph number from its text, so the LLM picks a nearby number. Future fix: store the paragraph number as chunk metadata during ingestion.
2. **Q07 — correct but incomplete, caught only by ROUGE.** All 3 searches missed Customs Manual p11 (title-only p29 ranked first again). Answer listed "Shipping Bill + other related documents" (from p31) instead of the 3-document list. Grounding 100% / relevance 1 (nothing false), but ROUGE-L 0.19, the lowest score. Grounding detects invented facts; ROUGE (vs a reference) detects missing ones.
3. **Q08 / Q11 — search retry worked.** Both failed the first search and passed after a query rewrite (final MRR 1.00).
4. **Q14 / Q15 — out of scope.** Search failed on all 3 attempts as expected, then a correct refusal, no sources shown. ROUGE 1.00 because the reference answer is the refusal sentence.
