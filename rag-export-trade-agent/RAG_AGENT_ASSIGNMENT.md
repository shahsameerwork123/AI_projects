# Assignment: Domain-Specific RAG Agent With LangGraph Evaluation

## Project Goal

Build a new RAG-based agent for a completely different knowledge base than the current fitness/nutrition project. Your agent must ingest domain-specific documents, retrieve relevant context, generate answers, evaluate search quality, evaluate answer quality, and use LangGraph retry logic when quality falls below defined thresholds.

Each student must build the project assigned to them in the [Student Project Assignment](#student-project-assignment) table at the end of this document.

## Project Scope: Backend Only

Follow the same pattern as this repository for your assigned project:

```text
Documents -> Chunking -> Embeddings -> FAISS Vector Store -> LangGraph (Retrieve -> Generate) -> Answer With Sources
```

- Build the backend RAG application only: the `app/` package, run from the terminal with `python app/ingest.py <strategy>` and `python -m app.main`.
- A Streamlit UI (`streamlit_app.py`) is not required and earns no marks.
- Deployment (Railway, `Procfile`, `railway.json`, `start.sh`) is not required and earns no marks.

Spend your time on the knowledge base, retrieval quality, evaluation, and retry logic.

## Learning Outcomes

By completing this project, you will practice:

- Building a RAG agent for a new domain and knowledge base.
- Changing and comparing embedding models.
- Applying different chunking strategies.
- Implementing search evaluation metrics.
- Implementing answer evaluation metrics.
- Designing LangGraph workflows with evaluator nodes, thresholds, and retry paths.
- Reporting measurable improvements using experiments.

## Required Tasks

### 1. Create A New Knowledge Base

Replace the existing fitness/nutrition documents with documents for your assigned use case.

Requirements:

- Use at least 3 documents.
- Documents may be PDFs, Markdown files, text files, or web-exported documentation.
- Your documents must be relevant to your assigned domain.
- Add a short note in your submission explaining what documents you used and why.

Do not use the original fitness/nutrition knowledge base as your final project knowledge base.

### 2. Build A Domain-Specific Agent

Update the agent behavior for your assigned use case.

Your agent should:

- Answer questions only from the provided knowledge base.
- Mention when the answer is not supported by retrieved context.
- Return useful source/context references where possible.
- Be adapted to your domain, not just renamed.

Examples:

- A legal policy assistant should answer using policy/legal documents.
- A travel assistant should answer using travel guides, itineraries, and rules.
- A product support assistant should answer using manuals and FAQs.

### 3. Change The Embedding Model

Change the embedding model used in the project.

You must:

- Replace the current embedding model with another embedding model.
- Document the old model and new model.
- Explain why you selected the new model.
- Compare retrieval quality before and after the change using at least 3 test questions.

Suggested options:

- OpenAI embedding model
- Hugging Face sentence-transformer model
- Google embedding model
- Cohere embedding model
- Any other suitable embedding model supported by your stack

### 4. Change The Chunking Strategy

Implement or configure a different chunking strategy from the original project.

You may use one or more of:

- Fixed-size chunking
- Recursive character chunking
- Semantic chunking
- Markdown/header-based chunking
- Sentence-based chunking
- Parent-child chunking

You must compare at least 2 strategies and report:

- Chunk size
- Chunk overlap
- Number of chunks created
- Retrieval quality difference
- Which strategy you selected for the final agent and why

### 5. Add Search Evaluation

Implement search evaluation as LangGraph node(s). These nodes should evaluate the retrieved documents before answer generation or before final response approval.

Required search metrics:

| Metric | Question Answered | Range | Good Value | Use Case |
| --- | --- | --- | --- | --- |
| MRR | How fast do we find the first relevant document? | 0-1 | >0.8 | First result quality |
| MAP | Overall ranking quality across all relevant documents? | 0-1 | >0.7 | Complete ranking |
| Precision | What percent of retrieved documents are relevant? | 0-1 | >0.8 | Retrieval accuracy |
| Recall | What percent of relevant documents did we find? | 0-1 | >0.7 | Retrieval completeness |
| F1 | Balance of precision and recall? | 0-1 | >0.7 | Overall retrieval |
| NDCG | Ranking quality with position weighting? | 0-1 | >0.8 | Position-aware ranking |

Minimum requirement:

- Implement at least 3 search metrics.
- At least one metric must evaluate ranking order, such as MRR, MAP, or NDCG.

### 6. Add Answer Evaluation

Implement answer evaluation as LangGraph node(s). These nodes should evaluate the generated answer before returning it to the user.

Required answer metrics:

| Metric | Question Answered | Range | Good Value | Use Case |
| --- | --- | --- | --- | --- |
| ROUGE-1 | Word overlap using unigrams? | 0-1 | >0.5 | Basic text matching |
| ROUGE-2 | Phrase overlap using bigrams? | 0-1 | >0.3 | Phrase-level matching |
| ROUGE-L | Longest common subsequence? | 0-1 | >0.4 | Structural similarity |
| Fuzzy | String similarity with typo tolerance? | 0-100 | >70 | Typo-tolerant matching |
| Grounding % | What percent of sources support the answer? | 0-100 | >80% | Source relevance |
| TP % | What percent of claims are supported? | 0-100 | >90% | Factual accuracy |
| FP % | What percent of claims are hallucinated? | 0-100 | <10% | Hallucination detection |
| Relevance | Is the answer direct and helpful? | 0 or 1 | 1 | Answer helpfulness |

Minimum requirement:

- Implement at least 3 answer metrics.
- At least one metric must check grounding or hallucination risk.

### 7. Use LangGraph Nodes With Retry And Threshold Strategy

Your final workflow must use LangGraph.

Minimum graph design:

```text
User Question
    -> Retrieve Documents
    -> Search Evaluation
    -> Generate Answer
    -> Answer Evaluation
    -> Decision Node
        -> If passed: Final Answer
        -> If failed: Retry With Improved Retrieval Or Prompt
```

Required retry behavior:

- Define thresholds for your selected search and answer metrics.
- If search score is below threshold, retry retrieval with one change.
- If answer score is below threshold, retry generation with one change.
- Limit retries to avoid infinite loops.
- Include the final evaluation scores in logs or console output.

Example threshold strategy:

```text
If precision < 0.8:
    increase top_k or rewrite query, then retrieve again

If MRR < 0.8:
    try reranking or query expansion

If grounding < 80:
    regenerate answer with stricter source-only instruction

If FP percentage > 10:
    reject unsupported claims and regenerate
```

### 8. Build A Test Set

Create a small evaluation dataset for your use case.

Minimum:

- 10 test questions.
- Expected answer or reference answer for each question.
- Relevant document IDs or source names for each question.
- At least 2 questions where the answer should not be available in the knowledge base.

You may store this as:

- `evaluation_questions.json`
- `evaluation_questions.yaml`
- `evaluation_questions.csv`
- Markdown table

### 9. Final Report

Submit a short project report in Markdown.

Your report must include:

- Assigned use case.
- Knowledge base description.
- Embedding model comparison.
- Chunking strategy comparison.
- LangGraph workflow diagram or text flow.
- Search evaluation results.
- Answer evaluation results.
- Retry strategy explanation.
- 3 example questions with final answers and evaluation scores.
- Limitations and future improvements.

## Suggested Folder Structure

You may keep the existing project structure, but your final submission should be easy to review.

Suggested structure:

```text
project/
  app/
    agent.py
    graph.py
    ingest.py
    chunking_strategies.py
    evaluation.py
  data/
    docs/
  evaluation_questions.json
  config.yaml
  PROJECT_REPORT.md
  README.md
```

## Submission Checklist

- New domain-specific knowledge base added.
- Agent answers questions for the assigned use case.
- Embedding model changed and compared.
- At least 2 chunking strategies compared.
- LangGraph workflow implemented.
- Search evaluation node added.
- Answer evaluation node added.
- Retry and threshold strategy implemented.
- Evaluation dataset with at least 10 questions added.
- Final Markdown report completed.
- Code runs without errors.

## Grading Rubric

| Area | Marks |
| --- | ---: |
| New knowledge base and domain adaptation | 15 |
| Embedding model change and comparison | 10 |
| Chunking strategy implementation and comparison | 10 |
| LangGraph workflow design | 15 |
| Search evaluation metrics | 15 |
| Answer evaluation metrics | 15 |
| Retry and threshold strategy | 10 |
| Test set and final report quality | 10 |
| Total | 100 |

## Student Project Assignment

Each student has a unique project. Find your row by the part of your email address before the `@`.

The knowledge base column lists the kind of documents to collect. You may use the equivalent official documents for your own country, but the project domain must stay as assigned. Use only publicly available documents.

| # | Student (email username) | Assigned Project | Knowledge Base To Build | Why RAG Fits |
| ---: | --- | --- | --- | --- |
| 1 | vinayagasush3 | Income tax filing and deductions assistant | Official tax return instructions, deduction and exemption guides, tax department FAQs and circulars | Limits and rules change every year, so answers must quote the current section instead of the model's memory |
| 2 | nandhini.it31 | Medication information leaflet assistant | Patient information leaflets or drug labels for 10+ common medicines, an essential medicines list | Dosage, side-effect, and interaction facts must come directly from the approved leaflet |
| 3 | jyotisinha0526 | Traffic rules and motor vehicle law assistant | Motor vehicle act and rules, driving licence handbook, traffic fine schedules | Penalties and licence rules are exact legal values spread across long documents |
| 4 | manazir007 | Building code and fire safety compliance assistant | Building code extracts, fire safety norms, local building bye-laws | Compliance questions need clause-level citations from dense technical standards |
| 5 | Johnfelix.yesuraj | Consumer rights and grievance redressal assistant | Consumer protection act, complaint filing guides, consumer commission FAQs, e-commerce consumer rules | Users need procedures, time limits, and fees grounded in the act |
| 6 | ashokjadhav7219 | Data privacy regulation assistant | GDPR text, India's Digital Personal Data Protection Act 2023, regulator guidance notes | The answer depends on the exact article and on which law applies |
| 7 | prd140622 | Visa and immigration requirements assistant | Official visa category guides, document checklists, fee and processing-time notices for 3+ countries | Requirements differ by country and visa type, so retrieval must pick the right source |
| 8 | mdahteshamcvrce | First aid and emergency response assistant | Red Cross or WHO first aid manuals, CPR guides, guides for burns, bleeding, and choking | Safety-critical steps must be returned in the correct order from a trusted manual |
| 9 | vivekhire | Labour law and employee rights assistant | Labour acts or codes on wages, provident fund, gratuity, maternity benefit, and working hours | Entitlements depend on exact statutory thresholds and eligibility conditions |
| 10 | manisha.shegade | Patent and trademark filing assistant | Patent office manual, trademark filing guidelines, fee schedules, WIPO guides | Procedures, forms, deadlines, and fees live in long official manuals |
| 11 | bhupendernegi17 | Startup incorporation and compliance assistant | Company registration guides, startup recognition scheme documents, GST registration and annual filing checklists | Founders ask multi-step "what do I file and when" questions that span several sources |
| 12 | barnalibiswal17 | Airline passenger rights and baggage policy assistant | Aviation regulator passenger charter, conditions of carriage and baggage rules from 3+ airlines | Refund, delay compensation, and baggage limits vary by airline, so answers need source attribution |
| 13 | sagarkhanindia | SRE incident runbook and postmortem assistant | Public incident postmortems, on-call runbooks, Google SRE book chapters, Kubernetes troubleshooting docs | Engineers need the specific fix steps and past-incident precedents, not generic advice |
| 14 | abt.raja | Constitution and right-to-information assistant | Constitution text (fundamental rights, duties, directive principles), RTI act, RTI filing guides | Answers must cite the exact article or section |
| 15 | bejoysk | Competitive exam notification and syllabus assistant | Official notifications, syllabus, eligibility rules, and FAQs for 2-3 exams | Eligibility, age limits, dates, and exam patterns change each cycle and differ across exams |
| 16 | surajshetty5552 | Annual report and financial filings assistant | Annual reports or 10-K filings of 3 listed companies in the same sector | Figures and management commentary are buried in 200+ page filings and need page-level citations |
| 17 | ada.explore.learn | Workplace safety assistant | Occupational safety rules, OSHA or ILO guides, PPE and hazard-handling manuals | Safety procedures and exposure limits must be quoted exactly from the standard |
| 18 | surbhikumari524 | Sports rules and regulations assistant | Official rulebooks for 3 sports, such as the MCC Laws of Cricket and the IFAB Laws of the Game | Rule disputes are settled by the exact law and clause number |
| 19 | jayeshdusane007 | Child immunization schedule assistant | National immunization schedule, WHO vaccine position papers, vaccine FAQs for parents | Schedule, dose-gap, and catch-up answers must match the official chart exactly |
| 20 | sourabh.kale.sk | School textbook study assistant | Official textbook chapters for one subject and class, plus the syllabus and exemplar problems | A tutor must answer strictly from the prescribed textbook and point to chapter and page |
| 21 | tomar619s | Disaster preparedness and response assistant | Disaster management authority guidelines for floods, earthquakes, cyclones, and heatwaves | Do's and don'ts differ by hazard and by phase: before, during, and after |
| 22 | prashantbhopate30 | Public procurement and tender assistant | Procurement manual or financial rules, government e-marketplace seller handbook, 2-3 real tender documents | Eligibility criteria, deposits, deadlines, and evaluation terms are scattered across long tenders |
| 23 | vijayabandiwar.ai | AI regulation and responsible AI policy assistant | EU AI Act, NIST AI Risk Management Framework, national AI governance guidelines | These are new, long regulatory texts, and risk-tier answers need article citations |
| 24 | dyash29 | Agile and Scrum process assistant | Scrum Guide, Agile Manifesto and principles, a Kanban guide, one scaling framework guide | Teams ask what the guide actually says about roles, events, and artifacts |
| 25 | shahsameerwork123 | Import-export trade policy assistant | Foreign trade policy, customs procedure and duty guides, export incentive scheme handbooks | Exporters need the exact procedure, document list, and scheme conditions |

### Previous Batch Assignments (Batch 5)

These use cases are already taken. They are kept here for reference only.

| Student | Assigned Use Case |
| --- | --- |
| Chan Wei Khjan | University course policy assistant |
| Gurleen Kaur | Mental wellness resource assistant |
| Komal Patil | Personal finance FAQ assistant |
| Anived Mishra | Cybersecurity awareness assistant |
| Lalit Jain | Healthcare insurance policy assistant |
| Gurkamal Singh | HR employee handbook assistant |
| Joseph | Travel guide and itinerary assistant |
| Siddhesh Sawant | Legal rental agreement assistant |
| Karthik Balaje R | Product manual support assistant |
| Sai Sankar | Cloud computing documentation assistant |
| Bala Krishna Yenumula | Agriculture advisory assistant |
| Beadon Roy | Automobile maintenance assistant |
| Sagar Sable | Government scheme information assistant |
| Ankith Dasu | E-commerce return and refund assistant |
| Tilottama Pawar | Academic research paper assistant |
| Mini Yadav | Food safety and nutrition label assistant |
| Purnima Sambasivan | Banking compliance FAQ assistant |
| Jocelyn Jose | Environmental sustainability assistant |

## Example Questions For Students To Adapt

Each student should create their own questions, but these examples show the expected style:

- What does the policy say about eligibility?
- Which section supports this answer?
- What are the required steps for completing this process?
- What exceptions are mentioned in the documents?
- Is this claim supported by the knowledge base?
- What information is missing from the knowledge base?

## Important Rules

- Build the backend only. Do not spend time on a Streamlit UI or on deployment.
- Do not submit only prompt changes. You must modify the pipeline.
- Do not use the same knowledge base as another student.
- Do not skip evaluation. Evaluation is a core part of this assignment.
- Do not return unsupported answers as facts.
- Keep all API keys and secrets out of GitHub.

