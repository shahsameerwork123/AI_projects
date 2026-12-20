# Final Evaluation Results

Questions: 15 (13 answerable, 2 out of scope). Search metrics use the test set's expected pages (top_k = 3); answer metrics use the LLM judge (grounding, FP, relevance) and the reference answers (ROUGE).

## Per-question results

| ID | Type | P | R | MRR | NDCG | Ground. | FP | Rel | R-1 | R-2 | R-L | Search att. | Answer att. | Outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Q01 | document_list | 1.00 | 1.00 | 1.00 | 1.00 | 100% | 0% | 1 | 0.58 | 0.34 | 0.44 | 1 | 1 | answered |
| Q02 | procedure | 0.33 | 1.00 | 1.00 | 1.00 | 80% | 20% | 1 | 0.61 | 0.36 | 0.45 | 1 | 2 | answered, failed checks |
| Q03 | scheme_condition | 0.67 | 1.00 | 1.00 | 1.00 | 100% | 0% | 1 | 0.74 | 0.54 | 0.60 | 1 | 2 | answered |
| Q04 | scheme_condition | 0.33 | 1.00 | 0.50 | 0.63 | 100% | 0% | 1 | 0.80 | 0.64 | 0.65 | 1 | 1 | answered |
| Q05 | scheme_condition | 0.33 | 0.50 | 1.00 | 1.00 | 100% | 0% | 1 | 0.68 | 0.60 | 0.48 | 1 | 1 | answered |
| Q06 | scheme_condition | 0.33 | 1.00 | 1.00 | 1.00 | 100% | 0% | 1 | 0.66 | 0.49 | 0.52 | 1 | 1 | answered |
| Q07 | document_list | 0.00 | 0.00 | 0.00 | 0.00 | 100% | 0% | 1 | 0.37 | 0.10 | 0.19 | 3 | 1 | answered |
| Q08 | procedure | 0.33 | 0.50 | 1.00 | 1.00 | 100% | 0% | 1 | 0.58 | 0.29 | 0.30 | 2 | 1 | answered |
| Q09 | procedure | 0.33 | 1.00 | 1.00 | 1.00 | 100% | 0% | 1 | 0.84 | 0.64 | 0.71 | 1 | 1 | answered |
| Q10 | scheme_condition | 0.33 | 1.00 | 0.50 | 0.63 | 100% | 0% | 1 | 0.49 | 0.37 | 0.46 | 1 | 1 | answered |
| Q11 | scheme_condition | 0.33 | 0.50 | 1.00 | 1.00 | 100% | 0% | 1 | 0.52 | 0.29 | 0.38 | 2 | 1 | answered |
| Q12 | scheme_condition | 0.33 | 1.00 | 1.00 | 1.00 | 100% | 0% | 1 | 0.67 | 0.46 | 0.41 | 1 | 1 | answered |
| Q13 | document_list | 0.33 | 0.50 | 1.00 | 1.00 | 100% | 0% | 1 | 0.66 | 0.50 | 0.48 | 1 | 1 | answered |
| Q14 | out_of_scope | n/a | n/a | n/a | n/a | 100% | 0% | 1 | 1.00 | 1.00 | 1.00 | 3 | 1 | correct refusal |
| Q15 | out_of_scope | n/a | n/a | n/a | n/a | 100% | 0% | 1 | 1.00 | 1.00 | 1.00 | 3 | 1 | correct refusal |

## Search evaluation (answerable questions, ground-truth pages)

| Metric | First attempt | Final (after retries) | Threshold used | Assignment 'good value' |
| --- | ---: | ---: | --- | --- |
| precision | 0.36 | 0.38 | >= 0.33 | >0.8 |
| recall | 0.73 | 0.77 | (reported only) | >0.7 |
| mrr | 0.72 | 0.85 | >= 0.5 | >0.8 |
| ndcg | 0.75 | 0.87 | (reported only) | >0.8 |

## Answer evaluation (all questions)

| Metric | First attempt | Final (after retries) | Threshold used | Assignment 'good value' |
| --- | ---: | ---: | --- | --- |
| grounding_pct | 97% | 99% | >= 80 | >80% |
| fp_pct | 3% | 1% | <= 10 | <10% |
| relevance | 1.00 | 1.00 | = 1 | 1 |
| rouge_1 | 0.68 | 0.68 | (reported only) | >0.5 |
| rouge_2 | 0.51 | 0.51 | (reported only) | >0.3 |
| rouge_l | 0.54 | 0.54 | (reported only) | >0.4 |

## Behaviour summary

- Passed all answer checks: 14/15
- Correct behaviour (answered when answerable, refused when out of scope): 15/15
- Out-of-scope questions correctly refused: 2/2
- Wrong refusals on answerable questions: 0/13
- Search retries triggered: 5 questions ['Q07', 'Q08', 'Q11', 'Q14', 'Q15']
- Answer retries triggered: 2 questions ['Q02', 'Q03']
- Average time per question: 8.7 s
