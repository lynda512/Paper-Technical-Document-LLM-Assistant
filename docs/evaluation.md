# Evaluation

[← Back to README](../README.md)

Retrieval is benchmarked on Euro NCAP protocols; generated answers can additionally be
scored for citation accuracy and (with an OpenAI key) RAGAS metrics. Two further
experiments (boilerplate removal, spoken questions) are in [Experiments](experiments.md).

## Benchmark: Euro NCAP protocols

The benchmark covers seven Euro NCAP documents (≈230 pages): the Overall Rating, Safety
Assist, VRU, Child Occupant Protection and Far Side assessment protocols, plus the AEB
Car-to-Car and AEB LSS/VRU test protocols. The PDFs are copyrighted and not committed, so
a script fetches the exact versions the labels were written against:

```
python scripts/download_euroncap.py          # → data/raw_papers/
```

### Testset

`data/testset_euroncap.json` holds **83 questions** across all seven documents. Each
question records where its answer lives and how it is asked:

```json
{
  "id": "ncap-056",
  "question": "How is the lateral offset d calculated for the AEB motorcyclist oncoming and overtaking test paths?",
  "ground_truth": "d = d1 + d2 + half of the vehicle width (m).",
  "question_type": "lookup",
  "modality": "formula",
  "multi_section": false,
  "sources": [
    {"doc": "EuroNCAP_AEB_LSS_VRU_Test_Protocol_v4.5.1.pdf", "pages": [44],
     "section": "7.4.5 Car-to-Motorcyclist oncoming", "evidence": "d = d1 + d2 + Half of the vehicle width"},
    {"doc": "EuroNCAP_AEB_LSS_VRU_Test_Protocol_v4.5.1.pdf", "pages": [46],
     "section": "7.4.6 Car-to-Motorcyclist overtaking", "evidence": "d = d1 + d2 + Half of the vehicle width"}
  ]
}
```

| field | values (count) |
|---|---|
| `question_type` | lookup (55), paraphrase (18), acronym or code such as `CPNCO-50`, `EPTa` (10) |
| `modality` | text (53), table (15), formula (11), diagram (4) |
| `multi_section` | true for 8 questions, e.g. "How is the AEB Car-to-Car total score calculated, and what verdict does a total of 5 points receive?" |

- **Pages are 1-based PDF page numbers.** Several pages or sources on one question are
  alternatives, so finding any one of them counts as a hit. In the example above, the
  formula is printed in both scenario sections. Likewise, the `CCFhol` scenario is
  defined in both the Safety Assist and the AEB Car-to-Car protocols.
- **`multi_section` questions need several sections at once.** Each cited section is a
  required part of the answer. These questions are scored by the share of required
  pages retrieved.
- **Labels are checked, not trusted.** The `evidence` phrase must appear verbatim on
  every labelled page. `src/evaluation/testset.py` validates the schema with Pydantic.
  `scripts/check_testset.py` re-reads the PDFs and fails on any phrase missing from its
  page. It also lists other pages that contain the same phrase, so label gaps can be
  reviewed:

```
python scripts/check_testset.py   # 83 questions across 7 documents ... OK
```

## Method

`src/evaluation/run_eval.py` re-indexes the documents for each chunk size × retriever
setup. It indexes only the PDFs the testset labels refer to; other PDFs in
`--papers-dir` are ignored (and listed), so they can't add unlabelled competing pages. It
then measures whether a labelled page shows up in the top-k results
(`src/evaluation/retrieval_metrics.py`):

- **Recall@k** is a hit rate for single-section questions (any labelled page counts) and
  the share of required pages for multi-section questions.
- **MRR@k** is the reciprocal rank of the first labelled page.
- **NDCG@k** also rewards rank: a single-section question scores 1.0 when a labelled page
  is ranked first, and a multi-section question when all of its required pages fill the
  top ranks.
- **Precision@k** is reported but is capped near 0.2 at k = 5, because most questions
  have a single correct page.

```
python -m src.evaluation.run_eval --testset data/testset_euroncap.json --k 5
```

Next to the summary CSV (`--out`, default `results.csv`), each run writes
`*_per_question.csv` (every question's scores, so misses can be inspected) and
`*_breakdown.csv` (metrics per question type, modality and single- vs multi-section).
Restrict the sweep with `--chunk-sizes 1024` or `--retrievers dense hybrid`. The three
setups are:

- `dense`: Qdrant cosine search on MiniLM embeddings
- `hybrid`: dense top-20 + BM25 top-20, fused with RRF
- `hybrid+rerank`: hybrid, with the fused pool re-scored by the MiniLM cross-encoder

## Results (k = 5)

> **These results predate the chunker fix.** They were measured with a chunker that cut
> text at fixed character counts, so about three quarters of chunks ended mid-word. The
> chunker now splits at paragraph, line, sentence and word boundaries. Every number on
> this page needs a re-run.

83 questions, PDFs cleaned of boilerplate (the default):

| chunk_size | retriever | precision@5 | recall@5 | mrr@5 | ndcg@5 |
|---|---|---|---|---|---|
| 256  | dense         | 0.183 | 0.795 | 0.680 | 0.701 |
| 256  | hybrid        | 0.195 | 0.861 | 0.727 | 0.748 |
| 256  | hybrid+rerank | 0.217 | **0.940** | 0.824 | 0.841 |
| 512  | dense         | 0.169 | 0.747 | 0.645 | 0.665 |
| 512  | hybrid        | 0.202 | 0.880 | 0.711 | 0.747 |
| 512  | hybrid+rerank | 0.207 | 0.916 | 0.828 | 0.839 |
| 1024 | dense         | 0.176 | 0.777 | 0.645 | 0.670 |
| 1024 | hybrid        | 0.202 | 0.892 | 0.742 | 0.762 |
| **1024** | **hybrid+rerank** | **0.210** | **0.916** | **0.843** | **0.848** |

**Findings**

- **Hybrid + reranking wins at every chunk size.** Compared with dense search, recall@5
  rises by 0.14–0.17 and MRR@5 by 0.14–0.20. Dense search misses the correct page for
  about 1 question in 4 to 5; the full pipeline misses it for about 1 in 12. This is why
  hybrid + reranking is the default.
- **BM25 and the reranker each contribute.** Adding BM25 to dense lifts recall by
  0.07–0.13. The reranker then mainly improves ordering: MRR rises by 0.10–0.12 over
  hybrid, which puts the right page at rank 1 noticeably more often.
- **Chunk size matters little once the reranker is on.** 256 has the best recall (0.940)
  and 1024 has the best MRR (0.843). The recall gap is 2 questions, which is within noise
  (see caveats). 1024 stays the default: it ranks the answer highest, and the earlier
  47-question run also favoured it.
- **NDCG@5 confirms the ranking.** It tracks MRR closely, since most questions need one
  page. Where it adds information is on multi-section questions: hybrid + reranking
  reaches 0.54–0.65 there, against 0.32–0.39 for dense search, but still far below its
  0.86–0.88 on single-section questions.

An earlier 47-question version of this testset, run before boilerplate removal, gave the
same ranking of setups (hybrid+rerank at 1024: recall@5 0.947, MRR@5 0.824).

## Breakdowns

Recall@5 / MRR@5 at chunk size 1024 (all sizes are in `*_breakdown.csv`):

| group (n) | dense | hybrid | hybrid+rerank |
|---|---|---|---|
| *question type* | | | |
| lookup (55)     | 0.745 / 0.602 | 0.873 / 0.701 | **0.909 / 0.830** |
| paraphrase (18) | 0.806 / 0.682 | 0.944 / 0.814 | **0.944 / 0.889** |
| acronym (10)    | 0.900 / 0.808 | 0.900 / 0.833 | **0.900 / 0.833** |
| *modality* | | | |
| text (53)       | 0.783 / 0.663 | 0.925 / 0.774 | **0.943 / 0.854** |
| table (15)      | 0.767 / 0.532 | 0.833 / 0.647 | **0.900 / 0.900** |
| formula (11)    | 0.682 / 0.582 | 0.773 / 0.621 | **0.773 / 0.705** |
| diagram (4)     | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 0.875 |
| *scope* | | | |
| single-section (75) | 0.813 / 0.665 | 0.933 / 0.741 | **0.947 / 0.850** |
| multi-section (8)   | 0.438 / 0.450 | 0.500 / 0.750 | **0.625 / 0.781** |

- **Paraphrased questions are not harder.** Hybrid + reranking reaches recall 0.94–1.0
  on them at every chunk size. The gain does not depend on reusing the documents'
  wording.
- **Tables gain most from reranking.** MRR on table questions rises from 0.53 (dense) to
  0.90. Flattened table text embeds poorly, but the cross-encoder reads it well enough to
  rank it first.
- **Formulas are the weakest modality, and they depend on chunk size.** At 256, hybrid +
  reranking finds every formula page (recall 1.0). At 1024 it finds 0.77. A formula is a
  short line among symbol definitions, so a large chunk dilutes it. Two formula questions
  (the COP installation score and the VRU correction factor) are found at 256 but missed
  at 1024.
- **Multi-section questions are the clear gap.** Hybrid + reranking retrieves every
  required section for only 2–4 of the 8 questions. For the rest it finds one of two
  sections, for recall 0.63–0.75. Top-k retrieval of a single question cannot cover two
  distant sections. This calls for query decomposition: one retrieval per sub-question.
- **Acronym and code questions don't benefit from the reranker.** At chunk size 512,
  their recall drops from 0.900 (hybrid) to 0.800 (hybrid+rerank). The MS MARCO
  cross-encoder was trained on web search, and it pushes down chunks that define scenario
  codes like `CPNCO-50`. A reranker fine-tuned on this domain would help here.
- **Diagram questions are too few (4) to compare.** All four are found by every setup.
- **Missed by every setup at every chunk size:** the Lane Support Systems score split (a
  table, which points to table extraction on that page) and the acceleration filter in
  the AEB Car-to-Car protocol.

## Caveats

- One question is worth about 0.012 overall recall, but 0.09–0.25 within a small group
  (acronym, formula, diagram, multi-section). The gap between dense and hybrid+rerank
  (11–14 questions) is solid. Differences of a few hundredths between chunk sizes, or
  within small groups, are noise.
- The questions were written from the PDF text, not collected from real users.
- The results come from a single run on CPU. The pipeline is deterministic: a repeat run
  reproduced every number. The reranker adds about 200–400 ms per query, which is small
  next to local LLM generation.

## Citation accuracy

Retrieval metrics show whether the right page reached the LLM. Citation accuracy checks
whether the answer then **cites** it. With `--with-citations`, every question is answered
by the configured local LLM (see [Configuration](../README.md#configuration)), and the
`[Source: …, Page: …]` / `[Table: …, Page: …]` labels in the answer are parsed back into
pages (`src/evaluation/citations.py`) and compared with the testset labels:

```
python -m src.evaluation.run_eval --testset data/testset_euroncap.json --k 5 \
  --chunk-sizes 1024 --retrievers hybrid+rerank --with-citations
```

| metric | meaning |
|---|---|
| `citation_accuracy` | share of cited pages that are labelled answer pages, averaged over answers that cite anything |
| `cited_share` | share of answers that cite at least one page |
| `citations_in_context` | share of cited pages that were actually among the retrieved passages; the rest were made up by the model |
| `llm_errors` | answers that failed at the LLM; they are flagged rather than scored as "cites nothing" |

Per-question answers and scores go to `*_per_question.csv`. Answering takes 1–3 minutes
per question on a laptop, so restrict the sweep to one setup as above. A run stops after
3 consecutive LLM failures and keeps the partial results (see
[Troubleshooting](troubleshooting.md)).

*Results: not yet run on the 83-question testset.*

## Generation quality (RAGAS)

`--with-generation` additionally scores faithfulness and answer relevancy via
`RagasEvaluator` (`src/evaluation/generation_metric.py`), using GPT-4o-mini as an LLM
judge. It implies `--with-citations`. This needs an `OPENAI_API_KEY` and incurs API
costs, so it hasn't been run.

## Legacy benchmark

The original benchmark on five RAG research papers (`data/testset.json`, 20 questions,
dense only) is kept for reference. It is superseded by the Euro NCAP benchmark, which has
more questions and checked labels.
