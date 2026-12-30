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

83 questions, PDFs cleaned of boilerplate (the default), boundary-aware chunking, long
tables split into row groups, symbol-font signs and math letters decoded:

| chunk_size | retriever | precision@5 | recall@5 | mrr@5 | ndcg@5 |
|---|---|---|---|---|---|
| 256  | dense         | 0.183 | 0.795 | 0.674 | 0.693 |
| 256  | hybrid        | 0.188 | 0.843 | 0.722 | 0.740 |
| 256  | hybrid+rerank | 0.212 | 0.934 | 0.818 | 0.833 |
| 512  | dense         | 0.178 | 0.783 | 0.669 | 0.690 |
| 512  | hybrid        | 0.202 | 0.886 | 0.732 | 0.765 |
| 512  | hybrid+rerank | 0.210 | 0.916 | 0.823 | 0.831 |
| 1024 | dense         | 0.178 | 0.777 | 0.674 | 0.692 |
| 1024 | hybrid        | 0.200 | 0.886 | 0.738 | 0.763 |
| **1024** | **hybrid+rerank** | **0.214** | **0.940** | **0.845** | **0.857** |

**Findings**

- **Hybrid + reranking wins at every chunk size.** Compared with dense search, recall@5
  rises by 0.13–0.16 and MRR@5 by 0.14–0.17. Dense search finds no labelled page for
  about 1 question in 5; the full pipeline for 3–4 of 83. This is why hybrid +
  reranking is the default.
- **BM25 and the reranker each contribute.** Adding BM25 to dense lifts recall by
  0.05–0.11. The reranker then mainly improves ordering: MRR rises by 0.09–0.11 over
  hybrid, which puts the right page at rank 1 noticeably more often.
- **Chunk size matters little once the reranker is on.** 1024 has the best recall
  (0.940) and MRR (0.845), with 256 and 512 within about 2 questions on recall, which is
  close to noise (see caveats). 1024 stays the default.
- **NDCG@5 confirms the ranking.** It tracks MRR closely, since most questions need one
  page. Where it adds information is on multi-section questions: hybrid + reranking
  reaches 0.54–0.69 there, against 0.36–0.46 for dense search, but still far below its
  0.86–0.88 on single-section questions.

**Effect of the chunker fix.** These numbers come from the boundary-aware chunker, which
splits at paragraph, line, sentence and word boundaries. The earlier fixed-width chunker
cut about three quarters of chunks mid-word. Replacing it changed the scores only
slightly: hybrid+rerank at 1024 went from recall@5 0.916 / MRR@5 0.843 to 0.922 / 0.836,
and every setup kept its rank. An earlier 47-question version of the testset, run before
boilerplate removal, also gave the same ranking.

**Effect of table splitting.** Whole tables used to be embedded as one chunk, and 36 of 62
were longer than the embedder's 256-token input. Long tables are now split into row
groups under a repeated header (see [Architecture](architecture.md#ingestion)), which
leaves 5 of 205 table chunks slightly over. For the default setup this changed almost
nothing:

- hybrid+rerank is unchanged at 256 and 512. At 1024 it went from recall@5 0.922 /
  MRR@5 0.836 to 0.928 / 0.842, about one question: a multi-section question now gets
  both of its sections into the top 5.
- On table questions, hybrid+rerank stays at recall 0.900 / MRR 0.900 at 1024. Dense
  search ranks them slightly higher (MRR 0.578 → 0.611). Hybrid without the reranker
  moved by about one question in each direction.

So truncation was not what limited table retrieval: the cross-encoder already read the
full table text. Splitting stays, since it costs nothing in accuracy and every table
piece now reaches the embedder whole.

**Effect of symbol-font decoding.** Signs such as `≥` and `≤` used to be extracted as
private-use codes (see [Architecture](architecture.md#ingestion)). Decoding them left
hybrid+rerank unchanged at every chunk size; dense and hybrid MRR moved by at most 0.004.
Their value is in what the model reads, not in what is retrieved (see
[Answer correctness](#answer-correctness)).

**Effect of plain math letters.** The protocols typeset formulas in Unicode math letters
(`𝐶𝑜𝑟𝑟𝑒𝑐𝑡𝑖𝑜𝑛 𝐹𝑎𝑐𝑡𝑜𝑟`), about 570 characters across four of them. The embedder read
each such word as `[UNK]`, and BM25 couldn't match it against "correction factor". They
are now mapped to plain letters (see [Architecture](architecture.md#ingestion)):

- hybrid+rerank at 1024 went from recall@5 0.928 / MRR@5 0.842 to 0.940 / 0.845, and at
  512 from 0.904 / 0.820 to 0.916 / 0.823. At 256 recall is unchanged (0.934) and MRR fell
  from 0.824 to 0.818: the CCFtap score question (ncap-014) dropped from rank 1 to 2.
- The VRU correction factor (ncap-054) is now found at 512 and 1024, at rank 4, which
  lifts formula recall at 1024 from 0.818 to 0.909. A multi-page formula question
  (ncap-077) gets its second page into hybrid's top 5.
- The answer-correctness results below were measured before this change.

## Breakdowns

Recall@5 / MRR@5 at chunk size 1024 (all sizes are in `*_breakdown.csv`):

| group (n) | dense | hybrid | hybrid+rerank |
|---|---|---|---|
| *question type* | | | |
| lookup (55) | 0.727 / 0.636 | 0.855 / 0.677 | 0.945 / 0.844 |
| paraphrase (18) | 0.861 / 0.752 | 0.972 / 0.889 | 0.944 / 0.861 |
| acronym (10) | 0.900 / 0.742 | 0.900 / 0.803 | 0.900 / 0.825 |
| *modality* | | | |
| text (53) | 0.811 / 0.691 | 0.906 / 0.763 | 0.953 / 0.862 |
| table (15) | 0.767 / 0.622 | 0.900 / 0.682 | 0.900 / 0.900 |
| formula (11) | 0.545 / 0.545 | 0.727 / 0.598 | 0.909 / 0.727 |
| diagram (4) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 0.750 |
| *scope* | | | |
| single-section (75) | 0.813 / 0.697 | 0.920 / 0.744 | 0.960 / 0.846 |
| multi-section (8) | 0.438 / 0.462 | 0.562 / 0.688 | 0.750 / 0.844 |

- **Paraphrased questions are not harder.** Hybrid + reranking reaches recall 0.94–1.0
  on them at every chunk size, so the gain does not depend on reusing the documents'
  wording. The reranker doesn't improve their ranking, though: at 512 it ties with hybrid
  on MRR, and at 1024 hybrid without it ranks them higher.
- **Tables gain most from reranking.** At 1024, MRR on table questions rises from 0.62
  (dense) to 0.90. Flattened table text embeds poorly, even when split so nothing is
  truncated, but the cross-encoder reads it well enough to rank it first.
- **Formulas are the weakest modality, and they depend on chunk size.** At 256, hybrid +
  reranking finds 10 of 11 formula pages (recall 0.955); at 512 and 1024, 0.86–0.91.
  The COP installation score is found at 256 but missed at the larger sizes, with
  either chunker, so mid-word cuts were not the cause; more likely a formula is a short
  line among symbol definitions, and a large chunk dilutes it. The VRU correction factor
  was missed the same way until formulas' math letters were made plain (see below).
- **Multi-section questions are the clear gap.** Hybrid + reranking retrieves every
  required section for only 2–4 of the 8 questions. For most of the rest it finds one of
  two sections, for recall 0.56–0.75. Query decomposition didn't fix this, but a larger k
  helps (see [Query decomposition](#query-decomposition)).
- **Acronym and code questions gain little from hybrid search or reranking.** Hybrid and
  hybrid+rerank reach recall 0.900 at every chunk size (dense 0.8–0.9); the shortfall is
  two multi-section questions that find one of their two sections. Reranking doesn't rank them higher
  either: at 256, dense search has the best MRR (0.92 against 0.83). The MS MARCO
  cross-encoder was trained on web search, not on scenario codes like `CPNCO-50`.
- **Diagram questions are too few (4) to compare.** All four are found by every setup.
- **Missed by every setup at every chunk size:** the Lane Support Systems score split (a
  table, which points to table extraction on that page) and the acceleration filter in
  the AEB Car-to-Car protocol.

## Reranker comparison

The default cross-encoder (`ms-marco-MiniLM-L-6-v2`) against four larger ones, each
re-scoring the same fused top-20 at chunk size 1024 (issue #19):

```
python -m src.evaluation.run_eval --testset data/testset_euroncap.json --k 5 --chunk-sizes 1024 \
  --retrievers hybrid+rerank "hybrid+rerank:BAAI/bge-reranker-base" \
  "hybrid+rerank:Alibaba-NLP/gte-reranker-modernbert-base" ...
```

| reranker | recall@5 | MRR@5 | NDCG@5 | missed | rerank time | retrieval time |
|---|---|---|---|---|---|---|
| **MiniLM-L6** (default) | 0.940 | 0.845 | 0.857 | 3 | 1.2 s | 4.4 s |
| MiniLM-L12 | 0.934 | 0.862 | 0.870 | 3 | – | 8.1 s |
| bge-reranker-base | 0.952 | 0.867 | 0.878 | 2 | 6.6 s | 13.1 s |
| gte-reranker-modernbert-base | 0.958 | 0.891 | 0.897 | 1 | 10.1 s | 22.9 s |
| bge-reranker-large | **0.964** | **0.898** | **0.904** | 1 | – | 70.6 s |

*Missed: questions with no labelled page in the top 5. Rerank time: median to score 20
passages of up to 1024 characters, measured separately. Retrieval time: median per
question in the sweep, embedding, search, fusion and reranking together. All on an
i7-1250U laptop CPU.*

- **Larger rerankers rank better.** gte-modernbert and bge-large lift MRR by about 0.05
  and miss only the Lane Support Systems table (ncap-020), which no setup finds. Against
  the default, gte-modernbert ranks 11 questions higher and 5 lower; bge-large 13 and 5.
- **The gains are on formulas, paraphrases and diagrams.** Formula MRR rises from 0.73 to
  0.87–0.89, paraphrase MRR from 0.86 to 0.92–0.97. Tables don't gain: every reranker
  finds 9 of 10 table pages, and the default ranks them highest (MRR 0.900 vs 0.82–0.86).
- **Multi-section questions don't improve.** No reranker gets more than 0.75 recall on
  them; query decomposition doesn't either (see [Query decomposition](#query-decomposition)).
- **MiniLM-L12 isn't worth it.** It costs twice the time of L6 for a small MRR gain and
  slightly lower recall.
- **The default stays MiniLM-L6.** On this laptop gte-modernbert adds about 18 s per
  question and bge-large over a minute, for a gain of 1–2 questions in the top 5. On
  faster hardware, or where ranking matters more than speed, set
  `RERANKER_MODEL=Alibaba-NLP/gte-reranker-modernbert-base` (the best trade-off). The
  answer-correctness results below use MiniLM-L6.

## Embedding model comparison

The default embedder (`all-MiniLM-L6-v2`, 384 dimensions, reads 256 tokens) against
`BAAI/bge-small-en-v1.5` (384 dimensions, 512 tokens) and `BAAI/bge-m3` (1024 dimensions,
8192 tokens), at chunk size 1024 with the default reranker (issue #18):

```
python -m src.evaluation.run_eval --testset data/testset_euroncap.json --k 5 --chunk-sizes 1024 \
  --embedding-model BAAI/bge-m3 --out bge_m3.csv
```

| embedder | dense recall / MRR | hybrid recall / MRR | hybrid+rerank recall / MRR | indexing time |
|---|---|---|---|---|
| **MiniLM-L6** (default) | 0.777 / 0.674 | 0.886 / 0.738 | 0.940 / 0.845 | about 1 min |
| bge-small-en-v1.5 | **0.886** / **0.775** | 0.904 / **0.811** | 0.934 / 0.845 | about 2 min |
| bge-m3 | 0.867 / 0.750 | **0.946** / 0.796 | **0.946** / **0.849** | about 32 min |

*Recall@5 / MRR@5 on all 83 questions. Indexing time: embedding the 648 chunks on an
i7-1250U laptop CPU.*

- **Both bge models make dense search much better.** bge-small finds a labelled page for
  9 more questions than MiniLM (16 missed → 7), and ranks 23 questions higher and 7 lower.
  bge-m3 misses 9. The gains are largest on formulas (recall 0.55 → 0.77–0.82) and
  multi-section questions.
- **With the reranker on, the embedder hardly matters.** All three land within one
  question of each other (recall 0.934–0.946, MRR 0.845–0.849). BM25 and the
  cross-encoder already recover what MiniLM misses, so the default pipeline gains almost
  nothing from a better embedder.
- **bge-m3 isn't worth its cost here.** It indexes about 40× slower than MiniLM, and its
  query embedding takes about 0.4 s against under 0.1 s for bge-small, for one extra question in the
  top 5 with reranking. Only its dense vectors were tested; its sparse and multi-vector
  outputs need the `FlagEmbedding` library, and BM25 already provides sparse matching.
- **The default stays MiniLM-L6.** For `RETRIEVAL_MODE=dense` (no BM25, no reranker),
  `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5` is the better choice: it lifts dense recall
  from 0.78 to 0.89 for about twice the indexing time. bge-small was run without its
  optional query instruction.

## Query decomposition

Can splitting a multi-part question into sub-questions, with one retrieval each, cover
both sections of the 8 multi-section questions (issue #20)? Llama 3 8B splits each
question (`src/retrieval/decompose.py`); each sub-question is retrieved with
hybrid + reranking, and the lists are interleaved: every sub-question's 1st passage, then
every 2nd, and so on, up to k. Chunk size 1024, all 83 questions:

```
python -m src.evaluation.run_eval --testset data/testset_euroncap.json --k 5 --chunk-sizes 1024 \
  --retrievers hybrid+rerank+decompose --out decompose.csv
```

| | single pass | decomposed |
|---|---|---|
| all: recall@5 / MRR@5 | 0.940 / 0.845 | 0.946 / 0.808 |
| multi-section: recall@5 / MRR@5 | **0.750 / 0.844** | 0.688 / 0.667 |
| multi-section: every section in the top 5 | **4 of 8** | 3 of 8 |
| single-section: recall@5 / MRR@5 | 0.960 / **0.846** | **0.973** / 0.823 |
| median retrieval time | 4.4 s | 26 s |

**Decomposition doesn't help, so it is off by default.**

- **Sub-questions find the missing page, but too low.** For most multi-section questions,
  one sub-question ranks the second required page 4th to 6th. Two sub-questions sharing
  5 slots get 2–3 passages each, so that page doesn't make the cut. With a larger
  budget, plain single-pass retrieval gets there first:

  | passages | single pass: every section found | decomposed |
  |---|---|---|
  | 5 | 4 of 8 (recall 0.750) | 3 of 8 (0.688) |
  | 8 | **6 of 8** (0.875) | 4 of 8 (0.750) |
  | 10 | 6 of 8 (0.875) | 6 of 8 (0.875) |

- **Sub-questions lose context.** "Which two sled pulses are required?" drops "far side";
  "What verdict does a total of 5 points receive?" drops "AEB Car-to-Car". The prompt asks
  the model to keep the protocol in every sub-question, and Llama 3 8B often doesn't.
- **The model splits too often.** It splits 65 of the 83 questions, though only 8 have
  two parts. On single-section questions this pushes good first-ranked passages down
  (MRR 0.846 → 0.823), though it also finds one more page (the COP installation score).
- **Other merges tie at best.** Keeping single-pass retrieval's top 3 and filling the
  remaining slots from sub-questions with the full question appended matches single pass
  (multi-section recall 0.750, 4 of 8) and costs the same extra LLM call.
- **The prompt took three tries.** With the worked examples inside the instruction,
  Llama answered the examples instead of splitting the question, or invented sub-questions
  about other standards. Sending the examples as earlier chat turns fixed that. Sub-questions
  that aren't questions, or share fewer than half their content words with the question,
  make it fall back to the original question.

The 8 multi-section questions are a small sample, so these differences are 1–2
questions. Passing more passages to the LLM looks more promising than decomposition, but
needs an answer run to check: at k = 8 the longest prompts approach Llama 3's 4096-token
context. Sub-questions are cached in `data/eval_store/subqueries_<model>.json`, so
`+decompose` runs can be repeated without the LLM.

## Caveats

- One question is worth about 0.012 overall recall, but 0.09–0.25 within a small group
  (acronym, formula, diagram, multi-section). The gap between dense and hybrid+rerank
  (11–14 questions) is solid. Differences of a few hundredths between chunk sizes, or
  within small groups, are noise.
- The questions were written from the PDF text, not collected from real users.
- The results come from a single run on CPU. The pipeline is deterministic: an earlier
  repeat run reproduced every number. The default reranker takes about 1.2 s per query
  on a laptop CPU, which is small next to local LLM generation (minutes per answer).

## Citation accuracy

Retrieval metrics show whether the right page reached the LLM. Citation accuracy checks
whether the answer then **cites** it. With `--with-citations`, every question is answered
by the configured local LLM (see [Configuration](../README.md#configuration)), and the
`[Source: …, Page: …]` / `[Table: …, Page: …]` labels in the answer are parsed back into
pages (`src/evaluation/citations.py`) and compared with the testset labels. Stray spaces
the model adds around `_`, `.` or `-` in a file name (`EuroNCAP_ SA_…`) are removed before
matching; without this, 3 of the first 11 Llama 3 answers scored 0 for correct citations.
Several labels merged into one bracket (`[Source: a.pdf, Page: 7; Source: b.pdf, Page: 16]`)
are read as separate citations.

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

**Resuming a run.** The per-question file is saved after every answer. After a stop or a
crash, reload the model and run the same command with `--resume`: answers already in
`*_per_question.csv` are reused and only missing or failed questions go to the LLM.
Retrieval and citation scoring still run for every question, so a reused answer is scored
with the current code. With `--with-correctness`, saved grades are reused too, and answers
the judge failed on are graded again. `--resume` can't be combined with `--with-generation`,
because RAGAS needs each answer's passages, which aren't saved. In the first full attempt,
Llama 3 8B on the Iris Xe laptop broke after 13 of 83 questions, so expect to resume a few
times.

### Results

Llama 3 8B Instruct (LM Studio), hybrid + rerank, chunk size 1024, k = 5, all 83 questions:

| citation_accuracy | cited_share | citations_in_context | llm_errors |
|---|---|---|---|
| 0.811 | 0.904 | 0.971 | 0 |

| modality | n | citation_accuracy |
|---|---|---|
| text | 53 | 0.879 |
| table | 15 | 0.850 |
| formula | 11 | 0.550 |
| diagram | 4 | 0.500 |

These are from the current prompt and ingestion. Before the table changes (see
[Effect of the table changes](#effect-of-the-table-changes)), citation accuracy was 0.776 and
citations_in_context 0.934. The findings below were checked on that earlier run.

- **Most answers cite the right page.** Of the 76 answers that cite anything, 56 cite only
  labelled pages, 6 mix labelled and other pages, and 14 cite none of the labelled pages.
- **Citations follow retrieval.** When a labelled page is in the top 5, citation accuracy is
  0.80; for the 4 questions where retrieval missed, every citation is wrong.
- **Printed page numbers mislead the model.** 5 answers cite a page that wasn't retrieved.
  In the cases checked, the model copied the page number printed in the passage text
  instead of the PDF page in the label (Far Side protocol: PDF page 5 is printed "3", and
  the answer cites page 3).
- **The score is a lower bound.** Labels mark where the answer is stated, not every page
  that states it: ncap-024 cites page 8, which repeats the "18 points" from labelled page 7,
  and scores 0.
- **7 answers cite nothing the parser reads:** 3 are refusals, 2 give no source, and 2 use
  a label of their own (`[Citation: …]`, `(Source: …)`).

## Answer correctness

Citation accuracy checks where an answer points, not what it says. `--with-correctness`
grades each answer against the question's `ground_truth` with an LLM judge
(`src/evaluation/correctness.py`). It implies `--with-citations`, so one run gives both:

```
python -m src.evaluation.run_eval --testset data/testset_euroncap.json --k 5 \
  --chunk-sizes 1024 --retrievers hybrid+rerank --with-correctness
```

The judge sees the question, the reference answer and the generated answer with its
citation labels removed, and replies with one verdict:

| verdict | score | meaning |
|---|---|---|
| `correct` | 1 | every fact in the reference (numbers, units, thresholds, names) is stated, with nothing contradicting it |
| `partial` | 0.5 | some of the reference's facts are stated, or they are stated alongside a wrong one |
| `incorrect` | 0 | the answer contradicts the reference or misses its point |
| `refused` | 0 | the answer says the passages lack the information; detected by pattern, without calling the judge |

The summary row reports `correctness` (mean score), `correct_share`, `partial_share`,
`refused_share` and `judge_errors`. Per question, `*_per_question.csv` adds the
`verdict` and the judge's one-sentence `judge_reason`, so grades can be spot-checked.
`correctness` also appears in `*_breakdown.csv` by question type, modality and scope.

- **A refusal counts as a miss.** Every testset question is answerable from the
  documents, so "not enough information" means retrieval or the model failed.
  `refused_share` shows how often that happens, separately from wrong answers.
- **Judge failures are not scored.** A server error or an unreadable reply is counted
  in `judge_errors` and left out of the mean. Like answer failures, 3 in a row stop the
  run and keep the partial results.
- **Choose the judge model.** By default the judge is the answering model
  (`LLM_MODEL_NAME`), which then grades its own answers. `--judge-model` picks another
  model on the same server, e.g. `--judge-model mistralai/mistral-7b-instruct-v0.3`. A
  small local judge is not a reliable grader: spot-check `judge_reason` for a sample of
  questions before trusting the numbers. On three hand-written answers, Llama 3 8B gave
  the expected verdict each time; Mistral 7B graded the partial one as incorrect.

### Grading in a second pass

With a separate judge model, `--with-correctness` keeps two models in use at once. On a
laptop with an integrated GPU, two 7–8B models loaded together in LM Studio broke the
answering model's state. Answer and grade in two passes instead, with one model loaded
at a time:

```
# 1. Only the answering model loaded: generate and save the answers
#    (if it stops, reload the model and repeat this command with --resume)
python -m src.evaluation.run_eval --testset data/testset_euroncap.json --k 5 \
  --chunk-sizes 1024 --retrievers hybrid+rerank --with-citations --out answers.csv

# 2. Unload it, load the judge, and grade the saved answers
lms unload meta-llama-3-8b-instruct
lms load mistralai/mistral-7b-instruct-v0.3
python -m src.evaluation.grade_answers answers_per_question.csv \
  --testset data/testset_euroncap.json --judge-model mistralai/mistral-7b-instruct-v0.3
```

`src/evaluation/grade_answers.py` looks up each question's `ground_truth` in the testset
by `id` and writes `answers_per_question_graded.csv` (the input plus `verdict`,
`correctness`, `judge_reason`, `judge_error`) and `answers_per_question_graded_summary.csv`
(correctness per setup, overall and by question type, modality and scope). It saves after
every answer: if the judge crashes, run the same command again, and it continues where it
stopped, regrading only answers that have no verdict yet. Answers the LLM failed to
produce in step 1 are skipped.

- **Judge instructions go in the user message.** Some models' chat templates reject
  system messages (Mistral 7B Instruct: "Only user and assistant roles are supported"),
  so the judge sends no system message and works with any chat model.

### Results

Answers from Llama 3 8B Instruct (hybrid + rerank, chunk size 1024, k = 5), graded in a
second pass by Mistral 7B Instruct v0.3, all 83 questions:

| correctness | correct | partial | incorrect | refused | judge_errors |
|---|---|---|---|---|---|
| **0.843** | 68 (82%) | 4 (5%) | 7 (8%) | 4 (5%) | 0 |

| group | n | correctness | before the table changes |
|---|---|---|---|
| text | 53 | 0.915 | 0.915 |
| table | 15 | **0.600** | 0.433 |
| formula | 11 | **0.773** | 0.545 |
| diagram | 4 | 1.000 | 0.875 |
| single-section | 75 | 0.860 | 0.793 |
| multi-section | 8 | 0.688 | 0.625 |
| lookup / paraphrase / acronym | 55 / 18 / 10 | 0.845 / 0.917 / 0.700 | 0.764 / 0.778 / 0.850 |

- **Tables are still the weakest modality.** A labelled page is in the top 5 for 14 of
  the 15 table questions, and 9 are answered correctly. Of the other 6, 3 are refusals
  (ncap-020, 058, 062; 020 is the one whose table is never retrieved), and 3 are wrong:
  the model mixes in a range from another protocol (ncap-011), gives only one of two
  limits (ncap-060), or never names the verdict (ncap-022).
- **Retrieval still sets the ceiling.** Correctness is 0.87 on the 79 questions where a
  labelled page was retrieved and 0.25 on the 4 where it wasn't.
- **The model still refuses answers it was given.** 3 of the 4 refusals (ncap-032, 058,
  062) had a labelled page in the top 5.
- **The judge is slightly strict.** In a hand check of all 11 "incorrect" and "partial"
  verdicts, 3 partly right answers were marked "incorrect" where the rubric says
  "partial" (ncap-011, 060, 079; 079 gives the right 0.25 points). With those corrected,
  correctness is about 0.86, so treat 0.84 as a conservative figure.

### Effect of the table changes

The run above uses two changes aimed at table answers. Before them, correctness was
**0.777** (62 correct, 5 partial, 11 incorrect, 5 refused) and only 6 of 15 table questions
were answered correctly.

- **Symbol-font decoding.** The model now reads `0 points ≥ 2.62kN` where it used to see
  `0 points  2.62kN` with the sign missing.
- **Three prompt rules** (`src/llm/prompts.py`): answer from the protocol the question
  names; read tables that arrive one cell per line as tables; for "which band does this
  value fall in" questions, check the value against each band's lower and upper bound.

13 of 83 verdicts changed: 9 improved and 4 got worse.

- **Band questions improved.** HIC15 1200 is now "Orange" (ncap-063), a grid point score
  of 0.6 "Orange" (ncap-064), and the COP head-contact limits are complete (ncap-059).
  Formula questions gained most: the lateral-offset equation (ncap-056) is no longer
  refused, and the VRU headform worked example (ncap-080) is answered correctly.
- **Some answers got worse.** ncap-015 now describes CCFhol from the wrong passage (a lane
  change by the target vehicle), and ncap-077 names the wrong verdict for 5 points.
  ncap-079 is a judge error (see above). These are why acronym questions fell from 0.85
  to 0.70 (1.5 of 10 questions).
- **The model doesn't show its band check.** The prompt asks for a one-line check such
  as `0.6: 0.500 ≤ 0.6 < 0.750 → Orange`, but no answer contains one, and answers are no
  longer than before (median 299 characters, against 300). The rule still changed which
  band was named.
- **Treat the gain as approximate.** With 13 changed verdicts and a noisy 7B judge, part
  of the +0.07 may be chance; the table and formula gains (2.5 questions each) are the
  clearest. Retrieval didn't change for the default setup, so the gain comes from the
  model's reading, not from finding different pages.

## Generation quality (RAGAS)

`--with-generation` additionally scores faithfulness and answer relevancy via
`RagasEvaluator` (`src/evaluation/generation_metric.py`), using GPT-4o-mini as an LLM
judge. It implies `--with-citations`. This needs an `OPENAI_API_KEY` and incurs API
costs, so it hasn't been run.

## Legacy benchmark

The original benchmark on five RAG research papers (`data/testset.json`, 20 questions,
dense only) is kept for reference. It is superseded by the Euro NCAP benchmark, which has
more questions and checked labels.
