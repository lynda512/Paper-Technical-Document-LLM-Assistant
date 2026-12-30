# Design Choices, Limitations & Future Work

[← Back to README](../README.md)

## Design choices and limitations

- **Local-first.** The system works with a locally hosted LLM. Documents never leave the
  machine, but hardware and latency are the user's responsibility.
- **Hybrid + reranking by default.** Chosen from the measured ablation, not by assumption
  (see [Evaluation](evaluation.md)). The default reranker costs about 1.2 s per query on
  a laptop CPU plus loading a second model at startup. Larger rerankers rank better but
  make retrieval 3–16× slower on CPU (see [Reranker comparison](evaluation.md#reranker-comparison)). `RERANKER_MODEL=none` or
  `RETRIEVAL_MODE=dense` trade accuracy for speed.
- **Chunks are measured in characters, not tokens.** MiniLM embeds at most 256 tokens.
  At chunk size 1024, about 11% of text chunks exceed that and are embedded from their
  start only; BM25 and the reranker still see the full text. Tables are split into row
  groups of at most 320 characters, which leaves 5 of 205 table chunks slightly over the
  limit (before splitting, 36 of 62 whole tables were).
- **One chunk size everywhere.** The app and API chunk at 1024 characters with 256
  overlap, the setting with the best recall and MRR in the benchmark. With hybrid + reranking, 256
  and 512 score within noise of it on recall; 256 is better on formulas, which a small
  chunk doesn't dilute. The eval sweeps 256/512/1024 with the same overlap ratio
  (chunk size / 4).
- **In-memory BM25 index.** Rebuilt from the vector store on startup and on every
  upload. Fine for a few thousand chunks; it should move out of application memory to
  scale.
- **Page-level, not sentence-level citations.** Metadata tracks pages and file names;
  within-page highlighting is not implemented.
- **Table detection is heuristic.** PyMuPDF's table finder works well on simple bordered
  tables but can miss or fragment complex multi-row-group tables, and occasionally
  misfires on figures. Detections with fewer than 2 rows or columns are dropped, but this
  is not full layout analysis: verify table-derived answers (tagged `Table` in citations)
  against the source.
- **Model quality.** Answer quality depends heavily on the local model; small models can
  hallucinate, especially on very technical content. With Llama 3 8B, answers to table
  questions score 0.60 although the right table is retrieved for 14 of 15: the model still
  refuses some tables it was given, or mixes in values from another protocol (see [Evaluation](evaluation.md#answer-correctness)).

## Future work

- Fine-tune the cross-encoder (or try a domain-adapted one) on Euro NCAP terminology;
  today it doesn't rank chunks that define scenario codes any higher than dense search.
- Bias Whisper toward the indexed documents' vocabulary (e.g. a decoding prompt built
  from acronyms in the corpus) so codes like `CCFhol` are transcribed correctly, and
  re-test with real recorded speakers.
- Cover multi-section questions: only 4 of 8 get every required section into the top 5.
  Query decomposition was tried and doesn't help with Llama 3 8B (see
  [Query decomposition](evaluation.md#query-decomposition)); passing 8 passages finds
  every section for 6 of 8 and needs an answer run to check against the context limit.
- Stop embeddings from truncating long text chunks at chunk size 1024 by counting chunk
  size in tokens. A longer-input embedder (bge-m3, 8192 tokens) was tried and gains about
  one question with reranking on (see [Embedding model comparison](evaluation.md#embedding-model-comparison)).
- Add unanswerable questions to the testset to test the "not enough information"
  refusal; answer correctness so far only covers answerable ones.
- Investigate the Lane Support Systems table and the AEB acceleration-filter page that no
  retriever finds, and grow the testset with questions written by real users.
- Improve table answers further (0.60 today): try a larger model, or improve extraction
  of the borderless tables that arrive one cell per line, which the model often refuses.
- Stop the model from citing page numbers printed in the passage text: label passages so
  the PDF page can't be confused with the printed one, or strip printed page numbers.
- Run the citation-accuracy and answer-correctness evaluation for the other chunk sizes
  and retrievers (so far only the default setup), and the RAGAS faithfulness /
  answer-relevancy sweep (`--with-generation`) once an OpenAI API budget for the
  GPT-4o-mini judge is available.
- Implement confidence scoring (e.g. based on similarity or reranker scores) and display it
  alongside answers.
- Support multiple document collections (e.g. "regulations", "test protocols",
  "internal policies") with filters in the UI.
