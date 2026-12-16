# Experiments

[← Back to README](../README.md)

Both experiments below were measured on the **earlier 47-question version** of the Euro
NCAP testset, before it grew to 83 questions. Their typed-input baseline
(hybrid+rerank at chunk size 1024: recall@5 0.947, MRR@5 0.824) is therefore not directly
comparable with the current [Evaluation](evaluation.md) results.

## Boilerplate removal

The sweep was re-run with headers, footers, page numbers and front matter removed (the
default since then). On the seven protocols, cleaning skips 3–5 front-matter pages per
document and strips the version/date header and page number from every body page. None
of the 47 labelled answer pages are affected.

**Boilerplate no longer reaches the LLM.** Share of top-5 results that come from a cover,
copyright or table-of-contents page (chunk size 1024):

| retriever | before cleaning | after cleaning |
|---|---|---|
| dense | 14 / 235 results (11 of 47 questions) | **0** |
| hybrid+rerank | 3 / 235 results (3 of 47 questions) | **0** |

**The default setup's scores are unchanged:** hybrid+rerank at chunk size 1024 stays at
recall@5 0.947 / MRR@5 0.824. Recall@5 for every setting, before → after cleaning:

| chunk_size | dense | hybrid | hybrid+rerank |
|---|---|---|---|
| 256  | 0.819 → 0.819 | 0.830 → 0.830 | 0.936 → 0.926 |
| 512  | 0.862 → **0.713** | 0.915 → 0.862 | 0.926 → 0.926 |
| 1024 | 0.745 → 0.766 | 0.904 → 0.926 | 0.947 → 0.947 |

**Dense-only retrieval is fragile, and the full pipeline is not.** Cleaning removes no
answer text, but it shifts every chunk boundary by a line or two. That alone moved dense
recall at chunk size 512 by 0.15 (7 questions). In those cases the correct chunk and a
near-duplicate were within about 0.03 cosine distance, so small boundary shifts reorder
them. Hybrid + reranking moved by at most 0.01 at any size. Two takeaways:

- Single-setting differences for dense retrieval are within this chunking noise. Only
  the dense vs hybrid+rerank gap is robust.
- Some "misses" are label gaps. "What is the CCFhol scenario?" was labelled with the
  Safety Assist protocol only, but the AEB Car-to-Car protocol defines the scenario too.
  The testset now labels every page that answers a question, and
  `scripts/check_testset.py` flags pages that repeat a question's evidence.

## Spoken questions

To check voice input end to end, all 47 questions were read aloud by a synthetic voice
(Windows SAPI, en-US) and transcribed with Whisper. The transcripts were then sent
through the default retriever (hybrid + rerank, chunk size 1024):

| questions | word error rate | CPU time per question | recall@5 | MRR@5 |
|---|---|---|---|---|
| typed | – | – | 0.947 | 0.824 |
| spoken → `whisper-base` | 0.101 | 4.3 s | 0.936 | 0.798 |
| spoken → `whisper-small` | 0.117 | 12.8 s | 0.936 | 0.823 |

- **Transcription errors barely affect retrieval.** Recall drops by 0.011, about half a
  question. Whisper mangles domain terms: "Euro NCAP" becomes "Euro and CAP", "CCFhol"
  becomes "CC file", "HIC" becomes "HEEK". The rest of the question usually carries
  enough meaning for hybrid search to still find the page. The remaining misses come from
  test names garbled beyond recognition ("AEB/LSS VRU" heard as "AEB slash LS SVR U") and
  the Lane Support Systems question that typed input misses too.
- **`whisper-base` is the default.** It matches `whisper-small` on recall at a third of
  the CPU time. `small` ranks the right page slightly higher (MRR 0.823 vs 0.798), so it
  is worth switching to (`ASR_MODEL=openai/whisper-small`) on a GPU.
- Part of the word error rate is formatting, not mistakes: "2020 to 2024" for
  "2020-2024", "kilometers per hour" for "km/h".
- **Caveat:** a clean synthetic voice is easier than real speakers, accents and
  background noise, so treat these numbers as an upper bound.
