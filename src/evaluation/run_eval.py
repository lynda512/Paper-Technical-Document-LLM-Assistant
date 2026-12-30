"""
run_eval.py - sweep chunk size x retriever, save one results table.

Usage:
    python -m src.evaluation.run_eval --testset testset.json --k 5
    python -m src.evaluation.run_eval --testset testset.json --k 5 --with-citations    # answers with the local LLM, scores cited pages
    python -m src.evaluation.run_eval --testset testset.json --k 5 --with-correctness  # also grades answers against ground_truth
    python -m src.evaluation.run_eval --testset testset.json --k 5 --with-generation   # adds Ragas (costs API calls)
    python -m src.evaluation.run_eval ... --with-citations --resume  # reuses answers already in <out>_per_question.csv
    python -m src.evaluation.run_eval ... --retrievers hybrid+rerank hybrid+rerank:BAAI/bge-reranker-base  # compare rerankers
    python -m src.evaluation.run_eval ... --embedding-model BAAI/bge-m3 --out bge_m3.csv  # another embedder

testset.json format (one entry per question):
[
  {
    "question": "What optimizer does the paper use?",
    "ground_truth": "AdamW with lr 3e-4",            # reference answer for --with-correctness
    "sources": [{"doc": "paper_a.pdf", "pages": [4, 5]}]
  }
]
Ground truth is labelled by document + page, NOT chunk id, so it stays valid
when the chunk size changes.

PDFs referenced by testset.json must live under --papers-dir (default
data/raw_papers) so build_pipeline() can index them. Other PDFs there are ignored.
"""
import argparse
import functools
import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# Make `src` importable when this script is run directly (python src/evaluation/run_eval.py).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.evaluation.citations import citation_accuracy, parse_citations
from src.evaluation.correctness import CorrectnessJudge, summarize_correctness
from src.evaluation.retrieval_metrics import hit_at_k, ndcg_at_k, precision_at_k, recall_at_k, rr_at_k
from src.ingestion.pdf_loader import load_pdf_pages
from src.preprocessing.chunker import RecursiveChunker
from src.config import DEFAULT_RERANKER, get_settings
from src.rag_pipeline.pipeline import RAGPipeline
from src.llm.prompts import SYSTEM_PROMPT, build_user_prompt

CHUNK_SIZES = [256, 512, 1024]

# Retriever setups compared by the sweep, as RAGConfig overrides. Each one is spelled
# out fully so it doesn't inherit RETRIEVAL_MODE / RERANKER_MODEL from the app settings.
RETRIEVER_CONFIGS = {
    "dense": {"retrieval_mode": "dense", "reranker_model": None},
    "hybrid": {"retrieval_mode": "hybrid", "reranker_model": None},
    "hybrid+rerank": {"retrieval_mode": "hybrid", "reranker_model": DEFAULT_RERANKER},
}
RETRIEVERS = list(RETRIEVER_CONFIGS)

# "hybrid+rerank:<model>" swaps in another cross-encoder over the same hybrid candidate
# pool, e.g. "hybrid+rerank:BAAI/bge-reranker-base" (issue #19: comparing rerankers).
RERANK_PREFIX = "hybrid+rerank:"

# "<setup>+decompose" (e.g. "hybrid+rerank+decompose") splits each question into
# sub-questions with the LLM and retrieves for each (issue #20). Sub-questions are cached in
# <store-dir>/subqueries_<model>.json, so a rerun doesn't ask the LLM again.
DECOMPOSE_SUFFIX = "+decompose"


def retriever_config(name: str) -> dict:
    """
    RAGConfig overrides for a retriever setup: one of RETRIEVERS or hybrid+rerank:<model>,
    optionally followed by +decompose.
    """
    if name.endswith(DECOMPOSE_SUFFIX):
        return {**retriever_config(name[: -len(DECOMPOSE_SUFFIX)]), "query_decomposition": True}
    if name in RETRIEVER_CONFIGS:
        return RETRIEVER_CONFIGS[name]
    if name.startswith(RERANK_PREFIX) and name[len(RERANK_PREFIX):].strip():
        return {"retrieval_mode": "hybrid", "reranker_model": name[len(RERANK_PREFIX):].strip()}
    raise ValueError(f"Unknown retriever {name!r}; choose from {RETRIEVERS} or {RERANK_PREFIX}<model>, "
                     f"optionally followed by {DECOMPOSE_SUFFIX}.")


def _retriever_arg(name: str) -> str:
    try:
        retriever_config(name)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))
    return name

# Stop a generation run after this many LLM failures in a row: a stuck server (e.g. LM
# Studio's broken KV-cache state, issue #22) would otherwise fail every remaining question.
MAX_CONSECUTIVE_LLM_ERRORS = 3


def testset_docs(testset) -> tuple:
    """The PDFs a testset's labels refer to, sorted."""
    return tuple(sorted({s["doc"] for ex in testset for s in ex.get("sources", [])}))


@functools.lru_cache(maxsize=None)
def load_pages(papers_dir: Path, docs: tuple):
    """
    Parse the testset's PDFs once per run; every chunk size x retriever config reuses
    the pages. Only `docs` are indexed: other PDFs in the folder would add unlabelled
    pages that compete with the labelled ones and make runs incomparable.
    """
    missing = [d for d in docs if not (papers_dir / d).is_file()]
    if missing:
        raise FileNotFoundError(
            f"PDFs named in the testset are missing from {papers_dir}: {missing}. "
            "For the Euro NCAP testset, run scripts/download_euroncap.py."
        )
    extra = sorted(p.name for p in papers_dir.glob("*.pdf") if p.name not in docs)
    if extra:
        print(f"Not indexing PDFs the testset doesn't reference: {extra}")
    clean_options = get_settings().clean_options
    return tuple(page for d in docs for page in load_pdf_pages(papers_dir / d, **clean_options))


# ---------------------------------------------------------------------------
# Pipeline wiring - connects the sweep to the real ingestion/retrieval/LLM stack
# ---------------------------------------------------------------------------
class EvalPipeline:
    """Adapts RAGPipeline to the .retrieve()/.answer() interface run_config() expects."""

    def __init__(self, chunk_size: int, retriever_type: str, papers_dir: Path, persist_dir: Path,
                 docs: tuple, embedding_model: Optional[str] = None):
        config = dict(retriever_config(retriever_type))  # ValueError for an unknown setup
        if embedding_model:
            config["embedding_model"] = embedding_model

        if persist_dir.exists():
            shutil.rmtree(persist_dir)
        persist_dir.mkdir(parents=True, exist_ok=True)

        # Models and LLM come from the app settings (src/config.py); chunking and the
        # retriever setup are what the sweep varies. Always embedded Qdrant in a scratch
        # dir, so a QDRANT_URL in .env can't send benchmark chunks to the app's server.
        self.rag = RAGPipeline(get_settings().rag_config(
            persist_dir=persist_dir,
            vector_store="qdrant",
            qdrant_url=None,
            **config,
        ))

        # Overlap = chunk_size // 4, the same ratio as the app default (1024 / 256).
        chunker = RecursiveChunker(chunk_size=chunk_size, chunk_overlap=chunk_size // 4)
        chunks = []
        for page in load_pages(papers_dir, docs):
            chunks.extend(chunker.chunk_page(page))
        if not chunks:
            raise RuntimeError(f"No PDF pages found in {papers_dir}; add papers there before running eval.")
        self.rag.index_chunks(chunks)
        self.last_queries = [None]
        if getattr(self.rag, "decomposer", None) is not None:
            self._load_subqueries(persist_dir.parent)

    def _load_subqueries(self, store_dir: Path) -> None:
        """Reuse sub-questions saved by an earlier run with the same LLM and prompt."""
        from src.retrieval.decompose import DECOMPOSE_PROMPT, EXAMPLES
        prompt = DECOMPOSE_PROMPT + json.dumps(EXAMPLES)
        model = re.sub(r"[^A-Za-z0-9._-]", "_", self.rag.cfg.llm_model)
        self.subqueries_path = store_dir / f"subqueries_{model}.json"
        saved = {}
        if self.subqueries_path.exists():
            saved = json.loads(self.subqueries_path.read_text(encoding="utf-8"))
        if saved.get("prompt") != prompt:  # prompt changed: ask again
            saved = {"prompt": prompt, "subqueries": {}}
        self._subqueries = saved
        self.rag.decomposer.cache = saved["subqueries"]

    def retrieve(self, question: str, k: int):
        result = self.rag.retrieve(question, k)
        self.last_queries = result["queries"]
        if self.rag.decomposer is not None:
            self.subqueries_path.write_text(json.dumps(self._subqueries, indent=1, ensure_ascii=False),
                                            encoding="utf-8")
        docs = result["documents"][0]
        metas = result["metadatas"][0]
        return [
            {"text": doc, "doc": meta.get("source"), "pages": [meta.get("page")], "meta": meta}
            for doc, meta in zip(docs, metas)
        ]

    def answer(self, question: str, chunks) -> dict:
        """{"answer", "status"} from the LLM, given the same context labels the app uses."""
        context = RAGPipeline._format_context([c["text"] for c in chunks], [c["meta"] for c in chunks])
        return self.rag.llm.chat(
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_user_prompt(question, context)}],
        )


def build_pipeline(chunk_size: int, retriever_type: str, papers_dir: Path, store_dir: Path,
                   docs: tuple, embedding_model: Optional[str] = None) -> EvalPipeline:
    """
    Re-indexes the testset's PDFs (`docs`, from `papers_dir`) at `chunk_size` into an isolated
    vector store and returns an EvalPipeline exposing .retrieve()/.answer().
    embedding_model overrides EMBEDDING_MODEL from the app settings.
    """
    # A reranker's model name ("BAAI/bge-reranker-base") isn't a valid folder name as is
    persist_dir = store_dir / f"cs{chunk_size}_{re.sub(r'[^A-Za-z0-9+._-]', '_', retriever_type)}"
    return EvalPipeline(chunk_size, retriever_type, papers_dir, persist_dir, docs, embedding_model)


# ---------------------------------------------------------------------------
# Ground-truth matching by document + page
# ---------------------------------------------------------------------------
def gt_keys(sources):
    return {f"{s['doc']}:{p}" for s in sources for p in s["pages"]}


def chunk_to_item(chunk, gt):
    """Map a retrieved chunk to a gt key if it overlaps one, else to its own key."""
    keys = [f"{chunk['doc']}:{p}" for p in chunk["pages"]]
    for key in keys:
        if key in gt:
            return key
    return keys[0] if keys else "unknown"


BREAKDOWNS = ["question_type", "modality", "scope"]  # per-question columns summarized separately


def summarize_by(per_question: pd.DataFrame, column: str, k: int) -> pd.DataFrame:
    """
    Mean metrics per (chunk_size, retriever, <column> value), plus an "all" row per config.
    Shows whether a setup's gain holds across question types or answer modalities
    (e.g. paraphrases, where keyword search has less to match) or comes from one alone.
    """
    metrics = [m for m in (f"precision@{k}", f"recall@{k}", f"mrr@{k}", f"ndcg@{k}", "citation_accuracy",
                           "correctness")
               if m in per_question.columns]
    keys = ["chunk_size", "retriever"]
    groups = [per_question.groupby(keys + [column], sort=False), per_question.groupby(keys, sort=False)]
    by_value, overall = (g[metrics].mean().assign(n_questions=g.size()) for g in groups)
    overall = overall.assign(**{column: "all"}).set_index(column, append=True)
    out = pd.concat([by_value, overall]).reset_index().rename(columns={column: "group"})
    return out.assign(breakdown=column)


def score_answer(response: dict, gt, chunks) -> dict:
    """
    Citation fields for one generated answer. citation_accuracy is the share of cited pages
    that are labelled answer pages (NaN if the answer cites nothing); citations_in_context is
    the share that point at a retrieved passage at all (the rest were made up by the model).
    An LLM failure is flagged, not scored, so a crashed server can't pass for "cites nothing".
    """
    if response.get("status") != "success":
        return {"answer": response.get("answer", ""), "llm_error": True, "n_citations": np.nan,
                "citation_accuracy": np.nan, "citations_in_context": np.nan}
    cited = parse_citations(response["answer"])
    in_context = {f"{c['doc']}:{c['pages'][0]}" for c in chunks}
    acc = citation_accuracy(cited, gt)
    return {
        "answer": response["answer"],
        "llm_error": False,
        "n_citations": len(cited),
        "citation_accuracy": np.nan if acc is None else acc,
        "citations_in_context": len(cited & in_context) / len(cited) if cited else np.nan,
    }


def summarize_citations(scored) -> dict:
    """Summary-row citation metrics over a config's score_answer() results."""
    ok = [s for s in scored if not s["llm_error"]]
    citing = [s for s in ok if s["n_citations"] > 0]
    return {
        "citation_accuracy": np.mean([s["citation_accuracy"] for s in citing]) if citing else np.nan,
        "cited_share": len(citing) / len(ok) if ok else np.nan,
        "citations_in_context": np.mean([s["citations_in_context"] for s in citing]) if citing else np.nan,
        "llm_errors": len(scored) - len(ok),
    }


GRADE_FIELDS = ("verdict", "correctness", "judge_reason", "judge_error")


def answer_key(chunk_size, retriever_type, ex) -> tuple:
    """Identifies one question's answer within one setup, in a run and in a saved file."""
    ident = ex.get("id")
    if not isinstance(ident, str) or not ident:  # a saved file reads a missing id as NaN
        ident = ex["question"]
    return int(chunk_size), str(retriever_type), ident


def _is_true(value) -> bool:
    return value is True or str(value).strip().lower() == "true"


def load_saved_answers(path: Path) -> dict:
    """
    Answers to reuse from an earlier run's per-question file, keyed by answer_key().
    Only answers the LLM actually produced are kept, so failed questions are asked again.
    A saved grade is kept with its answer unless the judge failed on it.
    """
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    if "answer" not in df.columns:
        return {}
    saved = {}
    for rec in df.to_dict("records"):
        answer = rec.get("answer")
        if not isinstance(answer, str) or not answer.strip() or _is_true(rec.get("llm_error")):
            continue
        entry = {"answer": answer}
        if isinstance(rec.get("verdict"), str) and not _is_true(rec.get("judge_error")):
            entry["grade"] = {f: rec.get(f) for f in GRADE_FIELDS}
            entry["grade"]["judge_error"] = False
            entry["grade"]["judge_reason"] = str(entry["grade"]["judge_reason"] or "")
        saved[answer_key(rec["chunk_size"], rec["retriever"], rec)] = entry
    return saved


def keep_unreached(per_question: pd.DataFrame, previous) -> pd.DataFrame:
    """
    per_question plus the rows of an earlier run's file that this run hasn't reached, so a
    resumed run that stops again doesn't drop answers saved further down the file.
    """
    if previous is None or previous.empty:
        return per_question
    reached = {answer_key(r["chunk_size"], r["retriever"], r) for r in per_question.to_dict("records")}
    unreached = [answer_key(r["chunk_size"], r["retriever"], r) not in reached
                 for r in previous.to_dict("records")]
    return pd.concat([per_question, previous[unreached]], ignore_index=True)


def run_config(testset, chunk_size, retriever_type, k, with_generation, evaluator, papers_dir, store_dir,
               with_citations=False, judge=None, saved_answers=None, on_answer=None,
               embedding_model=None):
    """
    Returns (summary row, per-question records) for one chunk size x retriever setup.
    With a `judge` (CorrectnessJudge), every answer is also graded against ground_truth.

    saved_answers (from load_saved_answers) skips the LLM for questions already answered:
    retrieval still runs and the saved answer is scored again, so only generation (and a
    saved grade) is reused. on_answer(records) is called after every answer, so the caller
    can save progress. embedding_model (default: EMBEDDING_MODEL) is the embedder to index with.
    """
    saved_answers = saved_answers or {}
    pipe = build_pipeline(chunk_size, retriever_type, papers_dir, store_dir, testset_docs(testset),
                          embedding_model)
    scored, graded = [], []
    consecutive_errors = 0
    stopped_early = None
    p, r, rr, ndcg, latency = [], [], [], [], []
    records = []
    questions, answers, contexts = [], [], []

    for ex in testset:
        gt = gt_keys(ex["sources"])
        if not gt:  # skip queries without ground truth instead of scoring them 0
            continue
        start = time.perf_counter()
        chunks = pipe.retrieve(ex["question"], k)
        latency.append(time.perf_counter() - start)
        predicted = [chunk_to_item(c, gt) for c in chunks]
        multi = ex.get("multi_section", False)
        p.append(precision_at_k(gt, predicted, k))
        # Several labelled pages are either all needed (multi-section answer: share found)
        # or alternatives that each answer the question (any one found is a full hit).
        r.append(recall_at_k(gt, predicted, k) if multi else hit_at_k(gt, predicted, k))
        rr.append(rr_at_k(gt, predicted, k))
        ndcg.append(ndcg_at_k(gt, predicted, k, n_required=None if multi else 1))
        records.append({
            "chunk_size": chunk_size,
            "retriever": retriever_type,
            "question_type": ex.get("question_type", ex.get("tag", "untagged")),
            "modality": ex.get("modality", "untagged"),
            "scope": "multi-section" if multi else "single-section",
            "id": ex.get("id", ""),
            "question": ex["question"],
            f"precision@{k}": p[-1],
            f"recall@{k}": r[-1],
            f"mrr@{k}": rr[-1],
            f"ndcg@{k}": ndcg[-1],
            "retrieve_s": latency[-1],
        })
        queries = getattr(pipe, "last_queries", None)
        if queries and queries != [ex["question"]] and queries != [None]:
            records[-1]["queries"] = " | ".join(queries)

        if with_generation or with_citations or judge is not None:
            saved = saved_answers.get(answer_key(chunk_size, retriever_type, ex))
            asked = not saved  # did this question reach the LLM or the judge?
            if saved:
                response = {"status": "success", "answer": saved["answer"]}
            else:
                response = pipe.answer(ex["question"], chunks)
            scored.append(score_answer(response, gt, chunks))
            records[-1].update(scored[-1])
            failed, failure = scored[-1]["llm_error"], response.get("answer", "")
            if judge is not None and not failed and ex.get("ground_truth"):
                grade = saved.get("grade") if saved else None
                asked = asked or grade is None
                graded.append(grade or judge.grade(ex["question"], ex["ground_truth"], response["answer"]))
                records[-1].update(graded[-1])
                failed, failure = graded[-1]["judge_error"], graded[-1]["judge_reason"]
            if on_answer is not None:
                on_answer(records)
            # A reused answer says nothing about the LLM now: it neither counts nor resets the run
            # of failures, so a model that is broken from the start still stops the run early.
            if asked:
                consecutive_errors = consecutive_errors + 1 if failed else 0
            if consecutive_errors >= MAX_CONSECUTIVE_LLM_ERRORS:
                # Keep what was answered so far; main() saves it and stops the sweep.
                stopped_early = (
                    f"the LLM failed {consecutive_errors} questions in a row "
                    f"(last at {ex.get('id', ex['question'])!r}). {failure}"
                )
                break
            questions.append(ex["question"])
            answers.append(response.get("answer", ""))
            contexts.append([c["text"] for c in chunks])

    row = {
        "chunk_size": chunk_size,
        "retriever": retriever_type,
        "embedding_model": embedding_model or get_settings().embedding_model,
        f"precision@{k}": np.mean(p),
        f"recall@{k}": np.mean(r),
        f"mrr@{k}": np.mean(rr),
        f"ndcg@{k}": np.mean(ndcg),
        "n_questions": len(p),
        # Median seconds per retrieval (query embedding, search and reranking), on this machine
        "retrieve_s": np.median(latency),
    }
    if scored:
        row.update(summarize_citations(scored))
    if graded:
        row.update(summarize_correctness(graded))
    if stopped_early:
        row["stopped_early"] = stopped_early
    elif with_generation:
        df = evaluator.compute_generation_metrics(questions, answers, contexts)["detailed_report"]
        row["faithfulness"] = df["faithfulness"].mean()
        row["answer_relevancy"] = df["answer_relevancy"].mean()
    pipe.rag.retriever.close()  # release the store's file lock before the next config
    return row, records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--with-generation", action="store_true",
                    help="Generate answers and score them with Ragas (needs OPENAI_API_KEY); implies citations")
    ap.add_argument("--with-citations", action="store_true",
                    help="Generate answers with the configured LLM and score the pages they cite")
    ap.add_argument("--with-correctness", action="store_true",
                    help="Also grade each answer against the testset's ground_truth with an LLM judge; "
                         "implies citations")
    ap.add_argument("--judge-model", default=None,
                    help="Model the judge uses on the same LLM server (default: LLM_MODEL_NAME). "
                         "A different model than the one answering avoids grading its own answers")
    ap.add_argument("--resume", action="store_true",
                    help="Reuse the answers (and grades) already saved in <out>_per_question.csv and "
                         "only ask the LLM the questions still missing or failed")
    ap.add_argument("--chunk-sizes", nargs="+", type=int, default=CHUNK_SIZES,
                    help="Chunk sizes to sweep (default: %(default)s)")
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--papers-dir", default="data/raw_papers", help="PDFs referenced by testset.json")
    ap.add_argument("--store-dir", default="data/eval_store", help="Scratch dir for per-config vector stores")
    ap.add_argument("--embedding-model", default=None,
                    help="Embedding model to index and search with (default: EMBEDDING_MODEL from "
                         "the settings). Use a separate --out per embedder")
    ap.add_argument("--retrievers", nargs="+", default=RETRIEVERS, type=_retriever_arg,
                    help=f"Retriever setups to compare (default: {' '.join(RETRIEVERS)}). "
                         f"{RERANK_PREFIX}<model> reranks the hybrid pool with another cross-encoder")
    args = ap.parse_args()

    answering = args.with_citations or args.with_correctness or args.with_generation
    if args.resume and not answering:
        ap.error("--resume reuses saved answers: use it with --with-citations or --with-correctness")
    if args.resume and args.with_generation:
        ap.error("--resume can't be used with --with-generation: Ragas needs each answer's passages, "
                 "which aren't saved")

    with open(args.testset, encoding="utf-8") as f:
        testset = json.load(f)

    out = Path(args.out)
    per_question_path = out.with_name(f"{out.stem}_per_question.csv")
    saved_answers = load_saved_answers(per_question_path) if args.resume else {}
    previous = pd.read_csv(per_question_path) if saved_answers else None

    def save_per_question(recs):
        keep_unreached(pd.DataFrame(recs), previous).round(3).to_csv(per_question_path, index=False)
    if args.resume:
        print(f"Resuming: reusing {len(saved_answers)} saved answer(s) from {per_question_path}"
              if saved_answers else f"Resuming: no saved answers in {per_question_path}, starting fresh")

    evaluator = None
    if args.with_generation:
        from src.evaluation.generation_metric import RagasEvaluator
        evaluator = RagasEvaluator()
    judge = None
    if args.with_correctness:
        from src.llm.client import LLMClient
        s = get_settings()
        judge = CorrectnessJudge(LLMClient(args.judge_model or s.llm_model_name, base_url=s.llm_base_url,
                                           api_key=s.llm_api_key.get_secret_value(),
                                           auto_reload=s.llm_auto_reload, timeout=s.llm_timeout))
    papers_dir = Path(args.papers_dir)
    store_dir = Path(args.store_dir)

    rows, records = [], []
    for cs in args.chunk_sizes:
        for rt in args.retrievers:
            print(f"Running chunk_size={cs}, retriever={rt} ...")
            done = list(records)  # earlier setups' records, kept in every progress save
            row, recs = run_config(
                testset, cs, rt, args.k, args.with_generation, evaluator, papers_dir, store_dir,
                with_citations=args.with_citations, judge=judge, saved_answers=saved_answers,
                on_answer=(lambda recs, done=done: save_per_question(done + recs)) if answering else None,
                embedding_model=args.embedding_model)
            rows.append(row)
            records.extend(recs)
            if row.get("stopped_early"):
                break
        if rows and rows[-1].get("stopped_early"):
            break

    results = pd.DataFrame(rows).round(3)
    results.to_csv(out, index=False)
    print("\n", results.to_string(index=False))

    per_question = pd.DataFrame(records)
    save_per_question(records)
    saved = [out, per_question_path]

    breakdowns = [summarize_by(per_question, col, args.k) for col in BREAKDOWNS
                  if per_question[col].nunique() > 1]
    if breakdowns:
        breakdown = pd.concat(breakdowns).round(3)
        breakdown_path = out.with_name(f"{out.stem}_breakdown.csv")
        breakdown.to_csv(breakdown_path, index=False)
        saved.append(breakdown_path)
        for name, part in breakdown.groupby("breakdown", sort=False):
            for metric in (f"recall@{args.k}", f"mrr@{args.k}", f"ndcg@{args.k}", "citation_accuracy",
                           "correctness"):
                if metric not in part.columns:
                    continue
                print(f"\n{metric} by {name}:")
                print(part.pivot_table(index=["group", "chunk_size"], columns="retriever",
                                       values=metric, sort=False).to_string())

    print("\nSaved to " + ", ".join(str(x) for x in saved))
    if rows and rows[-1].get("stopped_early"):
        again = "the same command" + (" with --resume" if not args.resume else "")
        sys.exit(f"\nStopped early, results above are partial: {rows[-1]['stopped_early']}\n"
                 f"Fix the LLM, then run {again} to continue where it stopped.")


if __name__ == "__main__":
    main()
