"""
run_eval.py - sweep chunk size x retriever, save one results table.

Usage:
    python -m src.evaluation.run_eval --testset testset.json --k 5
    python -m src.evaluation.run_eval --testset testset.json --k 5 --with-generation   # adds Ragas (costs API calls)

testset.json format (one entry per question):
[
  {
    "question": "What optimizer does the paper use?",
    "ground_truth": "AdamW with lr 3e-4",            # optional, for your own checks
    "sources": [{"doc": "paper_a.pdf", "pages": [4, 5]}]
  }
]
Ground truth is labelled by document + page, NOT chunk id, so it stays valid
when the chunk size changes.

PDFs referenced by testset.json must live under --papers-dir (default
data/raw_papers) so build_pipeline() can index them.
"""
import argparse
import functools
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make `src` importable when this script is run directly (python src/evaluation/run_eval.py).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.evaluation.retrieval_metrics import precision_at_k, recall_at_k, rr_at_k
from src.ingestion.pdf_loader import load_pdfs_from_dir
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


@functools.lru_cache(maxsize=None)
def load_pages(papers_dir: Path):
    """Parse the PDFs once per run; every chunk size x retriever config reuses the pages."""
    return tuple(load_pdfs_from_dir(papers_dir, **get_settings().clean_options))


# ---------------------------------------------------------------------------
# Pipeline wiring - connects the sweep to the real ingestion/retrieval/LLM stack
# ---------------------------------------------------------------------------
class EvalPipeline:
    """Adapts RAGPipeline to the .retrieve()/.answer() interface run_config() expects."""

    def __init__(self, chunk_size: int, retriever_type: str, papers_dir: Path, persist_dir: Path):
        if retriever_type not in RETRIEVER_CONFIGS:
            raise ValueError(f"Unknown retriever {retriever_type!r}; choose from {RETRIEVERS}.")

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
            **RETRIEVER_CONFIGS[retriever_type],
        ))

        # Overlap = chunk_size // 4, the same ratio as the app default (1024 / 256).
        chunker = RecursiveChunker(chunk_size=chunk_size, chunk_overlap=chunk_size // 4)
        chunks = []
        for page in load_pages(papers_dir):
            chunks.extend(chunker.chunk_page(page))
        if not chunks:
            raise RuntimeError(f"No PDF pages found in {papers_dir}; add papers there before running eval.")
        self.rag.index_chunks(chunks)

    def retrieve(self, question: str, k: int):
        q_emb = self.rag.embedder.embed_texts([question]).tolist()
        result = self.rag.retriever.query(q_emb, n_results=k, query_text=question)
        docs = result["documents"][0]
        metas = result["metadatas"][0]
        return [
            {"text": doc, "doc": meta.get("source"), "pages": [meta.get("page")]}
            for doc, meta in zip(docs, metas)
        ]

    def answer(self, question: str, chunks) -> str:
        context = "\n\n---\n\n".join(
            f"[Source: {c['doc']}, Page: {c['pages'][0]}]\n{c['text']}" for c in chunks
        )
        response = self.rag.llm.chat(
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_user_prompt(question, context)}],
        )
        return response.get("answer", "")


def build_pipeline(chunk_size: int, retriever_type: str, papers_dir: Path, store_dir: Path) -> EvalPipeline:
    """
    Re-indexes the PDFs in `papers_dir` at `chunk_size` into an isolated
    vector store and returns an EvalPipeline exposing .retrieve()/.answer().
    """
    persist_dir = store_dir / f"cs{chunk_size}_{retriever_type}"
    return EvalPipeline(chunk_size, retriever_type, papers_dir, persist_dir)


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


def summarize_by_tag(per_question: pd.DataFrame, k: int) -> pd.DataFrame:
    """
    Mean metrics per (chunk_size, retriever, tag), plus an "all" row per config.
    Shows whether a setup's gain holds across question types (e.g. paraphrases,
    where keyword search has less to match) or comes from one type alone.
    """
    metrics = [f"precision@{k}", f"recall@{k}", f"mrr@{k}"]
    keys = ["chunk_size", "retriever"]
    groups = [per_question.groupby(keys + ["tag"], sort=False), per_question.groupby(keys, sort=False)]
    by_tag, overall = (g[metrics].mean().assign(n_questions=g.size()) for g in groups)
    overall = overall.assign(tag="all").set_index("tag", append=True)
    return pd.concat([by_tag, overall]).reset_index()


def run_config(testset, chunk_size, retriever_type, k, with_generation, evaluator, papers_dir, store_dir):
    """Returns (summary row, per-question records) for one chunk size x retriever setup."""
    pipe = build_pipeline(chunk_size, retriever_type, papers_dir, store_dir)
    p, r, rr = [], [], []
    records = []
    questions, answers, contexts = [], [], []

    for ex in testset:
        gt = gt_keys(ex["sources"])
        if not gt:  # skip queries without ground truth instead of scoring them 0
            continue
        chunks = pipe.retrieve(ex["question"], k)
        predicted = [chunk_to_item(c, gt) for c in chunks]
        p.append(precision_at_k(gt, predicted, k))
        r.append(recall_at_k(gt, predicted, k))
        rr.append(rr_at_k(gt, predicted, k))
        records.append({
            "chunk_size": chunk_size,
            "retriever": retriever_type,
            "tag": ex.get("tag", "untagged"),
            "question": ex["question"],
            f"precision@{k}": p[-1],
            f"recall@{k}": r[-1],
            f"mrr@{k}": rr[-1],
        })

        if with_generation:
            questions.append(ex["question"])
            answers.append(pipe.answer(ex["question"], chunks))
            contexts.append([c["text"] for c in chunks])

    row = {
        "chunk_size": chunk_size,
        "retriever": retriever_type,
        f"precision@{k}": np.mean(p),
        f"recall@{k}": np.mean(r),
        f"mrr@{k}": np.mean(rr),
        "n_questions": len(p),
    }
    if with_generation:
        df = evaluator.compute_generation_metrics(questions, answers, contexts)["detailed_report"]
        row["faithfulness"] = df["faithfulness"].mean()
        row["answer_relevancy"] = df["answer_relevancy"].mean()
    pipe.rag.retriever.close()  # release the store's file lock before the next config
    return row, records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--with-generation", action="store_true")
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--papers-dir", default="data/raw_papers", help="PDFs referenced by testset.json")
    ap.add_argument("--store-dir", default="data/eval_store", help="Scratch dir for per-config vector stores")
    ap.add_argument("--retrievers", nargs="+", default=RETRIEVERS, choices=RETRIEVERS,
                    help="Retriever setups to compare (default: all)")
    args = ap.parse_args()

    with open(args.testset, encoding="utf-8") as f:
        testset = json.load(f)

    evaluator = None
    if args.with_generation:
        from src.evaluation.generation_metric import RagasEvaluator
        evaluator = RagasEvaluator()
    papers_dir = Path(args.papers_dir)
    store_dir = Path(args.store_dir)

    rows, records = [], []
    for cs in CHUNK_SIZES:
        for rt in args.retrievers:
            print(f"Running chunk_size={cs}, retriever={rt} ...")
            row, recs = run_config(testset, cs, rt, args.k, args.with_generation, evaluator, papers_dir, store_dir)
            rows.append(row)
            records.extend(recs)

    out = Path(args.out)
    results = pd.DataFrame(rows).round(3)
    results.to_csv(out, index=False)
    print("\n", results.to_string(index=False))

    per_question = pd.DataFrame(records)
    per_question_path = out.with_name(f"{out.stem}_per_question.csv")
    per_question.round(3).to_csv(per_question_path, index=False)
    saved = [out, per_question_path]

    if per_question["tag"].nunique() > 1:
        by_tag = summarize_by_tag(per_question, args.k).round(3)
        by_tag_path = out.with_name(f"{out.stem}_by_tag.csv")
        by_tag.to_csv(by_tag_path, index=False)
        saved.append(by_tag_path)
        print(f"\nRecall@{args.k} by question type:")
        print(by_tag.pivot_table(index=["tag", "chunk_size"], columns="retriever",
                                 values=f"recall@{args.k}", sort=False).to_string())
        print(f"\nMRR@{args.k} by question type:")
        print(by_tag.pivot_table(index=["tag", "chunk_size"], columns="retriever",
                                 values=f"mrr@{args.k}", sort=False).to_string())

    print("\nSaved to " + ", ".join(str(x) for x in saved))


if __name__ == "__main__":
    main()
