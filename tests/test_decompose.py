import numpy as np

from src.rag_pipeline.pipeline import RAGPipeline
from src.retrieval.decompose import QueryDecomposer, build_messages, interleave_results, parse_sub_queries

Q = "What weight does Safety Assist carry, and what is the maximum LSS score?"


def test_parse_strips_list_markers_and_headers():
    reply = "Lookups:\n1. What weight does Safety Assist carry in the overall rating?\n" \
            "2) What is the maximum LSS score?\n"
    assert parse_sub_queries(reply, Q) == [
        "What weight does Safety Assist carry in the overall rating?",
        "What is the maximum LSS score?",
    ]


CCF = "What is the CCFhol scenario, and how many points does it earn for 20 km/h?"


def test_parse_handles_bullets_quotes_and_duplicates():
    reply = '- "What is the CCFhol scenario?"\n* What is the CCFhol scenario?\n• How many points for 20 km/h?'
    assert parse_sub_queries(reply, CCF) == ["What is the CCFhol scenario?", "How many points for 20 km/h?"]


def test_parse_drops_comments_that_are_not_questions():
    reply = "What is the CCFhol scenario?\nHow many points for 20 km/h?\nNote that I kept the wording."
    assert parse_sub_queries(reply, CCF) == ["What is the CCFhol scenario?", "How many points for 20 km/h?"]


def test_off_topic_sub_questions_fall_back_to_the_original():
    # The model answered the prompt's examples instead of splitting the user's question
    reply = "What is the minimum ambient temperature for the tests?\nWhat tyre pressure is used for the test?"
    assert parse_sub_queries(reply, CCF) == [CCF]


def test_single_line_or_empty_reply_keeps_the_original_question():
    assert parse_sub_queries("What is the CCFhol scenario?", Q) == [Q]
    assert parse_sub_queries("", Q) == [Q]


def test_parse_keeps_at_most_max_parts():
    question = "What are the CCRs, CCRm, CCRb, CCFtap and CCFhol test speeds?"
    reply = "\n".join(f"What is the {s} test speed?" for s in ["CCRs", "CCRm", "CCRb", "CCFtap", "CCFhol"])
    assert len(parse_sub_queries(reply, question, max_parts=3)) == 3


class _LLM:
    def __init__(self, reply, status="success"):
        self.reply, self.status, self.calls = reply, status, []

    def chat(self, system, messages):
        self.calls.append((system, messages))
        return {"answer": self.reply, "status": self.status}


def test_split_sends_no_system_message_and_caches():
    llm = _LLM("What weight does Safety Assist carry?\nWhat is the maximum LSS score?")
    dec = QueryDecomposer(llm)
    first = dec.split(Q)
    assert first == ["What weight does Safety Assist carry?", "What is the maximum LSS score?"]
    assert dec.split(Q) == first
    assert len(llm.calls) == 1
    assert llm.calls[0][0] == ""
    assert llm.calls[0][1] == build_messages(Q)


def test_messages_put_the_examples_in_earlier_turns():
    messages = build_messages(Q, max_parts=3)
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant", "user"]
    assert "at most 3 questions" in messages[0]["content"]
    assert messages[-1]["content"] == f"Question: {Q}"


def test_llm_failure_falls_back_to_the_question_and_is_not_cached():
    dec = QueryDecomposer(_LLM("❌ Connection Error", status="error"))
    assert dec.split(Q) == [Q]
    assert Q not in dec.cache


def _result(ids):
    return {"ids": [ids], "documents": [[f"text {i}" for i in ids]],
            "metadatas": [[{"id": i} for i in ids]]}


def test_interleave_takes_each_lists_best_first_and_skips_duplicates():
    merged = interleave_results([_result(["a", "b", "c"]), _result(["b", "d", "e"])], k=4)
    assert merged["ids"][0] == ["a", "b", "d", "c"]
    assert merged["documents"][0] == ["text a", "text b", "text d", "text c"]
    assert [m["id"] for m in merged["metadatas"][0]] == ["a", "b", "d", "c"]


def test_interleave_with_short_lists():
    merged = interleave_results([_result(["a"]), _result(["b", "c", "d"])], k=5)
    assert merged["ids"][0] == ["a", "b", "c", "d"]


class _Embedder:
    def embed_texts(self, texts):
        return np.zeros((len(texts), 3))


class _Retriever:
    def __init__(self):
        self.queries = []

    def query(self, q_emb, n_results, filter_dict=None, query_text=None):
        self.queries.append(query_text)
        tag = "x" if "weight" in query_text else "y"
        return _result([f"{tag}{i}" for i in range(n_results)])


def _pipeline(decomposer):
    rag = RAGPipeline.__new__(RAGPipeline)  # skip model loading
    rag.embedder, rag.retriever, rag.top_k, rag.decomposer = _Embedder(), _Retriever(), 4, decomposer
    return rag


def test_pipeline_retrieves_once_per_sub_question_and_interleaves():
    llm = _LLM("What weight does Safety Assist carry?\nWhat is the maximum LSS score?")
    rag = _pipeline(QueryDecomposer(llm))
    result = rag.retrieve(Q)
    assert rag.retriever.queries == ["What weight does Safety Assist carry?", "What is the maximum LSS score?"]
    assert result["ids"][0] == ["x0", "y0", "x1", "y1"]
    assert result["queries"] == rag.retriever.queries


def test_pipeline_without_decomposer_runs_the_question_once():
    rag = _pipeline(None)
    result = rag.retrieve(Q, k=2)
    assert rag.retriever.queries == [Q]
    assert result["ids"][0] == ["x0", "x1"]
    assert result["queries"] == [Q]
