"""
Query decomposition for questions that need several sections (issue #20).

A question such as "What weight does Safety Assist carry in the overall rating, and what is
the maximum Lane Support Systems score?" needs two pages from two protocols. A single
retrieval pass ranks passages by their match to the whole question, so the five slots
tend to go to whichever part matches best. The decomposer asks the LLM to split the
question into standalone lookups; each is retrieved separately and the result lists are
interleaved, so every part gets its best passages into the top k.

A question about one thing comes back unchanged, and any LLM failure falls back to the
original question, so decomposition can only add retrieval passes, never lose the question.
"""
import logging
import re
from typing import Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

DECOMPOSE_PROMPT = """Does the question ask for two or more separate facts? If it does, rewrite it as one standalone question per fact. Use the question's own words, keep the protocol, test or term it names in every question, and add nothing else. If it asks for one fact, repeat it unchanged.

Write at most {max_parts} questions, one per line, and nothing else."""

# Worked examples, sent as earlier chat turns: a small model copies the format of a turn it
# has "written" more reliably than examples inside the instruction, which it may answer.
EXAMPLES = [
    ("What is the minimum ambient temperature for the tests?",
     "What is the minimum ambient temperature for the tests?"),
    ("How long must the vehicle soak before the test, and what tyre pressure is used?",
     "How long must the vehicle soak before the test?\nWhat tyre pressure is used for the test?"),
]

# "1.", "2)", "-", "*", "•", "Q1:" and similar list markers at the start of a line
_LIST_MARKER = re.compile(r"^\s*(?:[-*•]+|\(?\d+[.):]|q\d+[.):]|lookup\s*\d*[.):])\s*", re.IGNORECASE)
_STOPWORDS = {
    "the", "and", "for", "what", "which", "how", "many", "much", "does", "is", "are", "was",
    "with", "that", "this", "from", "into", "when", "who", "why", "where", "can", "its", "per",
    "used", "use", "of", "in", "on", "to", "a", "an", "be", "by", "do", "it", "or", "at",
}


def _content_words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS and len(w) > 1}


def _stays_on_topic(part: str, question: str) -> bool:
    """At least half of a sub-question's content words come from the question itself."""
    words = _content_words(part)
    return bool(words) and len(words & _content_words(question)) >= len(words) / 2


def build_messages(question: str, max_parts: int = 3) -> List[Dict[str, str]]:
    """The chat turns sent to the LLM: instruction with the first example, then the rest."""
    instruction = DECOMPOSE_PROMPT.format(max_parts=max_parts)
    messages: List[Dict[str, str]] = []
    for i, (example_q, example_a) in enumerate(EXAMPLES):
        prefix = instruction + "\n\n" if i == 0 else ""
        messages.append({"role": "user", "content": f"{prefix}Question: {example_q}"})
        messages.append({"role": "assistant", "content": example_a})
    messages.append({"role": "user", "content": f"Question: {question}"})
    return messages


def parse_sub_queries(text: str, question: str, max_parts: int = 3) -> List[str]:
    """
    Sub-questions from the LLM's reply, one per line. Lines that aren't questions (headers,
    comments) are dropped. Returns [question] when fewer than two remain, or when any of
    them drifts off the question's topic: a model that invents facts or answers the
    examples must not replace the user's question.
    """
    parts: List[str] = []
    for line in (text or "").splitlines():
        line = _LIST_MARKER.sub("", line).strip().strip('"').strip()
        if not line.endswith("?") or len(line) < 8:
            continue
        if line.lower() not in (p.lower() for p in parts):
            parts.append(line)
    parts = parts[:max_parts]
    if len(parts) < 2 or not all(_stays_on_topic(p, question) for p in parts):
        return [question]
    return parts


class QueryDecomposer:
    """
    Splits a question into sub-questions with the LLM.

    `cache` (question -> sub-questions) avoids asking again for a question already split;
    the benchmark persists it so retrieval variants can be compared without the LLM.
    """

    def __init__(self, llm, max_parts: int = 3, cache: Optional[Dict[str, List[str]]] = None):
        self.llm = llm
        self.max_parts = max_parts
        self.cache = cache if cache is not None else {}

    def split(self, question: str) -> List[str]:
        if question in self.cache:
            return list(self.cache[question])
        # No system message: works with chat templates that reject that role (Mistral).
        response = self.llm.chat(system="", messages=build_messages(question, self.max_parts))
        if response.get("status") != "success":
            logger.warning("Query decomposition failed, using the question as is: %s",
                           str(response.get("answer", ""))[:200])
            return [question]  # not cached: a later call may succeed
        parts = parse_sub_queries(response.get("answer", ""), question, self.max_parts)
        self.cache[question] = parts
        return list(parts)


def interleave_results(results: Sequence[Dict], k: int) -> Dict:
    """
    Merge several retriever.query() results (one per sub-question) into one of k passages:
    each list's 1st passage, then each list's 2nd, and so on, skipping passages already taken.
    Every sub-question thus gets its best passage in before any gets its second.
    """
    lists = [list(zip(r["ids"][0], r["documents"][0], r["metadatas"][0])) for r in results]
    ids, docs, metas = [], [], []
    seen = set()
    for rank in range(max((len(l) for l in lists), default=0)):
        for hits in lists:
            if rank >= len(hits) or len(ids) >= k:
                continue
            doc_id, text, meta = hits[rank]
            key = doc_id if doc_id is not None else text
            if key in seen:
                continue
            seen.add(key)
            ids.append(doc_id)
            docs.append(text)
            metas.append(meta)
    return {"ids": [ids], "documents": [docs], "metadatas": [metas]}
