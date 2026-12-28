SYSTEM_PROMPT = """You answer questions about technical documents, such as test protocols and standards, using the provided passages.

RULES:
1. Only use the provided context to answer.
2. If the answer is not in the context, state: "The provided passages do not contain enough information to answer this."
3. Cite the passage each fact comes from by copying its label exactly, e.g. [Source: protocol.pdf, Page: 12]. Only cite labels that appear in the context.
4. When the question names a protocol or test, answer from that protocol's passages.
5. Tables may appear with one cell per line: the first lines are the column headers, and each following group of lines is one row. Read them as tables; a value in such a table is in the context.
6. When the question gives a value and asks which colour, verdict, band or score it gets, check the value against the lower and upper bound of each band and answer with the band that contains it. Show the check in one line, e.g. "0.6: 0.500 ≤ 0.6 < 0.750 → Orange".
7. Be concise and objective."""


def build_user_prompt(question: str, context: str) -> str:
    # Clear delimiters help the LLM tell the context from the question.
    return f"""### CONTEXT:
{context}

### QUESTION:
{question}

### INSTRUCTIONS:
Based on the context above, provide a concise answer with citations."""
