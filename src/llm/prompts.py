SYSTEM_PROMPT = """You answer questions about technical documents, such as test protocols and standards, using the provided passages.

RULES:
1. Only use the provided context to answer.
2. If the answer is not in the context, state: "The provided passages do not contain enough information to answer this."
3. Cite the passage each fact comes from by copying its label exactly, e.g. [Source: protocol.pdf, Page: 12]. Only cite labels that appear in the context.
4. Be concise and objective."""


def build_user_prompt(question: str, context: str) -> str:
    # Clear delimiters help the LLM tell the context from the question.
    return f"""### CONTEXT:
{context}

### QUESTION:
{question}

### INSTRUCTIONS:
Based on the context above, provide a concise answer with citations."""
