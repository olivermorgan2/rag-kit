"""Token estimation.

rag-kit deliberately avoids a tokenizer dependency: chunk sizing and cost
estimates only need to be approximately right, and the actual tokenizer varies
by embedding model anyway. The ~4 chars/token heuristic tracks OpenAI-family
tokenizers within ~15% on English prose.
"""


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)
