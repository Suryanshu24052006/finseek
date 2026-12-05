"""Answer a question from retrieved passages, with numbered citations that are checked.

The generator only sees the top-k passages. Its answer must cite them as [1], [2], ...;
`check_citations` flags answers with no citation or with a number that was never shown,
which is the cheapest guard against made-up sources.
"""
from __future__ import annotations

import os
import re

SYSTEM = ("You answer personal-finance and investing questions using ONLY the numbered sources. "
          "Cite every claim with its source number in square brackets, like [2]. "
          "If the sources do not contain the answer, say so in one sentence. "
          "Keep the answer under 120 words. This is general information, not financial advice.")


def build_messages(question: str, passages: list[str], max_chars: int = 1200) -> list[dict]:
    sources = "\n\n".join(f"[{i + 1}] {p[:max_chars]}" for i, p in enumerate(passages))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Sources:\n{sources}\n\nQuestion: {question}"}]


def check_citations(answer: str, n_passages: int) -> dict:
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
    invalid = [n for n in cited if not 1 <= n <= n_passages]
    return {"cited": cited, "invalid": invalid, "has_citation": bool(cited), "ok": bool(cited) and not invalid}


class LocalGenerator:
    """A small open instruction model run with transformers (works on a CPU Space, faster on GPU)."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-0.5B-Instruct", max_new_tokens: int = 220):
        from transformers import pipeline
        self.pipe = pipeline("text-generation", model=model_id, device_map="auto")
        self.max_new_tokens = max_new_tokens

    def __call__(self, messages: list[dict]) -> str:
        out = self.pipe(messages, max_new_tokens=self.max_new_tokens, do_sample=False)
        return out[0]["generated_text"][-1]["content"].strip()


class APIGenerator:
    """Any OpenAI-compatible chat endpoint (OPENAI_BASE_URL, OPENAI_API_KEY, FINSEEK_LLM)."""

    def __init__(self, model: str | None = None):
        import requests
        self.requests = requests
        self.url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        self.key = os.environ["OPENAI_API_KEY"]
        self.model = model or os.environ.get("FINSEEK_LLM", "gpt-4o-mini")

    def __call__(self, messages: list[dict]) -> str:
        r = self.requests.post(self.url, headers={"Authorization": f"Bearer {self.key}"}, timeout=60,
                               json={"model": self.model, "messages": messages, "temperature": 0})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


def answer(question: str, retriever, corpus: dict[str, str], generator, k: int = 5) -> dict:
    hits = retriever.search({"q": question}, k=k)["q"]
    ids = sorted(hits, key=lambda d: -hits[d])[:k]
    passages = [corpus[d] for d in ids]
    text = generator(build_messages(question, passages))
    return {"answer": text, "sources": [{"id": d, "score": hits[d], "text": corpus[d]} for d in ids],
            "citations": check_citations(text, len(passages))}
