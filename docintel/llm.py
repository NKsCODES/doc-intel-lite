"""Local LLM access for on-prem, CPU-only deployment.

`LlamaCppLLM` loads a quantized GGUF model with llama.cpp (no GPU, no network).
`FakeLLM` returns deterministic answers so tests and CI run without model weights.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

from .chunking import Chunk


class LLM(Protocol):
    def generate(self, prompt: str, max_tokens: int = 256) -> tuple[str, int]:
        """Return (text, number_of_generated_tokens)."""


class LlamaCppLLM:
    def __init__(self, model_path: str, n_ctx: int = 4096, n_threads: int | None = None,
                 temperature: float = 0.1):
        from llama_cpp import Llama  # imported lazily: optional dependency

        self.temperature = temperature
        self.model = Llama(model_path=model_path, n_ctx=n_ctx, n_gpu_layers=0,
                           n_threads=n_threads or os.cpu_count(), verbose=False)

    def generate(self, prompt: str, max_tokens: int = 256) -> tuple[str, int]:
        out = self.model(prompt, max_tokens=max_tokens, temperature=self.temperature, stop=["\n\nQuestion:"])
        return out["choices"][0]["text"].strip(), out["usage"]["completion_tokens"]


@dataclass
class FakeLLM:
    """Echoes the first sentence of the first context block, for tests."""
    tokens_per_call: int = 20

    def generate(self, prompt: str, max_tokens: int = 256) -> tuple[str, int]:
        source_line = prompt.split("\n[1] (", 1)[-1].split("\n", 1)[0]
        context = source_line.split(") ", 1)[-1].strip()
        return (context.split(". ")[0] + " [1]").strip(), min(self.tokens_per_call, max_tokens)


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    """Grounded prompt: answer only from numbered sources and cite them."""
    sources = "\n".join(f"[{i}] ({c.source} p.{c.page}) {c.text}" for i, c in enumerate(chunks, start=1))
    return (
        "You answer questions about financial documents using ONLY the sources below.\n"
        "Cite sources like [1]. If the sources do not contain the answer, say \"Not found in the documents.\"\n\n"
        f"Sources:\n{sources}\n\nQuestion: {question}\nAnswer:"
    )


def answer(llm: LLM, question: str, chunks: list[Chunk], max_tokens: int = 256) -> str:
    if not chunks:
        return "Not found in the documents."
    text, _ = llm.generate(build_prompt(question, chunks), max_tokens=max_tokens)
    return text
