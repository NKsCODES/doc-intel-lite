"""Benchmark quantized vs higher-precision GGUF models on CPU.

For each model it records file size, load time, memory growth (RSS), generation speed
(tokens/sec), and answer accuracy on a small grounded QA set, so the size/speed/quality
trade-off of quantization is measured rather than assumed.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable

import polars as pl
import psutil

from .chunking import Chunk
from .llm import LLM, build_prompt


@dataclass(frozen=True)
class QAItem:
    question: str
    context: str
    expected: str  # answer counts as correct if this text appears in it (case-insensitive)


@dataclass(frozen=True)
class ModelSpec:
    name: str        # e.g. "llama-3.2-3b-Q4_K_M"
    path: str        # path to the .gguf file
    quant: str       # e.g. "Q4_K_M", "Q8_0", "F16"


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1e6


def benchmark(specs: list[ModelSpec], qa: list[QAItem], load: Callable[[ModelSpec], LLM],
              max_tokens: int = 64) -> pl.DataFrame:
    rows = []
    for spec in specs:
        size_mb = os.path.getsize(spec.path) / 1e6 if os.path.exists(spec.path) else float("nan")
        rss_before = _rss_mb()
        t0 = time.perf_counter()
        llm = load(spec)
        load_s = time.perf_counter() - t0
        rss_growth = _rss_mb() - rss_before

        correct, tokens, gen_s = 0, 0, 0.0
        for item in qa:
            prompt = build_prompt(item.question, [Chunk("c0", "qa", 1, item.context)])
            t1 = time.perf_counter()
            text, n = llm.generate(prompt, max_tokens=max_tokens)
            gen_s += time.perf_counter() - t1
            tokens += n
            correct += int(item.expected.lower() in text.lower())

        rows.append({
            "model": spec.name, "quant": spec.quant, "file_mb": round(size_mb, 1),
            "load_s": round(load_s, 2), "rss_growth_mb": round(rss_growth, 1),
            "tokens_per_s": round(tokens / gen_s, 2) if gen_s > 0 else None,
            "accuracy": round(correct / len(qa), 3) if qa else None,
        })
        del llm
    return pl.DataFrame(rows)
