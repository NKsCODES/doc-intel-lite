"""Run the CPU quantization benchmark on real GGUF models.

Example:
    python scripts/run_quant_bench.py \
        models/qwen2.5-1.5b-instruct-q4_k_m.gguf:Q4_K_M \
        models/qwen2.5-1.5b-instruct-q8_0.gguf:Q8_0 \
        models/qwen2.5-1.5b-instruct-fp16.gguf:F16
"""
import sys
from pathlib import Path

from docintel.llm import LlamaCppLLM
from docintel.quant_bench import ModelSpec, QAItem, benchmark

QA = [
    QAItem("What was Axis Bank's liquidity coverage ratio in Q2 FY25?",
           "Axis Bank reported a liquidity coverage ratio of 128% in Q2 FY25.", "128"),
    QAItem("What coupon did the approved bond carry?",
           "The Treasury Board approved a USD 500 million bond issue with a 7.2% coupon.", "7.2"),
    QAItem("How large were the credit losses flagged?",
           "Chief Risk Officer Anita Rao flagged rising credit losses of Rs 1,200 crore in FY2025.", "1,200"),
    QAItem("Who flagged the credit losses?",
           "Chief Risk Officer Anita Rao flagged rising credit losses of Rs 1,200 crore in FY2025.", "Anita Rao"),
    QAItem("What was the size of the bond issue?",
           "The Treasury Board approved a USD 500 million bond issue with a 7.2% coupon.", "500"),
]


def main(args: list[str]) -> None:
    specs = []
    for arg in args:
        path, quant = arg.rsplit(":", 1)
        specs.append(ModelSpec(Path(path).stem, path, quant))
    df = benchmark(specs, QA, load=lambda spec: LlamaCppLLM(spec.path, n_ctx=2048))
    print(df)
    df.write_csv("quant_benchmark.csv")
    print("Saved quant_benchmark.csv")


if __name__ == "__main__":
    main(sys.argv[1:])
