import math

from docintel.chunking import Chunk
from docintel.llm import FakeLLM, answer, build_prompt
from docintel.quant_bench import ModelSpec, QAItem, benchmark


def test_prompt_is_grounded_and_cites_sources():
    prompt = build_prompt("What was the ratio?", [Chunk("c0", "a.pdf", 2, "Ratio was 128%.")])
    assert "ONLY the sources" in prompt
    assert "[1] (a.pdf p.2) Ratio was 128%." in prompt
    assert "Not found in the documents." in prompt


def test_answer_without_context_refuses():
    assert answer(FakeLLM(), "Anything?", []) == "Not found in the documents."


def test_benchmark_reports_size_speed_memory_and_accuracy():
    qa = [
        QAItem("What was the LCR?", "The LCR was 128%. It is reviewed quarterly.", "128%"),
        QAItem("Who approved the bond?", "The Treasury Board approved it. Coupon 7.2%.", "Treasury Board"),
    ]
    specs = [ModelSpec("fake-q4", "missing-q4.gguf", "Q4_K_M"), ModelSpec("fake-f16", "missing-f16.gguf", "F16")]
    df = benchmark(specs, qa, load=lambda spec: FakeLLM())
    assert df.columns == ["model", "quant", "file_mb", "load_s", "rss_growth_mb", "tokens_per_s", "accuracy"]
    assert df.height == 2
    assert df["accuracy"].to_list() == [1.0, 1.0]
    assert all(v > 0 for v in df["tokens_per_s"].to_list())
    assert math.isnan(df["file_mb"][0])
