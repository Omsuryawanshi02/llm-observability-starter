import pytest
from llm_obs.pricing import compute_cost, known_models


def test_known_models_nonempty() -> None:
    assert len(known_models()) > 0


def test_gpt4o_cost() -> None:
    # 1M input @ $2.50 + 1M output @ $10.00 = $12.50
    cost = compute_cost("gpt-4o", 1_000_000, 1_000_000)
    assert cost == pytest.approx(12.50)


def test_only_input_tokens() -> None:
    cost = compute_cost("gpt-4o", 1_000_000, 0)
    assert cost == pytest.approx(2.50)


def test_zero_tokens() -> None:
    assert compute_cost("gpt-4o", 0, 0) == pytest.approx(0.0)


def test_unknown_model_returns_none() -> None:
    assert compute_cost("some-model-that-doesnt-exist", 100, 100) is None


def test_prefix_fallback() -> None:
    # gpt-4o-2099-xx doesn't exist exactly but should fall back to gpt-4o pricing
    cost = compute_cost("gpt-4o-2099-xx", 1_000_000, 0)
    assert cost == pytest.approx(2.50)


def test_mini_cheaper_than_full() -> None:
    full = compute_cost("gpt-4o", 100_000, 100_000)
    mini = compute_cost("gpt-4o-mini", 100_000, 100_000)
    assert full is not None and mini is not None
    assert mini < full

def test_mock_demo_and_ollama_models_have_zero_cost() -> None:
    assert compute_cost("mock-model", 1000, 1000) == 0.0
    assert compute_cost("demo-model", 1000, 1000) == 0.0
    assert compute_cost("ollama/llama3", 1000, 1000) == 0.0

def test_unknown_model_still_returns_none() -> None:
    assert compute_cost("unknown-provider-model", 100, 100) is None


def test_longest_prefix_match_prefers_gpt4o_mini_over_gpt4o() -> None:
    cost = compute_cost("gpt-4o-mini-2025-01-01", 1_000_000, 1_000_000)
    assert cost == pytest.approx(0.75)


@pytest.mark.parametrize(
    ("model", "input_tokens", "output_tokens", "expected"),
    [
        ("gpt-4o-2024-11-20", 1_000_000, 1_000_000, 12.50),
        ("gpt-4o-2024-08-06", 500_000, 500_000, 6.25),
        ("gpt-4o-mini", 1_000_000, 1_000_000, 0.75),
        ("gpt-4-turbo", 1_000_000, 1_000_000, 40.00),
        ("gpt-4", 1_000_000, 1_000_000, 90.00),
        ("gpt-3.5-turbo", 1_000_000, 1_000_000, 2.00),
        ("claude-3-5-sonnet-20241022", 1_000_000, 1_000_000, 18.00),
        ("claude-3-5-haiku-20241022", 1_000_000, 1_000_000, 4.80),
        ("claude-3-opus-20240229", 1_000_000, 1_000_000, 90.00),
        ("claude-3-haiku-20240307", 1_000_000, 1_000_000, 1.50),
        ("claude-opus-4-8", 1_000_000, 1_000_000, 90.00),
        ("claude-sonnet-4-6", 1_000_000, 1_000_000, 18.00),
        ("claude-haiku-4-5-20251001", 1_000_000, 1_000_000, 4.80),
        ("gemini-1.5-pro", 1_000_000, 1_000_000, 14.00),
        ("gemini-1.5-flash", 1_000_000, 1_000_000, 0.375),
        ("gemini-1.0-pro", 1_000_000, 1_000_000, 2.00),
        ("Mock-Model", 10_000, 10_000, 0.0),
        ("DEMO-v2", 10_000, 10_000, 0.0),
        ("Ollama/llama3.2", 10_000, 10_000, 0.0),
    ],
)
def test_model_pricing_entries(
    model: str, input_tokens: int, output_tokens: int, expected: float
) -> None:
    assert compute_cost(model, input_tokens, output_tokens) == pytest.approx(expected)