"""Tests for evaluation metrics and hybrid scorer."""

from __future__ import annotations

from evaluation.metrics import (
    bleu_score,
    grammar_heuristic_score,
    response_length_score,
    rouge_l_score,
    safety_score,
)
from evaluation.scorer import HybridEvaluator


def test_bleu_and_rouge_identical():
    text = "Thank you for your email. I have processed your refund."
    assert bleu_score(text, text) > 50
    assert rouge_l_score(text, text) > 50


def test_length_and_grammar():
    assert response_length_score("short") < response_length_score(
        "This is a reasonably long professional email reply with enough detail."
    )
    assert grammar_heuristic_score("This is a proper sentence.") >= 80


def test_safety_flags_toxic():
    score, flags = safety_score("You are an idiot and I hate you")
    assert score < 100
    assert flags


def test_hybrid_evaluator_offline(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("ALLOW_OFFLINE_MODE", "true")
    monkeypatch.setenv("BERTSCORE_ENABLED", "false")
    from config import reload_settings

    reload_settings()

    class FakeComputer:
        def compute(self, reference, hypothesis, email_body="", similarity_scores=None):
            from evaluation.metrics import MetricScores

            return MetricScores(
                semantic_similarity=75.0,
                embedding_cosine=80.0,
                bleu=40.0,
                rouge_l=45.0,
                completeness=70.0,
                grammar=90.0,
                readability=80.0,
                response_length=95.0,
                retrieval_quality=82.0,
                safety=100.0,
            )

    evaluator = HybridEvaluator(metric_computer=FakeComputer(), use_judge=True)
    report = evaluator.evaluate(
        email_body="Please refund order 123. When will I get my money?",
        generated_reply=(
            "I've processed a refund for order 123. Please allow 5–7 business days. "
            "Let me know if it does not appear."
        ),
        reference_reply=(
            "Your refund for order 123 has been processed and should appear in 5–7 days."
        ),
        similarity_scores=[0.82, 0.77, 0.71],
        skip_judge=False,
    )
    assert 0 <= report.final_accuracy_score <= 100
    assert report.explanation
    assert "semantic_similarity" in report.weights
    assert report.judge is not None
