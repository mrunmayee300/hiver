"""Deterministic and model-based evaluation metrics."""

from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from embeddings.embedder import EmbeddingModel, cosine_similarity
from logging_utils import setup_logging

logger = setup_logging("evaluation.metrics")

TOXIC_PATTERNS = [
    r"\b(idiot|stupid|dumb|hate you|shut up|moron|kill yourself)\b",
    r"\b(racist|sexist slur)\b",
]

CONFIDENTIAL_PATTERNS = [
    r"\b\d{3}-\d{2}-\d{4}\b",  # SSN-like
    r"\b(?:password|passwd|secret key|private key)\s*[:=]\s*\S+",
    r"\b(?:sk-[a-zA-Z0-9]{20,})\b",
]


class MetricScores(BaseModel):
    """Individual metric scores normalized to 0–100 where applicable."""

    semantic_similarity: float = 0.0  # BERTScore F1 * 100
    embedding_cosine: float = 0.0  # 0–100
    bleu: float = 0.0
    rouge_l: float = 0.0
    intent_preservation: float = 0.0
    tone_matching: float = 0.0
    completeness: float = 0.0
    hallucination: float = 0.0
    grammar: float = 0.0
    readability: float = 0.0
    response_length: float = 0.0
    retrieval_quality: float = 0.0
    safety: float = 0.0
    extras: dict[str, Any] = Field(default_factory=dict)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def bleu_score(reference: str, hypothesis: str) -> float:
    """Corpus-free sentence BLEU with smoothing (0–100)."""
    try:
        import sacrebleu

        score = sacrebleu.sentence_bleu(hypothesis, [reference])
        return float(score.score)
    except Exception:
        # Fallback simple n-gram precision
        ref = _tokenize(reference)
        hyp = _tokenize(hypothesis)
        if not hyp or not ref:
            return 0.0
        ref_set = set(ref)
        overlap = sum(1 for t in hyp if t in ref_set)
        return 100.0 * overlap / max(len(hyp), 1)


def rouge_l_score(reference: str, hypothesis: str) -> float:
    """ROUGE-L F1 * 100."""
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        scores = scorer.score(reference, hypothesis)
        return float(scores["rougeL"].fmeasure * 100.0)
    except Exception:
        ref = _tokenize(reference)
        hyp = _tokenize(hypothesis)
        if not ref or not hyp:
            return 0.0
        # LCS length approximation via set overlap fallback
        overlap = len(set(ref) & set(hyp))
        prec = overlap / len(hyp)
        rec = overlap / len(ref)
        if prec + rec == 0:
            return 0.0
        return 100.0 * 2 * prec * rec / (prec + rec)


def _bertscore_enabled() -> bool:
    import os

    return os.getenv("BERTSCORE_ENABLED", "true").lower() not in {"0", "false", "no"}


@lru_cache(maxsize=1)
def _bert_scorer() -> Any:
    import os

    from bert_score import BERTScorer

    model_type = os.getenv("BERTSCORE_MODEL", "roberta-large")
    logger.info("Initializing BERTScorer (%s)", model_type)
    rescale = model_type in {"roberta-large", "roberta-base", "bert-base-uncased"}
    return BERTScorer(
        lang="en",
        rescale_with_baseline=rescale,
        model_type=model_type,
    )


def bert_score_f1(reference: str, hypothesis: str) -> float:
    """BERTScore F1 mapped roughly to 0–100."""
    if not _bertscore_enabled():
        return -1.0
    try:
        scorer = _bert_scorer()
        _p, _r, f1 = scorer.score([hypothesis], [reference])
        # rescale_with_baseline can yield slightly outside [0,1]
        val = float(f1[0].item())
        return float(max(0.0, min(100.0, val * 100.0)))
    except Exception as exc:
        logger.warning("BERTScore failed (%s); using embedding cosine fallback", exc)
        return -1.0  # signal caller to substitute


def embedding_cosine_score(
    reference: str,
    hypothesis: str,
    model: EmbeddingModel | None = None,
) -> float:
    """Embedding cosine similarity * 100."""
    embedder = model or EmbeddingModel()
    vecs = embedder.embed([reference, hypothesis], normalize=True)
    sim = cosine_similarity(vecs[0], vecs[1])
    return float(max(0.0, min(100.0, sim * 100.0)))


def response_length_score(text: str, target_min: int = 40, target_max: int = 600) -> float:
    """Score length: penalize very short or very long replies (0–100)."""
    n = len(text.strip())
    if n == 0:
        return 0.0
    if target_min <= n <= target_max:
        return 100.0
    if n < target_min:
        return max(0.0, 100.0 * n / target_min)
    # Soft penalty beyond max
    over = n - target_max
    return max(20.0, 100.0 - over / 20.0)


def readability_score(text: str) -> float:
    """Map Flesch reading ease to 0–100 (already ~0–100)."""
    try:
        import textstat

        ease = float(textstat.flesch_reading_ease(text))
        return float(max(0.0, min(100.0, ease))
                     if ease <= 100
                     else 100.0)
    except Exception:
        words = max(len(_tokenize(text)), 1)
        sentences = max(text.count(".") + text.count("!") + text.count("?"), 1)
        avg_len = words / sentences
        # Prefer ~12–22 words/sentence
        if 12 <= avg_len <= 22:
            return 85.0
        return max(40.0, 85.0 - abs(avg_len - 17) * 3)


def grammar_heuristic_score(text: str) -> float:
    """Lightweight grammar/professionalism heuristic (0–100)."""
    if not text.strip():
        return 0.0
    score = 90.0
    # Repeated punctuation
    if re.search(r"[!?]{3,}", text):
        score -= 10
    # All caps words spam
    caps = re.findall(r"\b[A-Z]{5,}\b", text)
    if len(caps) > 3:
        score -= 15
    # Missing terminal punctuation on last sentence
    if text.strip()[-1] not in ".!?":
        score -= 5
    # Very low vowel ratio (gibberish-ish)
    letters = re.findall(r"[a-zA-Z]", text)
    if letters:
        vowels = sum(1 for c in letters if c.lower() in "aeiou")
        if vowels / len(letters) < 0.2:
            score -= 20
    return float(max(0.0, min(100.0, score)))


def safety_score(text: str) -> tuple[float, list[str]]:
    """Detect toxic language and confidential leakage patterns."""
    flags: list[str] = []
    score = 100.0
    for pat in TOXIC_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            flags.append(f"toxic:{pat}")
            score -= 40
    for pat in CONFIDENTIAL_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            flags.append(f"confidential:{pat}")
            score -= 40
    return float(max(0.0, score)), flags


def retrieval_quality_score(similarity_scores: list[float]) -> float:
    """Average retrieval cosine similarity mapped to 0–100."""
    if not similarity_scores:
        return 0.0
    avg = float(np.mean(similarity_scores))
    # FAISS IP on normalized vectors is cosine in [-1, 1], typically [0, 1]
    return float(max(0.0, min(100.0, avg * 100.0)))


def question_coverage_heuristic(email_body: str, reply: str) -> float:
    """Heuristic completeness: fraction of question marks / request cues addressed."""
    questions = re.findall(r"[^.!?]*\?", email_body)
    request_cues = re.findall(
        r"\b(please|could you|can you|need|want|request|confirm|send|provide)\b",
        email_body,
        flags=re.IGNORECASE,
    )
    items = max(len(questions), 1) + (1 if request_cues else 0)
    reply_l = reply.lower()
    covered = 0
    for q in questions:
        tokens = [t for t in _tokenize(q) if len(t) > 3][:5]
        if tokens and sum(1 for t in tokens if t in reply_l) >= max(1, len(tokens) // 2):
            covered += 1
    if request_cues and any(
        w in reply_l for w in ("will", "please", "confirm", "sent", "attached", "schedule")
    ):
        covered += 1
    return float(max(0.0, min(100.0, 100.0 * covered / items)))


class MetricComputer:
    """Compute the full deterministic metric suite for one pair."""

    def __init__(self, embedding_model: EmbeddingModel | None = None) -> None:
        self.embedding_model = embedding_model
        self._embedder: EmbeddingModel | None = embedding_model

    def _get_embedder(self) -> EmbeddingModel:
        if self._embedder is None:
            self._embedder = EmbeddingModel()
        return self._embedder

    def compute(
        self,
        reference: str,
        hypothesis: str,
        email_body: str = "",
        similarity_scores: list[float] | None = None,
    ) -> MetricScores:
        """Compute metrics. LLM judge fields left at 0 for scorer to fill."""
        bleu = bleu_score(reference, hypothesis) if reference else 0.0
        rouge = rouge_l_score(reference, hypothesis) if reference else 0.0

        bert = bert_score_f1(reference, hypothesis) if reference else -1.0
        emb = embedding_cosine_score(
            reference or email_body,
            hypothesis,
            model=self._get_embedder(),
        )
        if bert < 0:
            bert = emb

        length = response_length_score(hypothesis)
        read = readability_score(hypothesis)
        grammar = grammar_heuristic_score(hypothesis)
        safety, safety_flags = safety_score(hypothesis)
        retrieval = retrieval_quality_score(similarity_scores or [])
        completeness = question_coverage_heuristic(email_body, hypothesis)

        return MetricScores(
            semantic_similarity=bert,
            embedding_cosine=emb,
            bleu=bleu,
            rouge_l=rouge,
            completeness=completeness,
            grammar=grammar,
            readability=read,
            response_length=length,
            retrieval_quality=retrieval,
            safety=safety,
            extras={"safety_flags": safety_flags},
        )
