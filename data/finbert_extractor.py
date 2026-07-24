"""
data/finbert_extractor.py
==========================
High-frequency sentiment scoring for short financial news headlines
using FinBERT (ProsusAI/finbert), a BERT checkpoint further pre-trained
on financial corpora (analyst reports, earnings calls) and fine-tuned
for 3-class sentiment (positive / negative / neutral).

Why FinBERT here and Groq/Llama-3 elsewhere (see groq_10k_parser.py)
----------------------------------------------------------------------
Headlines arrive continuously and in volume (hundreds per bank per
day). A local, small, GPU-batchable encoder like FinBERT is the right
tool: it is cheap enough to run on every headline in near real time
and does not require a network round-trip per call. Long-form
documents (10-Ks, earnings-call transcripts), in contrast, arrive
infrequently (quarterly) but require deep contextual reasoning over
thousands of words -- that is a job for a large generative model with
strong long-context comprehension, which is what the Groq-hosted
Llama-3 70B is used for instead. Splitting the NLP layer this way
keeps latency and cost proportional to how often each data type
actually updates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import FinBERTConfig


@dataclass
class SentimentResult:
    headline: str
    score: float          # signed sentiment in [-1, 1], negative = bearish/distress
    confidence: float      # softmax probability of the predicted class, in [0, 1]
    label: str              # "positive" | "negative" | "neutral"


class FinBERTSentimentExtractor:
    """
    Thin, batched wrapper around HuggingFace's FinBERT for the
    Alternative Data layer of the Feature Pyramid.

    The raw 3-class softmax output is collapsed into a single signed
    scalar (`score = P(positive) - P(negative)`) because the GAT/GRU
    model consumes a fixed-width numeric feature vector per node per
    day, not a categorical label -- signing the sentiment lets negative
    news exert a directionally-correct pull on the risk prediction.
    """

    def __init__(self, cfg: FinBERTConfig):
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(cfg.model_name)
        self.model.to(cfg.device)
        self.model.eval()
        # FinBERT's label order from the HF config (id2label), typically
        # {0: 'positive', 1: 'negative', 2: 'neutral'} -- read dynamically
        # rather than hardcoded so this stays correct across checkpoints.
        self.id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}

    @torch.no_grad()
    def score_batch(self, headlines: Sequence[str]) -> List[SentimentResult]:
        if not headlines:
            return []

        results: List[SentimentResult] = []
        bs = self.cfg.batch_size
        for start in range(0, len(headlines), bs):
            chunk = list(headlines[start:start + bs])
            enc = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=self.cfg.max_length,
                return_tensors="pt",
            ).to(self.cfg.device)

            logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

            for headline, p in zip(chunk, probs):
                label_probs = {self.id2label[i]: float(p[i]) for i in range(len(p))}
                pos = label_probs.get("positive", 0.0)
                neg = label_probs.get("negative", 0.0)
                score = pos - neg  # signed sentiment in [-1, 1]
                pred_idx = int(np.argmax(p))
                results.append(SentimentResult(
                    headline=headline,
                    score=score,
                    confidence=float(p[pred_idx]),
                    label=self.id2label[pred_idx],
                ))
        return results

    def daily_aggregate(self, headlines: Sequence[str]) -> float:
        """
        Collapses a day's worth of headlines for one institution into a
        single scalar for the feature pyramid: a confidence-weighted
        mean of the signed sentiment scores. Confidence weighting
        prevents a single low-confidence "neutral-but-barely-negative"
        headline from swamping a handful of high-confidence, clearly
        bearish headlines on the same day.
        """
        results = self.score_batch(headlines)
        if not results:
            return 0.0
        weights = np.array([r.confidence for r in results])
        scores = np.array([r.score for r in results])
        if weights.sum() == 0:
            return float(scores.mean())
        return float(np.average(scores, weights=weights))


if __name__ == "__main__":
    from config import CONFIG

    extractor = FinBERTSentimentExtractor(CONFIG.finbert)
    sample_headlines = [
        "Bank of Example reports record quarterly profit, beats estimates",
        "Regulators probe Bank of Example over liquidity shortfall concerns",
        "Bank of Example maintains stable outlook amid market volatility",
    ]
    for r in extractor.score_batch(sample_headlines):
        print(f"[{r.label:>8s} | conf={r.confidence:.2f} | score={r.score:+.2f}] {r.headline}")
    print("Daily aggregate score:", extractor.daily_aggregate(sample_headlines))
