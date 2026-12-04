"""
systemic_risk/data/sentiment.py
===============================
Sentiment pillar: FinBERT scores of earnings-call transcripts.

Model
-----
FinBERT (``ProsusAI/finbert``; Araci, 2019, arXiv:1908.10063) is BERT
further pre-trained on financial text and fine-tuned on the Financial
PhraseBank (Malo et al., 2014, JASIST) for positive / negative / neutral
sentiment. A domain-specific model matters here: general-purpose
sentiment models misread banking language ("provision", "charge-off",
"liability") as negative even in routine disclosures (Loughran &
McDonald, 2011, J. Finance).

Per-call features
-----------------
Each transcript is split into sentences and every sentence is scored:

  sent_mean         mean of P(positive) - P(negative) over all sentences
  sent_neg_share    fraction of sentences classified negative
  sent_qa_mean      sent_mean over the analyst Q&A only. Prepared remarks are
                    scripted by management, while answers to analysts are
                    less controlled and have been found to carry more
                    information (Matsumoto, Pronk & Roelofsen, 2011, Accounting Review)
  sent_mean_change  change in sent_mean versus the bank's previous call
                    (tone deterioration rather than tone level)

Point-in-time alignment
-----------------------
A call's scores become usable `lag_days` after the call date and are
carried forward until the next call. If no new call arrives within
`max_staleness_days` the value reverts to NaN (missing) rather than
carrying an increasingly stale tone forward indefinitely.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from systemic_risk.data.cache import DiskCache

FINBERT_MODEL = "ProsusAI/finbert"
SENTIMENT_FEATURES = ["sent_mean", "sent_neg_share", "sent_qa_mean", "sent_mean_change"]

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
_MAX_SENTENCES_PER_CALL = 800   # bounds compute for unusually long calls


def split_sentences(text: str, min_words: int = 4) -> List[str]:
    """Simple rule-based sentence splitter; drops fragments like 'Thank you.'"""
    text = re.sub(r"\s+", " ", text or "").strip()
    return [s for s in _SENTENCE_SPLIT.split(text) if len(s.split()) >= min_words]


def split_prepared_and_qa(turns: Sequence[dict]) -> tuple:
    """(prepared_remarks_text, qa_text). Q&A starts at the first operator turn that announces questions."""
    for i, turn in enumerate(turns):
        speaker = (turn.get("speaker") or "").lower()
        text = (turn.get("text") or "").lower()
        if "operator" in speaker and "question" in text:
            prepared = " ".join(t["text"] for t in turns[: i + 1])
            qa = " ".join(t["text"] for t in turns[i + 1:])
            return prepared, qa
    full = " ".join(t.get("text", "") for t in turns)
    # Unsegmented transcripts: fall back to the conventional announcement phrase.
    m = re.search(r"question[- ]and[- ]answer", full, flags=re.IGNORECASE)
    if m:
        return full[: m.start()], full[m.end():]
    return full, ""


class FinBERTScorer:
    """Batched FinBERT inference returning per-sentence class probabilities."""

    def __init__(self, device: str = "cpu", batch_size: int = 64, max_length: int = 96):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL).to(device).eval()
        if device.startswith("cuda"):
            self.model = self.model.half()   # fp16 inference: ~2x faster, identical argmax in practice
        # Read label order from the checkpoint instead of hard-coding it.
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.idx = {name: i for i, name in id2label.items()}

    def probabilities(self, sentences: Sequence[str]) -> np.ndarray:
        """[n_sentences, 3] probabilities in (positive, negative, neutral) order."""
        out = []
        with self.torch.no_grad():
            for start in range(0, len(sentences), self.batch_size):
                enc = self.tokenizer(list(sentences[start:start + self.batch_size]), padding=True,
                                     truncation=True, max_length=self.max_length, return_tensors="pt").to(self.device)
                probs = self.torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu().numpy()
                out.append(probs[:, [self.idx["positive"], self.idx["negative"], self.idx["neutral"]]])
        return np.concatenate(out) if out else np.zeros((0, 3))


def score_call(turns: Sequence[dict], scorer: FinBERTScorer) -> Dict[str, float]:
    """Sentiment features for one earnings call (sent_mean_change is added later)."""
    prepared, qa = split_prepared_and_qa(turns)
    prep_s = split_sentences(prepared)
    qa_s = split_sentences(qa)
    sentences = (prep_s + qa_s)[:_MAX_SENTENCES_PER_CALL]
    if not sentences:
        return {"sent_mean": np.nan, "sent_neg_share": np.nan, "sent_qa_mean": np.nan, "n_sentences": 0}
    p = scorer.probabilities(sentences)
    signed = p[:, 0] - p[:, 1]                       # P(pos) - P(neg), in [-1, 1]
    is_neg = p.argmax(axis=1) == 1
    n_prep = min(len(prep_s), len(sentences))
    qa_signed = signed[n_prep:]
    return {
        "sent_mean": float(signed.mean()),
        "sent_neg_share": float(is_neg.mean()),
        "sent_qa_mean": float(qa_signed.mean()) if qa_signed.size else float(signed.mean()),
        "n_sentences": int(len(sentences)),
    }


def score_transcripts(transcripts: pd.DataFrame, cache_dir: str, device: str = "cpu",
                      scorer: Optional[FinBERTScorer] = None, verbose: bool = True) -> pd.DataFrame:
    """Score every call (cached per call), returning one row per (symbol, call_date)."""
    cache = DiskCache(f"{cache_dir}/http_cache")
    rows = []
    for k, rec in enumerate(transcripts.itertuples(index=False)):
        key = f"{FINBERT_MODEL}|{rec.symbol}|{rec.call_date.date()}"
        cached = cache.get("finbert_calls", key)
        if cached is None:
            if scorer is None:
                scorer = FinBERTScorer(device=device)
            cached = score_call(rec.turns, scorer)
            cache.set("finbert_calls", key, cached)
        rows.append({"symbol": rec.symbol, "call_date": rec.call_date, **cached})
        if verbose and (k + 1) % 100 == 0:
            print(f"    scored {k + 1}/{len(transcripts)} calls")
    df = pd.DataFrame(rows).sort_values(["symbol", "call_date"])
    df["sent_mean_change"] = df.groupby("symbol")["sent_mean"].diff()
    return df


def align_sentiment(call_scores: pd.DataFrame, symbol: Optional[str], dates: pd.DatetimeIndex,
                    lag_days: int, max_staleness_days: int = 200) -> np.ndarray:
    """[T, 4] point-in-time sentiment features for one bank (NaN when unavailable)."""
    out = np.full((len(dates), len(SENTIMENT_FEATURES)), np.nan)
    if symbol is None or call_scores.empty:
        return out
    sub = call_scores[call_scores["symbol"] == symbol].copy()
    if sub.empty:
        return out
    sub["avail"] = sub["call_date"] + pd.Timedelta(days=lag_days)
    sub = sub.sort_values("avail").drop_duplicates("avail", keep="last")
    left = pd.DataFrame({"date": dates})
    merged = pd.merge_asof(left, sub, left_on="date", right_on="avail", direction="backward")
    stale = (merged["date"] - merged["avail"]).dt.days > max_staleness_days
    vals = merged[SENTIMENT_FEATURES].to_numpy(dtype=float, copy=True)   # writable copy (pandas copy-on-write)
    vals[stale.to_numpy()] = np.nan
    return vals
