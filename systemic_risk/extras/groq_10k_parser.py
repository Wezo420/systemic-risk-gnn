"""
data/groq_10k_parser.py
========================
Long-form Information Extraction (IE) over 10-K filings and earnings
call transcripts, using the Groq API to run Llama-3 70B.

Why Groq/Llama-3 for this layer specifically
---------------------------------------------
10-Ks and transcripts are long (10-100+ pages), arrive quarterly, and
require genuine reading comprehension: e.g. distinguishing "we do not
currently anticipate a liquidity shortfall" (reassuring) from "we may
face a liquidity shortfall absent access to additional funding"
(a hedged risk disclosure), which a bag-of-words or FinBERT-style
classifier will not reliably separate. A 70B-parameter instruction
model provides that comprehension; Groq's LPU inference stack makes it
fast enough to re-parse a filing the moment it hits EDGAR rather than
batching it overnight, which matters if the pipeline needs to react to
information within the 7-10 day prediction window.

We ask the model to return STRICT JSON matching a fixed schema so the
output slots directly into the numeric Feature Pyramid without any
further NLP -- the LLM does the unstructured-to-structured conversion
once, at ingestion time, and everything downstream is just numbers.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, asdict
from typing import Optional

from groq import Groq

from systemic_risk.extras.config import GroqConfig
from systemic_risk.extras.model_catalog import resolve_groq_model


# --------------------------------------------------------------------------- #
# Output schema
# --------------------------------------------------------------------------- #
@dataclass
class FilingRiskExtraction:
    """
    Structured risk signal extracted from one filing/transcript.
    Every field is a bounded numeric score in [0, 1] (or a short
    string) so it can be concatenated directly into the alt-data layer
    of the feature pyramid alongside FinBERT's sentiment score.
    """
    ticker: str
    filing_type: str                    # "10-K" | "earnings_call"
    liquidity_risk_score: float          # 0 = no concern raised, 1 = severe/explicit concern
    capital_adequacy_concern_score: float
    litigation_regulatory_score: float   # exposure to fines/regulatory action
    going_concern_language: bool          # explicit "going concern" doubt language present
    management_tone_score: float          # 0 = very defensive/hedged, 1 = very confident
    key_risk_summary: str                 # 1-2 sentence plain-English summary
    raw_confidence: float                 # model's self-reported confidence in the extraction

    def to_feature_vector(self) -> list:
        """
        Collapses the structured extraction into the 2-wide numeric
        slice this pillar actually owns in the Feature Pyramid's
        alt-data layer: columns 1-2 ("groq_liquidity_risk",
        "groq_capital_concern" -- see data/feature_pyramid.py's
        feature_names). Column 0 of that layer ("finbert_sentiment")
        belongs to FinBERTSentimentExtractor, not this class -- see
        data/alt_nlp_pipeline.py, which assembles all three columns
        from their correct respective sources. (Earlier versions of
        this method returned 3 values including litigation_regulatory
        _score, which silently landed in the finbert_sentiment column
        whenever this vector was written starting at column 0 -- fixed
        here; litigation_regulatory_score and going_concern_language
        remain available on this dataclass for the XAI module, which
        surfaces them qualitatively instead.)
        """
        return [
            self.liquidity_risk_score,
            self.capital_adequacy_concern_score,
        ]


_EXTRACTION_SYSTEM_PROMPT = """You are a financial risk analyst assistant. You extract \
structured risk signals from bank regulatory filings and earnings call transcripts. \
You are conservative and evidence-based: only flag a risk if the text actually supports it. \
You always respond with STRICT JSON only, no markdown, no commentary, matching exactly this schema:

{
  "liquidity_risk_score": <float 0-1>,
  "capital_adequacy_concern_score": <float 0-1>,
  "litigation_regulatory_score": <float 0-1>,
  "going_concern_language": <true|false>,
  "management_tone_score": <float 0-1, 0=defensive/hedged, 1=confident>,
  "key_risk_summary": "<1-2 sentence plain-English summary of the single biggest risk theme>",
  "raw_confidence": <float 0-1, your confidence in this extraction given the input text>
}
"""


class GroqFilingParser:
    """
    Wraps the Groq chat completions API for structured extraction over
    long financial documents, with chunking, retry, and strict JSON
    parsing so a single malformed model response can't crash the
    pipeline.
    """

    def __init__(self, cfg: GroqConfig):
        if not cfg.api_key:
            raise ValueError(
                "GROQ_API_KEY not set. Export it as an environment variable "
                "or place it in a .env file before instantiating GroqFilingParser."
            )
        self.cfg = cfg
        self.client = Groq(api_key=cfg.api_key)
        self.model_ie = cfg.model_ie
        if cfg.resolve_dynamic_models:
            # One cached, 6h-TTL /models call -- see utils/model_catalog.py.
            # Falls back to cfg.model_ie unchanged if the check itself
            # fails (no network, Groq outage), so this can never make
            # extraction LESS reliable than the old hardcoded behavior.
            self.model_ie = resolve_groq_model(cfg.api_key, [cfg.model_ie] + cfg.model_fallback_chain)

    # ------------------------------------------------------------------ #
    def _chunk_document(self, text: str) -> list:
        """
        Splits a long filing into model-sized chunks on paragraph
        boundaries where possible, so we never cut a sentence (and
        therefore a risk disclosure) in half at a chunk edge.
        """
        max_chars = self.cfg.max_chars_per_chunk
        if len(text) <= max_chars:
            return [text]

        paragraphs = re.split(r"\n\s*\n", text)
        chunks, current = [], ""
        for para in paragraphs:
            if len(current) + len(para) + 2 <= max_chars:
                current = f"{current}\n\n{para}" if current else para
            else:
                if current:
                    chunks.append(current)
                current = para
        if current:
            chunks.append(current)
        return chunks

    def _call_groq(self, prompt: str, system: str, temperature: float, max_tokens: int) -> str:
        last_err: Optional[Exception] = None
        for attempt in range(self.cfg.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_ie,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=self.cfg.request_timeout_s,
                    response_format={"type": "json_object"},
                )
                return response.choices[0].message.content
            except Exception as e:  # noqa: BLE001 -- broad on purpose, this is a network call
                last_err = e
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"Groq API call failed after {self.cfg.max_retries} retries: {last_err}")

    @staticmethod
    def _safe_parse(raw: str) -> dict:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # Fallback: extract the first {...} block if the model added
            # any stray text around the JSON despite instructions.
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                return json.loads(match.group(0))
            raise

    # ------------------------------------------------------------------ #
    def extract(self, ticker: str, filing_type: str, document_text: str) -> FilingRiskExtraction:
        """
        Runs IE over a (possibly long) document. For multi-chunk
        documents, each chunk is scored independently and the results
        are aggregated with a MAX for risk scores (a single alarming
        paragraph should not be diluted by ten boilerplate ones) and a
        MEAN for tone/confidence.
        """
        chunks = self._chunk_document(document_text)
        parsed_chunks = []

        for i, chunk in enumerate(chunks):
            user_prompt = (
                f"Institution: {ticker}\n"
                f"Document type: {filing_type}\n"
                f"Chunk {i + 1} of {len(chunks)}\n\n"
                f"--- DOCUMENT TEXT ---\n{chunk}\n--- END DOCUMENT TEXT ---\n\n"
                "Extract the risk signals as strict JSON per the schema you were given."
            )
            raw = self._call_groq(
                prompt=user_prompt,
                system=_EXTRACTION_SYSTEM_PROMPT,
                temperature=self.cfg.temperature_ie,
                max_tokens=self.cfg.max_tokens_ie,
            )
            parsed_chunks.append(self._safe_parse(raw))

        return self._aggregate(ticker, filing_type, parsed_chunks)

    @staticmethod
    def _aggregate(ticker: str, filing_type: str, parsed_chunks: list) -> FilingRiskExtraction:
        def maxf(key):
            return max(float(c.get(key, 0.0)) for c in parsed_chunks)

        def meanf(key):
            vals = [float(c.get(key, 0.0)) for c in parsed_chunks]
            return sum(vals) / len(vals) if vals else 0.0

        going_concern = any(bool(c.get("going_concern_language", False)) for c in parsed_chunks)
        # Use the summary from whichever chunk had the single highest
        # combined risk score, since that is the most decision-relevant
        # passage in the whole document.
        combined = [
            float(c.get("liquidity_risk_score", 0)) + float(c.get("capital_adequacy_concern_score", 0))
            for c in parsed_chunks
        ]
        top_idx = combined.index(max(combined)) if combined else 0
        summary = parsed_chunks[top_idx].get("key_risk_summary", "") if parsed_chunks else ""

        return FilingRiskExtraction(
            ticker=ticker,
            filing_type=filing_type,
            liquidity_risk_score=maxf("liquidity_risk_score"),
            capital_adequacy_concern_score=maxf("capital_adequacy_concern_score"),
            litigation_regulatory_score=maxf("litigation_regulatory_score"),
            going_concern_language=going_concern,
            management_tone_score=meanf("management_tone_score"),
            key_risk_summary=summary,
            raw_confidence=meanf("raw_confidence"),
        )


if __name__ == "__main__":
    from systemic_risk.extras.config import EXTRAS_CONFIG as CONFIG

    sample_excerpt = """
    Item 1A. Risk Factors. Our ability to meet our liquidity needs could be adversely
    affected if we are unable to access the capital markets on favorable terms, or at all.
    While we believe our current capital and liquidity position is sound, sustained market
    volatility or a loss of depositor confidence could require us to seek additional funding
    sources, which may not be available on acceptable terms.
    """
    parser = GroqFilingParser(CONFIG.groq)
    extraction = parser.extract(ticker="EXMPL", filing_type="10-K", document_text=sample_excerpt)
    print(json.dumps(asdict(extraction), indent=2))
