"""
systemic_risk/extras/groq_xai_agent.py
======================================
OPTIONAL extra (needs GROQ_API_KEY; used only by `systemic-risk svb --xai-brief`).

Takes the GAT's high-attention neighbourhood of a flagged institution plus
its Monte Carlo Dropout predictive interval and asks a Groq-hosted LLM
(model resolved at runtime, see extras/model_catalog.py) to narrate them
as a short human-readable "Intelligence Brief". The early-warning model
and every reported metric are computed without this module.

Why an LLM for this step (and not, say, a template)
------------------------------------------------------
A GAT attention weight or an MC Dropout confidence interval is
meaningful to a quant, but a risk committee, regulator, or executive
needs a narrative: WHICH counterparties are driving the risk, WHAT
underlying weakness the model is picking up on (thin capital? adverse
sentiment? a collapsing share price?), and HOW confident the model is and
why. A templated string can report the numbers, but only a language
model can weave the numeric attention/uncertainty output together with
the qualitative Groq-extracted 10-K risk summaries (see
data/groq_10k_parser.py) into a single coherent, decision-ready brief
-- and Groq's low-latency inference makes it feasible to regenerate
that brief the moment a new day's data pushes an institution's risk
score over a threshold, rather than on a batch delay.

This module NEVER lets the LLM invent numbers: every quantitative
figure in the prompt is computed deterministically upstream (by the
GNN / MC Dropout / attention extraction) and merely INSERTED into the
prompt as ground truth for the LLM to narrate, never left for the
model to estimate itself.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

from groq import Groq

from systemic_risk.extras.config import GroqConfig
from systemic_risk.extras.model_catalog import resolve_groq_model


@dataclass
class ContagionNeighbor:
    ticker: str
    attention_weight: float
    causal_lag_days: Optional[int] = None


@dataclass
class IntelligenceBriefInput:
    """
    Everything the XAI module needs, already computed by upstream
    modules. This dataclass is the explicit contract between the GNN
    pipeline and the LLM narration layer -- keeping it explicit (rather
    than passing raw tensors into the prompt builder) makes it easy to
    unit test prompt construction independent of the model.
    """
    ticker: str
    as_of_date: str
    mean_probability: float
    ci_lower: float
    ci_upper: float
    ci_level: float
    top_neighbors: List[ContagionNeighbor]
    key_feature_deltas: List[str] = field(default_factory=list)  # e.g. "CDS spread +45bps vs 30d avg"
    filing_risk_summary: Optional[str] = None    # from GroqFilingParser, if available
    headline_sentiment_note: Optional[str] = None  # from FinBERTSentimentExtractor, if available


@dataclass
class IntelligenceBrief:
    ticker: str
    as_of_date: str
    risk_probability_pct: float
    confidence_interval: str
    brief_text: str
    generation_latency_s: float


_XAI_SYSTEM_PROMPT = """You are a senior systemic risk analyst writing a concise intelligence \
brief for a bank supervisory committee. You are given MODEL OUTPUT (numbers you must treat as \
ground truth and never alter or re-estimate) and must explain, in plain professional English, why \
the model has flagged an institution. Be precise, be concise (120-180 words), avoid hedging \
filler language, and do not invent any numbers not given to you. Structure your brief as:

1. Headline risk assessment (one sentence, the probability and what it means)
2. Primary contagion pathway (which counterparties/neighbors are driving the attention, and why \
that is financially plausible)
3. Supporting evidence (feature deltas, filing language, sentiment, whichever were provided)
4. Confidence caveat (one sentence on the uncertainty interval and what a wide interval implies)

Do not use markdown formatting, headers, or bullet points -- write flowing prose paragraphs."""


class GroqXAIAgent:
    """
    Generates the natural-language "Intelligence Brief" for a flagged
    institution by combining the GAT's attention-derived contagion
    subgraph, the MC Dropout probabilistic output, and any available
    NLP-layer evidence, then calling Groq's Llama-3 70B to narrate it.
    """

    def __init__(self, cfg: GroqConfig):
        if not cfg.api_key:
            raise ValueError(
                "GROQ_API_KEY not set. Export it as an environment variable "
                "or place it in a .env file before instantiating GroqXAIAgent."
            )
        self.cfg = cfg
        self.client = Groq(api_key=cfg.api_key)
        self.model_xai = cfg.model_xai
        if cfg.resolve_dynamic_models:
            self.model_xai = resolve_groq_model(cfg.api_key, [cfg.model_xai] + cfg.model_fallback_chain)

    def _build_user_prompt(self, brief_input: IntelligenceBriefInput) -> str:
        neighbor_lines = "\n".join(
            f"  - {nb.ticker}: GAT attention weight = {nb.attention_weight:.3f}"
            + (f", Granger-causal lag = {nb.causal_lag_days}d" if nb.causal_lag_days is not None else "")
            for nb in brief_input.top_neighbors
        ) or "  - No significant incoming causal neighbors identified."

        feature_lines = "\n".join(f"  - {d}" for d in brief_input.key_feature_deltas) or "  - None provided."

        filing_section = (
            f"Latest filing/transcript risk extraction summary: {brief_input.filing_risk_summary}"
            if brief_input.filing_risk_summary else
            "No recent filing/transcript extraction available."
        )
        sentiment_section = (
            f"Recent headline sentiment: {brief_input.headline_sentiment_note}"
            if brief_input.headline_sentiment_note else
            "No notable headline sentiment signal."
        )

        return f"""MODEL OUTPUT FOR: {brief_input.ticker}
As-of date: {brief_input.as_of_date}

Monte Carlo Dropout risk estimate:
  - Mean probability of distress within forecasting horizon: {brief_input.mean_probability:.1%}
  - {brief_input.ci_level:.0%} confidence interval: [{brief_input.ci_lower:.1%}, {brief_input.ci_upper:.1%}]

Top GAT-attention contagion neighbors (institutions whose signal most influenced this prediction):
{neighbor_lines}

Key feature deltas:
{feature_lines}

{filing_section}
{sentiment_section}

Write the intelligence brief now, following the structure and constraints you were given."""

    def generate_brief(self, brief_input: IntelligenceBriefInput) -> IntelligenceBrief:
        start = time.time()
        raw_text = self._call_groq(self._build_user_prompt(brief_input))
        latency = time.time() - start

        return IntelligenceBrief(
            ticker=brief_input.ticker,
            as_of_date=brief_input.as_of_date,
            risk_probability_pct=round(brief_input.mean_probability * 100, 2),
            confidence_interval=f"[{brief_input.ci_lower:.1%}, {brief_input.ci_upper:.1%}]",
            brief_text=raw_text.strip(),
            generation_latency_s=round(latency, 3),
        )

    def _call_groq(self, user_prompt: str) -> str:
        last_err: Optional[Exception] = None
        for attempt in range(self.cfg.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_xai,
                    messages=[
                        {"role": "system", "content": _XAI_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=self.cfg.temperature_xai,
                    max_tokens=self.cfg.max_tokens_xai,
                    timeout=self.cfg.request_timeout_s,
                )
                return response.choices[0].message.content
            except Exception as e:  # noqa: BLE001 -- network call, retry broadly
                last_err = e
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"Groq API call failed after {self.cfg.max_retries} retries: {last_err}")


def generate_case_study_brief(results: dict, cfg: Optional[GroqConfig] = None, as_of: Optional[str] = None) -> str:
    """Narrate the SVB case-study results (evaluation/svb_case_study.py) as an intelligence brief.

    `as_of` picks the trajectory date to narrate; by default the last evaluated
    day (the day before the failure), which is the most informative and does
    not depend on how the alarm threshold happened to be calibrated.
    """
    import pandas as pd
    from pathlib import Path

    from systemic_risk.extras.config import EXTRAS_CONFIG

    cfg = cfg or EXTRAS_CONFIG.groq
    traj_path = Path(results.get("output_dir", "outputs/svb_case_study")) / "svb_trajectory.csv"
    traj = pd.read_csv(traj_path)
    day = as_of or str(traj["date"].iloc[-1])
    row = traj[traj["date"] == day].iloc[0]
    att = results["attention_shift"]
    neighbors = [ContagionNeighbor(t, float(w)) for t, w in att.get("top_parents_at_shift", [])]
    deltas = [f"CAMELS composite score {row['camels_composite']:.2f} (training-period z units)",
              f"CAMELS logit probability {row['camels_logit']:.1%}",
              f"Cross-sectional GNN risk rank {int(row['gnn_rank_among_active'])} of active banks"]
    if att.get("first_shift_date"):
        deltas.append(f"Anomalous GAT attention shift first detected on {att['first_shift_date']} ({att['rule']} rule)")
    brief_input = IntelligenceBriefInput(
        ticker=results["target"], as_of_date=day, mean_probability=float(row["p_mean"]),
        ci_lower=float(row["p_q05"]), ci_upper=float(row["p_q95"]), ci_level=0.90,
        top_neighbors=neighbors, key_feature_deltas=deltas)
    brief = GroqXAIAgent(cfg).generate_brief(brief_input)
    return (f"# Intelligence brief: {brief.ticker} as of {brief.as_of_date}\n\n"
            f"Risk {brief.risk_probability_pct}% (90% interval {brief.confidence_interval})\n\n"
            f"{brief.brief_text}\n")


if __name__ == "__main__":
    from systemic_risk.extras.config import EXTRAS_CONFIG as CONFIG

    sample_input = IntelligenceBriefInput(
        ticker="EXMPL",
        as_of_date="2026-07-24",
        mean_probability=0.34,
        ci_lower=0.18,
        ci_upper=0.55,
        ci_level=0.90,
        top_neighbors=[
            ContagionNeighbor(ticker="MONEYCTR1", attention_weight=0.41, causal_lag_days=2),
            ContagionNeighbor(ticker="MONEYCTR2", attention_weight=0.27, causal_lag_days=1),
        ],
        key_feature_deltas=[
            "CDS spread +62bps vs 30-day average",
            "CET1 ratio down 40bps quarter-over-quarter",
        ],
        filing_risk_summary="Latest 10-K flags heightened reliance on wholesale funding amid deposit outflows.",
        headline_sentiment_note="Sentiment index fell sharply over the past 5 sessions on liquidity-related coverage.",
    )

    agent = GroqXAIAgent(CONFIG.groq)
    brief = agent.generate_brief(sample_input)
    print(f"--- Intelligence Brief: {brief.ticker} ({brief.as_of_date}) ---")
    print(f"Risk: {brief.risk_probability_pct}% | CI: {brief.confidence_interval}")
    print(brief.brief_text)
