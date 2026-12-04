"""
systemic_risk/extras/config.py
==============================
Configuration for the OPTIONAL extras (LLM-based 10-K parsing, the Groq
"Intelligence Brief" generator, Tavily/Google-News/Playwright sourcing).

These modules are deliberately kept out of the core configuration
(`systemic_risk.config`) because none of them is needed to train or
evaluate the early-warning model: the core pipeline runs end to end with
only the free Tiingo key. Everything here is only read when an extra is
explicitly invoked, so a missing GROQ_API_KEY never breaks the core.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

from systemic_risk.config import load_env

load_env()  # make GROQ_API_KEY / TAVILY_API_KEY from .env visible, no-op if absent


@dataclass
class GroqConfig:
    # Read lazily from the environment; the key itself is never logged.
    api_key: Optional[str] = field(default_factory=lambda: os.environ.get("GROQ_API_KEY"))

    # Groq's catalog changes often, so these are only *preferred* IDs:
    # extras/model_catalog.py resolves the first one that is still live.
    model_ie: str = "openai/gpt-oss-120b"    # long-document information extraction
    model_xai: str = "openai/gpt-oss-120b"   # natural-language risk brief
    model_fallback_chain: List[str] = field(default_factory=lambda: [
        "openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.3-70b-versatile",
    ])
    resolve_dynamic_models: bool = True

    temperature_ie: float = 0.0     # extraction should be deterministic
    temperature_xai: float = 0.3    # small latitude for readable prose
    max_tokens_ie: int = 1024
    max_tokens_xai: int = 700
    max_chars_per_chunk: int = 12_000  # 10-K sections are chunked to fit the context window
    request_timeout_s: int = 30
    max_retries: int = 3


@dataclass
class ExtrasConfig:
    groq: GroqConfig = field(default_factory=GroqConfig)


EXTRAS_CONFIG = ExtrasConfig()
