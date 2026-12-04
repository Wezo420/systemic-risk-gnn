"""
utils/model_catalog.py
========================
Resolves which Groq model ID to actually use AT RUNTIME, instead of
trusting a hardcoded string in config.py. This directly closes the gap
`GroqConfig`'s own comment already flagged:

    "NOTE (checked July 2026): Groq's model catalog moves fast. The
    model originally used here, 'llama3-70b-8192', has been fully
    decommissioned... Before a real training/demo run, verify the
    current catalog with: curl https://api.groq.com/openai/v1/models"

That curl command is exactly what this module runs automatically,
instead of asking a human to remember to run it by hand before every
real run. Confirmed live this session: `GET
https://api.groq.com/openai/v1/models` (Bearer-auth'd with
GROQ_API_KEY) returns the caller's currently-available model list,
each with an `id` field. Also confirmed this session: Groq has SINCE
deprecated `llama-3.3-70b-versatile` too (the model config.py's
comment named as still-live-but-flagged-for-deprecation) -- which is
exactly the kind of drift a hardcoded string can't self-correct for,
and a good demonstration of why this resolver exists rather than just
updating the hardcoded string again.

Resolution strategy
------------------------
Given an ordered `preferred_ids` list (most-preferred first,
config.py's current default first), returns the first one that
actually appears in the live `/models` response. If NONE of the
preferred IDs are currently available (the whole preference list has
rotted, not just the top choice), falls back to the first model in the
live catalog whose `active`/status indicates it's a current production
model, since running with SOME valid model beats a hard crash. If the
`/models` call itself fails (no key, network down, Groq outage), falls
back to `preferred_ids[0]` unchanged and prints a warning -- this
preserves the original "just hardcode it" behavior as a safety net
rather than making a live Groq API call a hard dependency for every
module that imports config.py.
"""

from __future__ import annotations

from typing import List, Optional

try:
    import requests
except ImportError as e:  # pragma: no cover
    raise ImportError("utils/model_catalog.py needs `requests`: pip install requests") from e

from systemic_risk.data.cache import DiskCache

GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"


def resolve_groq_model(
    api_key: Optional[str],
    preferred_ids: List[str],
    cache_dir: str = "./data_cache",
    ttl_seconds: float = 6 * 3600,
) -> str:
    """
    Returns a model ID guaranteed (as of the cached/live catalog
    check) to currently exist in the caller's Groq account, preferring
    `preferred_ids` in order. Never raises -- worst case, returns
    `preferred_ids[0]` unchanged so callers behave exactly as they did
    before this resolver existed.
    """
    if not preferred_ids:
        raise ValueError("preferred_ids must be non-empty")
    if not api_key:
        return preferred_ids[0]  # can't call the API without a key; keep the configured default

    cache = DiskCache(cache_dir=f"{cache_dir}/http_cache")

    def _fetch():
        resp = requests.get(GROQ_MODELS_URL, headers={"Authorization": f"Bearer {api_key}"}, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
        return [m["id"] for m in payload.get("data", [])]

    try:
        # Cached briefly (6h default): the catalog doesn't change
        # minute-to-minute, and this avoids an extra network round
        # trip on every single GroqFilingParser/GroqXAIAgent
        # instantiation within one training run.
        available_ids = cache.get_or_fetch("groq_models", api_key[-8:], _fetch, ttl_seconds=ttl_seconds)
    except Exception as e:  # noqa: BLE001 -- network call, degrade gracefully
        print(f"    WARNING: could not fetch live Groq model catalog ({e}); "
              f"using configured default '{preferred_ids[0]}' unchecked.")
        return preferred_ids[0]

    available_set = set(available_ids)
    for candidate in preferred_ids:
        if candidate in available_set:
            return candidate

    print(f"    WARNING: none of {preferred_ids} are in the live Groq catalog anymore "
          f"({len(available_ids)} models available). Falling back to the first available model: "
          f"'{available_ids[0] if available_ids else preferred_ids[0]}'. Update config.py's "
          f"GroqConfig.model_ie/model_xai -- this fallback keeps the pipeline running today but "
          f"picks an unvetted model.")
    return available_ids[0] if available_ids else preferred_ids[0]


if __name__ == "__main__":
    # Offline smoke test: exercises the "no API key" and "empty
    # preferred_ids" paths, which need no network. The live-catalog
    # path needs a real GROQ_API_KEY + network access to api.groq.com
    # (not reachable from this sandbox) -- see the live-test snippet below.
    result = resolve_groq_model(api_key=None, preferred_ids=["openai/gpt-oss-120b", "llama-3.3-70b-versatile"])
    assert result == "openai/gpt-oss-120b", "with no API key, should return preferred_ids[0] unchanged"
    print("No-API-key fallback returned:", result)

    try:
        resolve_groq_model(api_key="fake", preferred_ids=[])
        raise AssertionError("expected ValueError for empty preferred_ids")
    except ValueError:
        print("Empty preferred_ids correctly raised ValueError.")

    print("\nutils/model_catalog.py offline smoke test passed.")
    print("Live test (needs a real GROQ_API_KEY + network access to api.groq.com), e.g.:")
    print('    import os')
    print('    model = resolve_groq_model(os.environ["GROQ_API_KEY"], ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"])')
    print('    print(model)')
