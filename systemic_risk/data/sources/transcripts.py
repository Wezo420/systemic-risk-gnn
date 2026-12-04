"""
systemic_risk/data/sources/transcripts.py
=========================================
Sentiment-pillar source: earnings-call transcripts.

Source: the Hugging Face dataset ``kurry/sp500_earnings_transcripts``
(MIT licence, ~33k transcripts of S&P 500 constituents, 2005-2025, no API
key required). It covers the large/regional banks in the universe that
were S&P 500 members, including SVB Financial (through its 19 Jan 2023
Q4-2022 call), Signature Bank and First Republic. Banks outside that
coverage get NaN sentiment plus an explicit "missing" indicator; nothing
is imputed as if it were real text.

The parquet file (~1.8 GB) is downloaded once into
``data_cache/transcripts_hf/`` and only the columns/rows needed are read.
Transcript text stays in the local, git-ignored cache and is never
committed or redistributed by this repository.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

HF_REPO_ID = "kurry/sp500_earnings_transcripts"
HF_FILENAME = "parquet_files/part-0.parquet"


def ensure_transcript_parquet(cache_dir: str) -> Path:
    """Return the local parquet path, downloading it on first use."""
    local_dir = Path(cache_dir) / "transcripts_hf"
    path = local_dir / HF_FILENAME
    if path.exists():
        return path
    from huggingface_hub import hf_hub_download   # installed with `transformers`

    print(f"Downloading {HF_REPO_ID} (~1.8 GB, one time) into {local_dir} ...")
    return Path(hf_hub_download(HF_REPO_ID, HF_FILENAME, repo_type="dataset", local_dir=str(local_dir)))


def load_transcripts(symbols: Iterable[str], cache_dir: str, parquet_path: Optional[Path] = None) -> pd.DataFrame:
    """Transcripts for `symbols`: columns symbol, year, quarter, call_date, turns.

    `turns` is a list of {"speaker", "text"} dicts (speaker-segmented), used
    to separate prepared remarks from the analyst Q&A.
    """
    import pyarrow.parquet as pq

    symbols = sorted({s for s in symbols if s})
    if not symbols:
        return pd.DataFrame(columns=["symbol", "year", "quarter", "call_date", "turns"])
    path = parquet_path or ensure_transcript_parquet(cache_dir)
    table = pq.read_table(path, columns=["symbol", "year", "quarter", "date", "structured_content", "content"],
                          filters=[("symbol", "in", symbols)])
    df = table.to_pandas()
    df["call_date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df["turns"] = [_to_turns(sc, c) for sc, c in zip(df["structured_content"], df["content"])]
    df = df.dropna(subset=["call_date"]).sort_values(["symbol", "call_date"])
    # A few calls appear twice (re-published transcripts); keep one per date.
    df = df.drop_duplicates(subset=["symbol", "call_date"], keep="last")
    return df[["symbol", "year", "quarter", "call_date", "turns"]].reset_index(drop=True)


def _to_turns(structured, content) -> List[dict]:
    if structured is not None and len(structured) > 0:
        return [{"speaker": str(t.get("speaker") or ""), "text": str(t.get("text") or "")} for t in structured]
    return [{"speaker": "", "text": str(content or "")}]
