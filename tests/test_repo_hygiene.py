"""No secrets in the repository: .env is ignored and templates only hold placeholders."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

KEY_PATTERNS = [
    re.compile(r"gsk_[A-Za-z0-9]{20,}"),            # Groq
    re.compile(r"tvly-[A-Za-z0-9-]{20,}"),          # Tavily
    re.compile(r"hf_[A-Za-z0-9]{30,}"),             # Hugging Face
    re.compile(r"ghp_[A-Za-z0-9]{30,}"),            # GitHub
    re.compile(r"TIINGO_API_KEY\s*=\s*[0-9a-f]{40}"),
]


def test_env_example_only_placeholders():
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            assert value.startswith("your_") or key == "USE_CUDA", f"{key} must be a placeholder"


def _tracked_files():
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git not available")
    return [ROOT / f for f in out.splitlines()]


def test_no_secrets_in_tracked_files():
    files = _tracked_files()
    assert ".env" not in [f.name for f in files]
    for f in files:
        if f.suffix in {".pt", ".npz", ".png", ".parquet"} or not f.is_file():
            continue
        text = f.read_text(encoding="utf-8", errors="ignore")
        for pat in KEY_PATTERNS:
            assert not pat.search(text), f"possible secret in {f}"
