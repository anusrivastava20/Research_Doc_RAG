"""Settings come from environment variables, so secrets never live in code."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_env = ROOT / ".env"
if _env.exists():
    for line in _env.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            if value.strip():
                os.environ.setdefault(key.strip(), value.strip())

DATABASE_URL = os.environ.get("DATABASE_URL", "")
ANSWER_MODEL = os.environ.get("ANSWER_MODEL", "openai/gpt-oss-120b")
EMBED_MODEL = "voyage-4-lite"
RERANK_MODEL = "rerank-3-lite"
DAILY_BUDGET_USD = float(os.environ.get("DAILY_BUDGET_USD", "0.50"))
QUESTIONS_PER_HOUR = int(os.environ.get("QUESTIONS_PER_HOUR", "20"))
IP_SALT = os.environ.get("IP_SALT", "")

# USD per million tokens (input, output), checked 26 Dec 2026.
PRICES = {
    "openai/gpt-oss-120b": (0.33, 0.71),  # on Groq, checked 27 Dec 2026
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-opus-5-6": (4.00, 20.00),
}
if ANSWER_MODEL not in PRICES:
    raise RuntimeError(f"Add a price for {ANSWER_MODEL} in app/config.py so the budget works")
