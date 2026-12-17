"""Language model access, usage accounting and spend limits.

Provider order: OpenAI (OPENAI_API_KEY), then OpenRouter (OPENROUTER_API_KEY), then a local
Ollama server. LLM_PROVIDER=openai|openrouter|ollama|none forces one. With no provider the
workflow uses the rule-based investigator and briefing. Keys are read from the environment
or a local .env file and are never logged."""

import os
import time
import urllib.request
from dataclasses import dataclass, field

from .config import ROOT

DEFAULT_MODELS = {"openai": "gpt-4.1-mini", "openrouter": "openai/gpt-4o-mini", "ollama": "llama3.2"}

# USD per million input / output tokens; override with LLM_PRICE_INPUT_PER_M / LLM_PRICE_OUTPUT_PER_M.
DEFAULT_PRICES = {
    "gpt-4.1-mini": (0.40, 1.60),
    "openai/gpt-4o-mini": (0.15, 0.60),
}


def load_dotenv(path=ROOT / ".env") -> None:
    """Set variables from a KEY=VALUE file without overriding the environment."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if sep and key and not key.startswith("#") and value and key not in os.environ:
            os.environ[key] = value


def _ollama_up() -> bool:
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1)
        return True
    except OSError:
        return False


def provider() -> str | None:
    load_dotenv()
    forced = os.environ.get("LLM_PROVIDER", "").lower()
    if forced:
        return None if forced == "none" else forced
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("OPENROUTER_API_KEY"):
        return "openrouter"
    return "ollama" if _ollama_up() else None


def get_llm():
    name = provider()
    if name is None:
        return None
    try:
        from langchain_openai import ChatOpenAI
        from pydantic import SecretStr
    except ImportError:
        return None
    model = os.environ.get("LLM_MODEL", DEFAULT_MODELS.get(name, ""))
    timeout = float(os.environ.get("LLM_TIMEOUT_S", 60))
    if name == "openai":
        return ChatOpenAI(model=model, temperature=0, timeout=timeout, max_retries=2)
    if name == "openrouter":
        return ChatOpenAI(
            model=model,
            temperature=0,
            timeout=timeout,
            base_url="https://openrouter.ai/api/v1",
            api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),
        )
    if name == "ollama" and _ollama_up():
        return ChatOpenAI(
            model=model,
            temperature=0,
            timeout=timeout,
            base_url="http://localhost:11434/v1",
            api_key=SecretStr("ollama"),
        )
    return None


def model_name(llm) -> str:
    return str(getattr(llm, "model_name", None) or getattr(llm, "model", None) or type(llm).__name__)


def _prices(model: str) -> tuple[float, float]:
    default = DEFAULT_PRICES.get(model, (0.0, 0.0))
    return (
        float(os.environ.get("LLM_PRICE_INPUT_PER_M", default[0])),
        float(os.environ.get("LLM_PRICE_OUTPUT_PER_M", default[1])),
    )


def usage_record(component: str, llm, message, started: float) -> dict:
    """Token usage, latency and cost of one model call, from the provider's usage metadata."""
    usage = getattr(message, "usage_metadata", None) or {}
    tokens_in, tokens_out = int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
    model = model_name(llm)
    price_in, price_out = _prices(model)
    return {
        "component": component,
        "model": model,
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "cost_usd": round((tokens_in * price_in + tokens_out * price_out) / 1e6, 6),
    }


def summarise_usage(records: list[dict]) -> dict:
    return {
        "calls": len(records),
        "input_tokens": sum(r["input_tokens"] for r in records),
        "output_tokens": sum(r["output_tokens"] for r in records),
        "latency_ms": sum(r["latency_ms"] for r in records),
        "cost_usd": round(sum(r["cost_usd"] for r in records), 6),
    }


@dataclass
class SpendLimit:
    """Caps on model use: tokens per investigation and cost per run. Shared across the
    investigations of one cycle, so a runaway exception cannot spend the whole allowance."""

    max_tokens_per_investigation: int = field(
        default_factory=lambda: int(os.environ.get("LLM_MAX_TOKENS_PER_INVESTIGATION", 40_000))
    )
    max_cost_per_run_usd: float = field(
        default_factory=lambda: float(os.environ.get("LLM_MAX_COST_PER_RUN_USD", 0.50))
    )
    spent_usd: float = 0.0

    def record(self, rec: dict) -> None:
        self.spent_usd += rec["cost_usd"]

    def run_exhausted(self) -> bool:
        return self.spent_usd >= self.max_cost_per_run_usd
