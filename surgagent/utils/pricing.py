from typing import Any

DEFAULT_MODEL_PRICING_USD_PER_1M: dict[str, dict[str, float]] = {
    "gpt-4o": {
        "prompt_tokens": 2.50,
        "cached_prompt_tokens": 1.25,
        "completion_tokens": 10.00,
    },
    "gpt-4o-mini": {
        "prompt_tokens": 0.15,
        "cached_prompt_tokens": 0.075,
        "completion_tokens": 0.60,
    },
    "gpt-5-nano": {
        "prompt_tokens": 0.05,
        "cached_prompt_tokens": 0.005,
        "completion_tokens": 0.40,
    },
    "claude-haiku-4-5": {
        "prompt_tokens": 1.00,
        "cache_read_input_tokens": 0.10,
        "cache_creation_input_tokens_5m": 1.25,
        "cache_creation_input_tokens_1h": 2.00,
        "completion_tokens": 5.00,
    },
    "claude-haiku-4-5-20251001": {
        "prompt_tokens": 1.00,
        "cache_read_input_tokens": 0.10,
        "cache_creation_input_tokens_5m": 1.25,
        "cache_creation_input_tokens_1h": 2.00,
        "completion_tokens": 5.00,
    },
    "claude-sonnet-4-6": {
        "prompt_tokens": 3.00,
        "cache_read_input_tokens": 0.30,
        "cache_creation_input_tokens_5m": 3.75,
        "cache_creation_input_tokens_1h": 6.00,
        "completion_tokens": 15.00,
    },
}


def _normalize_model_name(model: str | None) -> str:
    return str(model or "").strip().lower()


def resolve_model_pricing(
    model: str | None,
    pricing_override: dict[str, Any] | None = None,
) -> dict[str, float] | None:
    if isinstance(pricing_override, dict):
        prompt_rate = pricing_override.get("prompt_tokens")
        completion_rate = pricing_override.get("completion_tokens")
        if prompt_rate is None:
            prompt_rate = pricing_override.get("input_cost_per_million_tokens")
        if completion_rate is None:
            completion_rate = pricing_override.get("output_cost_per_million_tokens")
        if prompt_rate is not None and completion_rate is not None:
            return {
                "prompt_tokens": float(prompt_rate),
                "completion_tokens": float(completion_rate),
            }

    normalized = _normalize_model_name(model)
    if not normalized:
        return None

    if normalized in DEFAULT_MODEL_PRICING_USD_PER_1M:
        return dict(DEFAULT_MODEL_PRICING_USD_PER_1M[normalized])

    for key, value in DEFAULT_MODEL_PRICING_USD_PER_1M.items():
        if normalized.startswith(key):
            return dict(value)
    return None


def estimate_usage_cost(
    model: str | None,
    usage: dict[str, int | float] | None,
    pricing_override: dict[str, Any] | None = None,
    prompt_caching: dict[str, Any] | None = None,
) -> dict[str, float]:
    rates = resolve_model_pricing(model, pricing_override=pricing_override)
    if rates is None:
        return {
            "prompt_cost_usd": 0.0,
            "completion_cost_usd": 0.0,
            "total_cost_usd": 0.0,
            "total_cost_without_cache_usd": 0.0,
            "cache_savings_usd": 0.0,
        }

    usage = usage or {}
    prompt_tokens = float(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = float(usage.get("completion_tokens", 0) or 0)
    cached_prompt_tokens = float(usage.get("cached_prompt_tokens", 0) or 0)
    cache_creation_input_tokens = float(usage.get("cache_creation_input_tokens", 0) or 0)
    cache_read_input_tokens = float(usage.get("cache_read_input_tokens", 0) or 0)

    prompt_rate = rates["prompt_tokens"]
    prompt_cost_without_cache = prompt_tokens * prompt_rate / 1_000_000.0
    prompt_cost = prompt_cost_without_cache

    if cached_prompt_tokens > 0 and "cached_prompt_tokens" in rates:
        uncached_prompt_tokens = max(prompt_tokens - cached_prompt_tokens, 0.0)
        prompt_cost = (
            uncached_prompt_tokens * prompt_rate
            + cached_prompt_tokens * rates["cached_prompt_tokens"]
        ) / 1_000_000.0
        prompt_cost_without_cache = prompt_tokens * prompt_rate / 1_000_000.0
    elif cache_creation_input_tokens > 0 or cache_read_input_tokens > 0:
        cache_ttl = str((prompt_caching or {}).get("ttl") or "").strip().lower()
        creation_rate_key = "cache_creation_input_tokens_1h" if cache_ttl == "1h" else "cache_creation_input_tokens_5m"
        creation_rate = rates.get(creation_rate_key, prompt_rate)
        read_rate = rates.get("cache_read_input_tokens", prompt_rate)
        prompt_cost = (
            prompt_tokens * prompt_rate
            + cache_creation_input_tokens * creation_rate
            + cache_read_input_tokens * read_rate
        ) / 1_000_000.0
        prompt_cost_without_cache = (
            (prompt_tokens + cache_creation_input_tokens + cache_read_input_tokens) * prompt_rate
        ) / 1_000_000.0

    completion_cost = completion_tokens * rates["completion_tokens"] / 1_000_000.0
    total_cost = prompt_cost + completion_cost
    total_cost_without_cache = prompt_cost_without_cache + completion_cost
    return {
        "prompt_cost_usd": prompt_cost,
        "completion_cost_usd": completion_cost,
        "total_cost_usd": total_cost,
        "total_cost_without_cache_usd": total_cost_without_cache,
        "cache_savings_usd": total_cost_without_cache - total_cost,
    }
