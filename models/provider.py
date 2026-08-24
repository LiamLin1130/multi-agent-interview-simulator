from __future__ import annotations

import os
import re
import time
from collections import defaultdict
from typing import Any

import openai
from tenacity import retry, stop_after_attempt, wait_exponential


# Approximate cost per 1M tokens (input) by model — update as needed
_MODEL_COST_PER_1M: dict[str, float] = {
    "deepseek-chat": 0.27,
    "deepseek-reasoner": 0.55,
    "gpt-4o": 2.50,
    "claude-sonnet-4-20250514": 3.00,
}


def _resolve_env(value: str) -> str:
    """Replace ${VAR} placeholders with environment variable values."""
    pattern = re.compile(r"\$\{(\w+)\}")
    def replacer(m: re.Match) -> str:
        var = m.group(1)
        env_val = os.environ.get(var, "")
        if not env_val:
            raise EnvironmentError(
                f"Environment variable '{var}' is not set. "
                f"Please export it before running the simulation."
            )
        return env_val
    return pattern.sub(replacer, value)


class LLMProvider:
    """
    Unified LLM access layer.

    Reads provider and role-model mapping from the config dict produced by
    config.yaml.  All agents call `chat(role, messages)` and this class
    routes to the correct backend transparently.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self._role_map: dict[str, dict[str, str]] = config.get("role_model_mapping", {})
        self._clients: dict[str, openai.AsyncOpenAI] = {}
        self._provider_models: dict[str, dict[str, str]] = {}

        # Build clients lazily from configured providers. Providers whose keys
        # are absent are skipped, so a DeepSeek-only setup does not require
        # unrelated OpenAI/Anthropic credentials.
        for name, pcfg in config.get("providers", {}).items():
            try:
                api_key = _resolve_env(pcfg["api_key"])
            except EnvironmentError:
                continue
            base_url = pcfg.get("base_url", "")
            self._clients[name] = openai.AsyncOpenAI(
                api_key=api_key,
                base_url=base_url if base_url else None,
            )
            self._provider_models[name] = pcfg.get("models", {})

        if not self._clients:
            raise EnvironmentError(
                "No configured LLM provider has an available API key. "
                "Copy .env.example to .env and configure the provider used in config.yaml."
            )

        # Token / cost tracking
        self._usage: dict[str, dict[str, int]] = defaultdict(
            lambda: {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def chat(
        self,
        role: str,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> str:
        """
        Send `messages` to the model mapped to `role` and return the reply.

        Parameters
        ----------
        role:
            One of the keys defined under `role_model_mapping` in config.yaml
            (e.g. "interviewer_round1", "candidate", "orchestrator").
        messages:
            OpenAI-style list of {"role": ..., "content": ...} dicts.
        temperature:
            Sampling temperature forwarded to the API.
        """
        provider_name, model_id = self._resolve_role(role)
        return await self._call(provider_name, model_id, messages, temperature, role, **kwargs)

    def get_cost_summary(self) -> dict[str, Any]:
        """Return a breakdown of token usage and estimated USD cost."""
        summary: dict[str, Any] = {}
        total_tokens = 0
        total_cost = 0.0

        for role, usage in self._usage.items():
            tokens = usage["total_tokens"]
            # Find the model for this role to look up cost
            _, model_id = self._resolve_role(role)
            cost_per_1m = _MODEL_COST_PER_1M.get(model_id, 1.0)
            cost = tokens / 1_000_000 * cost_per_1m
            summary[role] = {"tokens": tokens, "estimated_cost_usd": round(cost, 6)}
            total_tokens += tokens
            total_cost += cost

        summary["__total__"] = {
            "tokens": total_tokens,
            "estimated_cost_usd": round(total_cost, 6),
        }
        return summary

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_role(self, role: str) -> tuple[str, str]:
        """Return (provider_name, model_id) for the given role."""
        mapping = self._role_map.get(role)
        if mapping is None:
            # Fall back to orchestrator mapping, then first available provider
            mapping = self._role_map.get("orchestrator", {})
        provider_name: str = mapping.get("provider", next(iter(self._clients)))
        if provider_name not in self._clients:
            raise EnvironmentError(
                f"Provider '{provider_name}' is mapped to role '{role}' but is not available. "
                "Check config.yaml and the corresponding environment variable."
            )
        model_id: str = mapping.get("model", "")

        if not model_id:
            models = self._provider_models.get(provider_name, {})
            model_id = models.get("default", "gpt-4o")

        return provider_name, model_id

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    async def _call(
        self,
        provider_name: str,
        model_id: str,
        messages: list[dict[str, str]],
        temperature: float,
        role: str,
        **kwargs: Any,
    ) -> str:
        client = self._clients[provider_name]
        response = await client.chat.completions.create(
            model=model_id,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            **kwargs,
        )
        # Track token usage
        if response.usage:
            u = self._usage[role]
            u["prompt_tokens"] += response.usage.prompt_tokens
            u["completion_tokens"] += response.usage.completion_tokens
            u["total_tokens"] += response.usage.total_tokens

        return response.choices[0].message.content or ""
