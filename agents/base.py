from __future__ import annotations

from typing import Any

from models.provider import LLMProvider


class BaseAgent:
    """
    Foundation class for all interview agents.

    Each instance owns its conversation history and knows its role/model.
    Sub-classes set `role` and `system_prompt` before calling super().__init__().
    """

    role: str = "orchestrator"
    default_temperature: float = 0.7

    def __init__(
        self,
        agent_id: str,
        system_prompt: str,
        provider: LLMProvider,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.system_prompt = system_prompt
        self._provider = provider
        self.metadata: dict[str, Any] = metadata or {}
        self.conversation_history: list[dict[str, str]] = []

    # ------------------------------------------------------------------
    # Core interaction
    # ------------------------------------------------------------------

    async def respond(
        self,
        user_message: str,
        temperature: float | None = None,
    ) -> str:
        """
        Append `user_message` to history, call the LLM, store the reply,
        and return the reply text.
        """
        self.conversation_history.append({"role": "user", "content": user_message})

        messages = self._build_messages()
        reply = await self._provider.chat(
            role=self.role,
            messages=messages,
            temperature=temperature if temperature is not None else self.default_temperature,
        )

        self.conversation_history.append({"role": "assistant", "content": reply})
        return reply

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def inject_context(self, context: str) -> None:
        """
        Prepend extra context as a user message so the agent is aware of it
        at the start of its next turn without appearing in system_prompt.
        """
        self.conversation_history.append({"role": "user", "content": context})
        # Acknowledge injection silently (no API call)
        self.conversation_history.append(
            {"role": "assistant", "content": "好的，我已了解上述背景信息。"}
        )

    def reset(self) -> None:
        """Clear conversation history (keeps system prompt)."""
        self.conversation_history = []

    async def get_summary(self) -> str:
        """Ask the agent to summarise the conversation so far in ≤200 words."""
        prompt = (
            "请用不超过200字总结我们刚才这轮对话的关键要点，"
            "重点包括：候选人表现出的优势、薄弱环节、以及你的总体评价。"
            "请使用简洁的要点列表格式。"
        )
        return await self.respond(prompt, temperature=0.3)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_messages(self) -> list[dict[str, str]]:
        msgs: list[dict[str, str]] = [{"role": "system", "content": self.system_prompt}]
        msgs.extend(self.conversation_history)
        return msgs
