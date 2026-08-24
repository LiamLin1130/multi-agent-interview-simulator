from __future__ import annotations

from pathlib import Path

from models.provider import LLMProvider
from .base import BaseAgent

_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


class CandidateAgent(BaseAgent):
    """
    Simulates a real job candidate based on the parsed resume content.

    The resume is injected into the system prompt so the candidate
    answers questions truthfully and consistently across all rounds.
    """

    role = "candidate"

    def __init__(
        self,
        agent_id: str,
        provider: LLMProvider,
        resume_content: str,
    ) -> None:
        template_path = _PROMPTS_DIR / "candidate.txt"
        if not template_path.exists():
            raise FileNotFoundError(f"Prompt file not found: {template_path}")

        template = template_path.read_text(encoding="utf-8")
        system_prompt = template.replace("{resume_content}", resume_content)

        super().__init__(
            agent_id=agent_id,
            system_prompt=system_prompt,
            provider=provider,
            metadata={"resume_length": len(resume_content)},
        )
