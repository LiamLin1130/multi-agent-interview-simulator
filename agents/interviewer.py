from __future__ import annotations

import json
import re
from pathlib import Path

from models.provider import LLMProvider
from models.schemas import EvaluationResult
from .base import BaseAgent

_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


def _load_prompt(filename: str) -> str:
    path = _PROMPTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8")


class _InterviewerBase(BaseAgent):
    """Shared logic for all interviewer sub-types."""

    _prompt_file: str = ""

    def __init__(
        self,
        agent_id: str,
        provider: LLMProvider,
        persona: str = "",
        resume_summary: str = "",
    ) -> None:
        system_prompt = _load_prompt(self._prompt_file)
        if persona:
            system_prompt = f"【你的人设】{persona}\n\n" + system_prompt
        if resume_summary:
            system_prompt += f"\n\n---\n候选人简历摘要：\n{resume_summary}"

        super().__init__(
            agent_id=agent_id,
            system_prompt=system_prompt,
            provider=provider,
            metadata={"persona": persona},
        )

    async def evaluate(self, conversation: list[dict[str, str]]) -> EvaluationResult:
        """
        Ask the model to score the candidate based on the round's conversation.
        Returns a structured EvaluationResult.
        """
        transcript_text = "\n".join(
            f"【{'面试官' if m['role'] == 'assistant' else '候选人'}】{m['content']}"
            for m in conversation
            if m["role"] in ("user", "assistant")
        )

        eval_prompt = f"""请根据以下面试对话，对候选人进行评估。

{transcript_text}

请严格按照以下 JSON 格式返回评估结果（不要包含其他文字）：
{{
  "score": <0-100的整数>,
  "strengths": ["优势1", "优势2", ...],
  "weaknesses": ["不足1", "不足2", ...],
  "recommendation": "通过" | "待定" | "不通过",
  "summary": "一段总结性评语（100字以内）"
}}"""

        raw = await self._provider.chat(
            role=self.role,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": eval_prompt},
            ],
            temperature=0.3,
        )

        # Extract JSON block
        json_match = re.search(r"\{[\s\S]+\}", raw)
        if json_match:
            try:
                data = json.loads(json_match.group())
                return EvaluationResult(**data)
            except (json.JSONDecodeError, Exception):
                pass

        # Fallback: parse score if JSON failed
        score_match = re.search(r'"score"\s*:\s*(\d+)', raw)
        score = int(score_match.group(1)) if score_match else 70
        return EvaluationResult(
            score=score,
            summary=raw[:200],
        )


class InterviewerRound1(_InterviewerBase):
    """First-round technical interviewer (senior backend engineer)."""

    role = "interviewer_round1"
    _prompt_file = "interviewer_round1.txt"


class InterviewerRound2(_InterviewerBase):
    """Second-round technical interviewer (tech director)."""

    role = "interviewer_round2"
    _prompt_file = "interviewer_round2.txt"


class InterviewerHR(_InterviewerBase):
    """Third-round HR interviewer."""

    role = "interviewer_hr"
    _prompt_file = "interviewer_hr.txt"
