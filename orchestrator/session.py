from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any, Callable, Coroutine

from agents.candidate import CandidateAgent
from agents.interviewer import InterviewerHR, InterviewerRound1, InterviewerRound2, _InterviewerBase
from models.provider import LLMProvider
from models.schemas import (
    EvaluationResult,
    RoundTranscript,
    SessionResult,
    TranscriptEntry,
)

EventCallback = Callable[[str, dict[str, Any]], Coroutine[Any, Any, None]]

_ROUND_CONFIG = [
    {
        "type": "round1",
        "name": "一面技术面",
        "cls": InterviewerRound1,
        "persona": "资深后端工程师",
        "max_turns": 12,
    },
    {
        "type": "round2",
        "name": "二面技术面",
        "cls": InterviewerRound2,
        "persona": "技术总监",
        "max_turns": 12,
    },
    {
        "type": "hr",
        "name": "三面HR面",
        "cls": InterviewerHR,
        "persona": "高级HR",
        "max_turns": 10,
    },
]


class InterviewSession:
    """
    Manages a complete 3-round interview for one candidate instance.

    The `on_event` callback is called for every significant event so the
    display layer can update in real time.
    """

    def __init__(
        self,
        session_id: str,
        group_index: int,
        provider: LLMProvider,
        resume_content: str,
        resume_summary: str,
        on_event: EventCallback | None = None,
        interview_config: dict[str, Any] | None = None,
    ) -> None:
        self.session_id = session_id
        self.group_index = group_index
        self.status: str = "pending"

        cfg = interview_config or {}
        self._max_turns = cfg.get("max_turns_per_round", 12)

        self._on_event = on_event or self._noop_event

        # Build agents
        self.candidate = CandidateAgent(
            agent_id=f"{session_id}_candidate",
            provider=provider,
            resume_content=resume_content,
        )

        self._interviewers: list[dict[str, Any]] = []
        for i, rcfg in enumerate(_ROUND_CONFIG):
            interviewer = rcfg["cls"](
                agent_id=f"{session_id}_{rcfg['type']}",
                provider=provider,
                persona=rcfg["persona"],
                resume_summary=resume_summary,
            )
            self._interviewers.append(
                {
                    "type": rcfg["type"],
                    "name": rcfg["name"],
                    "persona": rcfg["persona"],
                    "agent": interviewer,
                    "max_turns": min(self._max_turns, rcfg["max_turns"]),
                }
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run_all_rounds(self) -> SessionResult:
        self.status = "in_progress"
        await self._emit("session_start", {"session_id": self.session_id, "group_index": self.group_index})

        round_transcripts: list[RoundTranscript] = []
        prev_summary: str = ""

        for idx, rcfg in enumerate(self._interviewers):
            # Inject previous round summary into interviewer context
            if prev_summary and idx > 0:
                context_msg = f"【前序面试反馈摘要】\n{prev_summary}\n\n请在此基础上继续深入考察。"
                rcfg["agent"].inject_context(context_msg)

            transcript = await self._run_round(rcfg)
            round_transcripts.append(transcript)

            # Generate summary for hand-off to next round
            prev_summary = await rcfg["agent"].get_summary()
            await self._emit(
                "round_summary",
                {
                    "session_id": self.session_id,
                    "round": rcfg["name"],
                    "summary": prev_summary,
                },
            )

            # Reset candidate history between rounds (keeps persona, not history)
            self.candidate.reset()

        # Build session result
        scores = [t.evaluation.score for t in round_transcripts if t.evaluation]
        overall = sum(scores) / len(scores) if scores else 0.0
        recs = [t.evaluation.recommendation for t in round_transcripts if t.evaluation]
        final_rec = self._aggregate_recommendation(recs)

        result = SessionResult(
            session_id=self.session_id,
            group_index=self.group_index,
            rounds=round_transcripts,
            overall_score=round(overall, 1),
            final_recommendation=final_rec,
        )

        self.status = "completed"
        await self._emit(
            "session_complete",
            {
                "session_id": self.session_id,
                "overall_score": result.overall_score,
                "final_recommendation": final_rec,
            },
        )
        return result

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _run_round(self, rcfg: dict[str, Any]) -> RoundTranscript:
        round_name: str = rcfg["name"]
        interviewer: _InterviewerBase = rcfg["agent"]
        max_turns: int = rcfg["max_turns"]

        await self._emit(
            "round_start",
            {"session_id": self.session_id, "round": round_name, "persona": rcfg["persona"]},
        )

        transcript = RoundTranscript(
            session_id=self.session_id,
            round_type=rcfg["type"],
            round_name=round_name,
            interviewer_persona=rcfg["persona"],
        )

        turn = 0
        # Interviewer opens the round
        opening = await interviewer.respond(
            f"请开始面试。候选人已准备好，请进行开场并开始你的提问。"
        )
        self._record(transcript, turn, "interviewer", opening)
        await self._emit(
            "message",
            {
                "session_id": self.session_id,
                "round": round_name,
                "role": "interviewer",
                "content": opening,
                "turn": turn,
                "persona": rcfg["persona"],
            },
        )

        end_round = "[END_ROUND]" in opening

        for turn in range(1, max_turns + 1):
            if end_round:
                break

            # Candidate responds to the latest interviewer message
            last_interviewer_msg = transcript.messages[-1].content
            candidate_reply = await self.candidate.respond(last_interviewer_msg)
            self._record(transcript, turn, "candidate", candidate_reply)
            await self._emit(
                "message",
                {
                    "session_id": self.session_id,
                    "round": round_name,
                    "role": "candidate",
                    "content": candidate_reply,
                    "turn": turn,
                },
            )

            # Interviewer's next move
            if turn == max_turns:
                interviewer_prompt = (
                    candidate_reply
                    + "\n\n（提示：这是最后一轮对话，请做总结并在末尾加上 [END_ROUND] 结束面试）"
                )
            else:
                interviewer_prompt = candidate_reply

            interviewer_msg = await interviewer.respond(interviewer_prompt)
            self._record(transcript, turn, "interviewer", interviewer_msg)
            await self._emit(
                "message",
                {
                    "session_id": self.session_id,
                    "round": round_name,
                    "role": "interviewer",
                    "content": interviewer_msg,
                    "turn": turn,
                    "persona": rcfg["persona"],
                },
            )

            end_round = "[END_ROUND]" in interviewer_msg

        # Evaluate
        await self._emit(
            "evaluating",
            {"session_id": self.session_id, "round": round_name},
        )
        evaluation = await interviewer.evaluate(interviewer.conversation_history)
        transcript.evaluation = evaluation
        transcript.total_tokens = sum(e.token_count for e in transcript.messages)

        await self._emit(
            "evaluation",
            {
                "session_id": self.session_id,
                "round": round_name,
                "result": evaluation.model_dump(),
            },
        )
        return transcript

    @staticmethod
    def _record(
        transcript: RoundTranscript, turn: int, role: str, content: str
    ) -> None:
        transcript.messages.append(
            TranscriptEntry(turn=turn, role=role, content=content)  # type: ignore[arg-type]
        )

    @staticmethod
    def _aggregate_recommendation(recs: list[str]) -> str:
        if recs.count("通过") >= 2:
            return "建议录用"
        if recs.count("不通过") >= 2:
            return "建议拒绝"
        return "待讨论"

    async def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        try:
            await self._on_event(event_type, payload)
        except Exception:
            pass  # Never let display errors crash the interview

    @staticmethod
    async def _noop_event(event_type: str, payload: dict[str, Any]) -> None:
        pass
