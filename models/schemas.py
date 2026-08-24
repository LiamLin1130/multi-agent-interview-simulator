from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class EvaluationResult(BaseModel):
    score: int = Field(ge=0, le=100)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    recommendation: Literal["通过", "待定", "不通过"] = "待定"
    summary: str = ""


class TranscriptEntry(BaseModel):
    turn: int
    role: Literal["interviewer", "candidate", "system"]
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    token_count: int = 0


class RoundTranscript(BaseModel):
    session_id: str
    round_type: str
    round_name: str
    interviewer_persona: str = ""
    messages: list[TranscriptEntry] = Field(default_factory=list)
    evaluation: EvaluationResult | None = None
    total_tokens: int = 0

    def total_turns(self) -> int:
        return max((e.turn for e in self.messages), default=0)


class SessionResult(BaseModel):
    session_id: str
    group_index: int
    rounds: list[RoundTranscript] = Field(default_factory=list)
    overall_score: float = 0.0
    final_recommendation: str = ""
    completed_at: datetime = Field(default_factory=datetime.utcnow)


class WeakPoint(BaseModel):
    area: str
    severity: Literal["high", "medium", "low"]
    evidence: str
    resume_gap: str
    action_items: list[str] = Field(default_factory=list)


class StrongPoint(BaseModel):
    area: str
    evidence: str
    suggestion: str = ""


class ResumeSuggestion(BaseModel):
    section: str
    original: str
    suggested: str
    reason: str


class WeaknessReport(BaseModel):
    overall_impression: str = ""
    weak_points: list[WeakPoint] = Field(default_factory=list)
    strong_points: list[StrongPoint] = Field(default_factory=list)
    resume_rewrite_suggestions: list[ResumeSuggestion] = Field(default_factory=list)
    interview_prep_suggestions: list[str] = Field(default_factory=list)


class FinalReport(BaseModel):
    candidate_name: str = "候选人"
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    sessions: list[SessionResult] = Field(default_factory=list)
    weakness_report: WeaknessReport | None = None
    overall_score: float = 0.0
    final_recommendation: str = ""
    consistency_analysis: str = ""


class CostSummary(BaseModel):
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    breakdown: dict[str, Any] = Field(default_factory=dict)
