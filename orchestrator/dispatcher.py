from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Coroutine

from models.provider import LLMProvider
from models.schemas import FinalReport, SessionResult, WeaknessReport
from .session import InterviewSession, EventCallback

_CONCURRENCY_LIMIT = 3  # Max simultaneous interview groups


class Dispatcher:
    """
    Top-level orchestrator.

    Creates N InterviewSession instances, runs them concurrently via
    asyncio.gather, then synthesises a final report.
    """

    def __init__(
        self,
        provider: LLMProvider,
        interview_config: dict[str, Any],
        output_dir: Path,
        on_event: EventCallback | None = None,
    ) -> None:
        self._provider = provider
        self._interview_config = interview_config
        self._output_dir = output_dir
        self._on_event = on_event

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(
        self,
        resume_text: str,
        resume_summary: str,
        num_groups: int = 1,
    ) -> FinalReport:
        """
        Full pipeline:
        1. Create N InterviewSessions
        2. Run them concurrently (with semaphore)
        3. Generate final report
        4. Save all outputs
        """
        sessions = self._build_sessions(resume_text, resume_summary, num_groups)

        semaphore = asyncio.Semaphore(_CONCURRENCY_LIMIT)

        async def run_with_limit(session: InterviewSession) -> SessionResult:
            async with semaphore:
                return await session.run_all_rounds()

        session_results: list[SessionResult] = list(
            await asyncio.gather(*[run_with_limit(s) for s in sessions])
        )

        # Generate final consolidated report
        final_report = await self._generate_final_report(session_results, resume_text)

        # Persist everything
        self._save_outputs(session_results, final_report)

        return final_report

    async def _generate_final_report(
        self,
        results: list[SessionResult],
        resume_text: str,
    ) -> FinalReport:
        """Use the orchestrator LLM to synthesise a final cross-group report."""
        summary_parts: list[str] = []
        for r in results:
            for rt in r.rounds:
                if rt.evaluation:
                    summary_parts.append(
                        f"[{r.session_id} / {rt.round_name}] "
                        f"评分={rt.evaluation.score}, "
                        f"建议={rt.evaluation.recommendation}, "
                        f"总结={rt.evaluation.summary}"
                    )

        combined = "\n".join(summary_parts)
        prompt = f"""以下是多组面试的评估结果汇总：

{combined}

请综合分析：
1. 各组评分的一致性（不同面试组对同一候选人评价是否一致）
2. 候选人的核心优势和主要短板
3. 最终录用建议

请以简洁的中文段落形式回答（300字以内）。"""

        analysis = await self._provider.chat(
            role="orchestrator",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,
        )

        overall_scores = [r.overall_score for r in results if r.overall_score > 0]
        overall = sum(overall_scores) / len(overall_scores) if overall_scores else 0.0

        all_recs = [r.final_recommendation for r in results]
        final_rec = "建议录用" if all_recs.count("建议录用") > len(all_recs) / 2 else "待讨论"

        return FinalReport(
            sessions=results,
            overall_score=round(overall, 1),
            final_recommendation=final_rec,
            consistency_analysis=analysis,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_sessions(
        self,
        resume_text: str,
        resume_summary: str,
        num_groups: int,
    ) -> list[InterviewSession]:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        sessions: list[InterviewSession] = []
        for i in range(num_groups):
            session_id = f"group_{i + 1}_{ts}"
            session = InterviewSession(
                session_id=session_id,
                group_index=i + 1,
                provider=self._provider,
                resume_content=resume_text,
                resume_summary=resume_summary,
                on_event=self._on_event,
                interview_config=self._interview_config,
            )
            sessions.append(session)
        return sessions

    def _save_outputs(
        self,
        results: list[SessionResult],
        final_report: FinalReport,
    ) -> None:
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_dir = self._output_dir / ts
        run_dir.mkdir(parents=True, exist_ok=True)

        # Per-group outputs
        for result in results:
            group_dir = run_dir / result.session_id
            group_dir.mkdir(parents=True, exist_ok=True)

            for rt in result.rounds:
                # Transcript JSON
                transcript_path = group_dir / f"{rt.round_type}_transcript.json"
                transcript_path.write_text(
                    rt.model_dump_json(indent=2, default=str),
                    encoding="utf-8",
                )
                # Evaluation JSON
                if rt.evaluation:
                    eval_path = group_dir / f"{rt.round_type}_evaluation.json"
                    eval_path.write_text(
                        rt.evaluation.model_dump_json(indent=2),
                        encoding="utf-8",
                    )

            # Group markdown report
            report_md = self._render_group_report(result)
            (group_dir / "group_report.md").write_text(report_md, encoding="utf-8")

        # Final consolidated report
        final_md = self._render_final_report(final_report)
        (run_dir / "final_report.md").write_text(final_md, encoding="utf-8")

        # Cost summary
        cost = self._provider.get_cost_summary()
        (run_dir / "cost_summary.json").write_text(
            json.dumps(cost, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _render_group_report(result: SessionResult) -> str:
        lines = [
            f"# 面试评估报告 — {result.session_id}",
            "",
            f"- 面试时间：{result.completed_at.strftime('%Y-%m-%d %H:%M')}",
            f"- 综合评分：{result.overall_score}/100",
            f"- 最终建议：{result.final_recommendation}",
            "",
            "## 各轮评分",
            "",
        ]
        for rt in result.rounds:
            ev = rt.evaluation
            if ev:
                lines += [
                    f"### {rt.round_name}",
                    f"- 面试官：{rt.interviewer_persona}",
                    f"- 综合评分：{ev.score}/100",
                    f"- 优势：{', '.join(ev.strengths) or '无'}",
                    f"- 不足：{', '.join(ev.weaknesses) or '无'}",
                    f"- 建议：{ev.recommendation}",
                    f"- 总评：{ev.summary}",
                    "",
                ]
        return "\n".join(lines)

    @staticmethod
    def _render_final_report(report: FinalReport) -> str:
        lines = [
            "# 综合面试评估报告",
            "",
            f"- 生成时间：{report.timestamp.strftime('%Y-%m-%d %H:%M')}",
            f"- 参与面试组数：{len(report.sessions)}",
            f"- 综合评分：{report.overall_score}/100",
            f"- 最终建议：{report.final_recommendation}",
            "",
            "## 跨组一致性分析",
            "",
            report.consistency_analysis,
            "",
        ]
        return "\n".join(lines)
