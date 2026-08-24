from __future__ import annotations

import json
import re
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from models.provider import LLMProvider
from models.schemas import (
    EvaluationResult,
    ResumeSuggestion,
    RoundTranscript,
    SessionResult,
    StrongPoint,
    WeakPoint,
    WeaknessReport,
)


class WeaknessAnalyzer:
    """
    Analyses all interview transcripts and evaluations to produce a
    structured resume-improvement report.
    """

    def __init__(self, provider: LLMProvider) -> None:
        self._provider = provider
        self._console = Console()

    async def analyze(
        self,
        session_results: list[SessionResult],
        resume_text: str,
    ) -> WeaknessReport:
        """
        Calls the orchestrator LLM to build a full WeaknessReport and
        prints a rich summary to the terminal.
        """
        # Flatten all evaluations and key transcript snippets
        eval_summaries: list[str] = []
        for result in session_results:
            for rt in result.rounds:
                if rt.evaluation:
                    ev = rt.evaluation
                    eval_summaries.append(
                        f"[{result.session_id}/{rt.round_name}] "
                        f"分={ev.score}, 优={ev.strengths}, 劣={ev.weaknesses}"
                    )

        # Sample candidate hedge moments from transcripts
        hedge_phrases = [
            "不太确定", "没接触过", "让我想想", "这个我不太了解",
            "我不确定", "没做过", "不熟悉",
        ]
        hedge_moments: list[str] = []
        for result in session_results:
            for rt in result.rounds:
                for entry in rt.messages:
                    if entry.role == "candidate":
                        for phrase in hedge_phrases:
                            if phrase in entry.content:
                                # Find prior interviewer question
                                idx = rt.messages.index(entry)
                                q = next(
                                    (m.content[:100] for m in reversed(rt.messages[:idx])
                                     if m.role == "interviewer"),
                                    ""
                                )
                                hedge_moments.append(
                                    f"[{rt.round_name}] 问: {q}…  答: {entry.content[:100]}…"
                                )
                                break

        eval_block = "\n".join(eval_summaries)
        hedge_block = "\n".join(hedge_moments[:10])  # cap to 10

        prompt = f"""你是一位专业的求职顾问。请根据以下面试数据和原始简历，生成一份结构化的简历改进报告。

## 面试评估汇总
{eval_block}

## 候选人薄弱表现片段（模糊表达）
{hedge_block if hedge_block else '（无明显薄弱片段）'}

## 原始简历
{resume_text[:3000]}

请严格按照以下 JSON 格式返回（不要包含其他文字）：
{{
  "overall_impression": "...",
  "weak_points": [
    {{
      "area": "技术领域名",
      "severity": "high|medium|low",
      "evidence": "面试数据中的证据",
      "resume_gap": "简历中缺少什么",
      "action_items": ["改进建议1", "改进建议2"]
    }}
  ],
  "strong_points": [
    {{
      "area": "优势领域",
      "evidence": "证据",
      "suggestion": "如何在简历中更好地呈现"
    }}
  ],
  "resume_rewrite_suggestions": [
    {{
      "section": "简历章节名",
      "original": "原文片段",
      "suggested": "建议改写",
      "reason": "改写原因"
    }}
  ],
  "interview_prep_suggestions": [
    "面试准备建议1",
    "面试准备建议2"
  ]
}}"""

        raw = await self._provider.chat(
            role="orchestrator",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,
        )

        # Parse JSON
        json_match = re.search(r"\{[\s\S]+\}", raw)
        report = WeaknessReport()
        if json_match:
            try:
                data = json.loads(json_match.group())
                report = WeaknessReport(
                    overall_impression=data.get("overall_impression", ""),
                    weak_points=[WeakPoint(**w) for w in data.get("weak_points", [])],
                    strong_points=[StrongPoint(**s) for s in data.get("strong_points", [])],
                    resume_rewrite_suggestions=[
                        ResumeSuggestion(**r)
                        for r in data.get("resume_rewrite_suggestions", [])
                    ],
                    interview_prep_suggestions=data.get("interview_prep_suggestions", []),
                )
            except Exception:
                report.overall_impression = raw[:500]

        self._print_report(report)
        return report

    # ------------------------------------------------------------------
    # Terminal rendering
    # ------------------------------------------------------------------

    def _print_report(self, report: WeaknessReport) -> None:
        console = self._console
        console.rule("[bold cyan]简历改进分析报告[/bold cyan]")

        if report.overall_impression:
            console.print(
                Panel(report.overall_impression, title="总体印象", border_style="cyan")
            )

        # Weak points
        if report.weak_points:
            table = Table(title="薄弱点分析", show_lines=True)
            table.add_column("领域", style="bold red")
            table.add_column("优先级", justify="center")
            table.add_column("证据", max_width=40)
            table.add_column("简历缺口", max_width=35)
            table.add_column("改进建议", max_width=40)
            SEV_ICON = {"high": "🔴", "medium": "🟡", "low": "🟢"}
            for w in report.weak_points:
                table.add_row(
                    w.area,
                    SEV_ICON.get(w.severity, "") + " " + w.severity,
                    w.evidence,
                    w.resume_gap,
                    "\n".join(f"• {a}" for a in w.action_items),
                )
            console.print(table)

        # Strong points
        if report.strong_points:
            console.print("\n[bold green]✅ 优势亮点[/bold green]")
            for s in report.strong_points:
                console.print(f"  [bold]{s.area}[/bold]: {s.evidence}")
                if s.suggestion:
                    console.print(f"    → {s.suggestion}")

        # Resume rewrites
        if report.resume_rewrite_suggestions:
            console.rule("[bold yellow]简历逐条修改建议[/bold yellow]")
            for sug in report.resume_rewrite_suggestions:
                console.print(
                    Panel(
                        f"[dim]原文:[/dim] {sug.original}\n\n"
                        f"[bold green]建议:[/bold green] {sug.suggested}\n\n"
                        f"[italic]原因: {sug.reason}[/italic]",
                        title=f"[yellow]{sug.section}[/yellow]",
                        border_style="yellow",
                    )
                )

        # Interview prep
        if report.interview_prep_suggestions:
            console.rule("[bold blue]面试准备建议[/bold blue]")
            for i, tip in enumerate(report.interview_prep_suggestions, 1):
                console.print(f"  {i}. {tip}")
