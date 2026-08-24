from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from models.schemas import RoundTranscript, TranscriptEntry

_ROLE_STYLE = {
    "interviewer": ("blue", "🔵"),
    "candidate": ("green", "🟢"),
    "system": ("yellow", "⚠️"),
}


class InterviewReplay:
    """
    Read a saved transcript.json and replay it in the terminal.

    Usage:
        replay = InterviewReplay()
        await replay.replay("./output/.../round1_transcript.json")
    """

    def __init__(self) -> None:
        self._console = Console()

    async def replay(self, transcript_path: str | Path, speed: float = 1.0) -> None:
        """
        Re-play a saved transcript entry by entry.

        speed=1.0  → simulate realistic pacing (~0.5s per turn)
        speed=0    → print everything at once
        """
        path = Path(transcript_path)
        if not path.exists():
            self._console.print(f"[red]File not found: {path}[/red]")
            return

        data = json.loads(path.read_text(encoding="utf-8"))
        rt = RoundTranscript(**data)

        self._console.rule(f"[bold cyan]回放: {rt.round_name} ({rt.session_id})[/bold cyan]")

        for entry in rt.messages:
            self._print_entry(entry, rt.interviewer_persona)
            if speed > 0:
                await asyncio.sleep(0.4 / speed)

        self._console.rule("[dim]回放结束[/dim]")

        if rt.evaluation:
            self._console.print(
                Panel(
                    f"评分: [bold]{rt.evaluation.score}/100[/bold]\n"
                    f"建议: {rt.evaluation.recommendation}\n"
                    f"总评: {rt.evaluation.summary}",
                    title="[bold magenta]面试评估[/bold magenta]",
                    border_style="magenta",
                )
            )

    async def highlight_weaknesses(self, transcript_path: str | Path) -> list[dict[str, Any]]:
        """
        Analyse a transcript for weak moments:
        - Questions the interviewer had to repeat / follow up ≥2 times
        - Candidate hedge phrases ("不确定", "没接触过", "让我想想" …)
        - Evaluations that mark specific topics as weaknesses
        """
        path = Path(transcript_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        rt = RoundTranscript(**data)

        HEDGE_PHRASES = [
            "不太确定", "没接触过", "让我想想", "这个我不太了解",
            "我不确定", "没做过", "不熟悉", "忘了",
        ]

        weaknesses: list[dict[str, Any]] = []
        messages = rt.messages

        for i, entry in enumerate(messages):
            if entry.role != "candidate":
                continue
            hedges = [p for p in HEDGE_PHRASES if p in entry.content]
            if hedges:
                # Find the interviewer question that preceded this
                question = ""
                for j in range(i - 1, -1, -1):
                    if messages[j].role == "interviewer":
                        question = messages[j].content
                        break
                weaknesses.append(
                    {
                        "round": rt.round_name,
                        "turn": entry.turn,
                        "type": "hedge",
                        "interviewer_question": question[:300],
                        "candidate_answer": entry.content[:300],
                        "issue": f"候选人使用了模糊表达: {', '.join(hedges)}",
                        "suggestion": "建议提前准备该话题，或在简历中补充相关经历",
                    }
                )

        # Mark weaknesses from evaluation
        if rt.evaluation:
            for weakness in rt.evaluation.weaknesses:
                weaknesses.append(
                    {
                        "round": rt.round_name,
                        "turn": -1,
                        "type": "evaluation",
                        "interviewer_question": "",
                        "candidate_answer": "",
                        "issue": f"面试官评估: {weakness}",
                        "suggestion": "根据面试官反馈进行针对性准备",
                    }
                )

        # Print highlighted results
        if weaknesses:
            self._console.rule("[bold red]薄弱环节[/bold red]")
            for w in weaknesses:
                self._console.print(
                    Panel(
                        f"[bold]问题:[/bold] {w['issue']}\n"
                        f"[dim]面试官问:[/dim] {w['interviewer_question'][:150] or 'N/A'}\n"
                        f"[dim]候选人答:[/dim] {w['candidate_answer'][:150] or 'N/A'}\n"
                        f"[bold green]建议:[/bold green] {w['suggestion']}",
                        title=f"[red]{w['round']} · 第{w['turn']}轮[/red]",
                        border_style="red",
                    )
                )
        else:
            self._console.print("[green]未发现明显薄弱环节 ✅[/green]")

        return weaknesses

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _print_entry(self, entry: TranscriptEntry, interviewer_persona: str) -> None:
        style, icon = _ROLE_STYLE.get(entry.role, ("white", "•"))
        if entry.role == "interviewer":
            label = interviewer_persona or "面试官"
        elif entry.role == "candidate":
            label = "候选人"
        else:
            label = "系统"

        self._console.print(
            Text(f"{icon} {label} (Turn {entry.turn}):", style=f"bold {style}")
        )
        self._console.print(Text(entry.content, style=style))
        self._console.print("")
