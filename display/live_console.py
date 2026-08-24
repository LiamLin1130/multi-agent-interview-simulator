from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Any

from rich.columns import Columns
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.text import Text


_ROLE_STYLE = {
    "interviewer": ("blue", "🔵"),
    "candidate": ("green", "🟢"),
    "system": ("yellow", "⚠️"),
}


class _GroupBuffer:
    """Holds the current display state for a single interview group."""

    def __init__(self, session_id: str, group_index: int) -> None:
        self.session_id = session_id
        self.group_index = group_index
        self.current_round = "初始化中..."
        self.current_persona = ""
        self.turn = 0
        self.lines: list[Text] = []
        self.score_line: str = ""
        self.status: str = "pending"

    def add_message(self, role: str, content: str, turn: int, persona: str = "") -> None:
        self.turn = turn
        style, icon = _ROLE_STYLE.get(role, ("white", "•"))
        label = persona if (role == "interviewer" and persona) else ("候选人" if role == "candidate" else "系统")

        header = Text(f"{icon} {label}:", style=f"bold {style}")
        body = Text(content[:400] + ("…" if len(content) > 400 else ""), style=style)
        self.lines.append(header)
        self.lines.append(body)
        self.lines.append(Text(""))  # blank line

        # Keep only last ~30 lines to avoid terminal overflow
        if len(self.lines) > 30:
            self.lines = self.lines[-30:]

    def render(self) -> Panel:
        title_status = {
            "pending": "[dim]等待中[/dim]",
            "in_progress": "[bold yellow]进行中[/bold yellow]",
            "completed": "[bold green]已完成[/bold green]",
        }.get(self.status, "")

        title = (
            f"[bold]第 {self.group_index} 组 — {self.current_round}[/bold]  "
            f"{title_status}  [dim]轮次 {self.turn}[/dim]"
        )

        content = Text()
        for line in self.lines:
            content.append_text(line)
            content.append("\n")

        if self.score_line:
            content.append(f"\n{self.score_line}", style="bold magenta")

        return Panel(content, title=title, border_style="bright_blue", padding=(0, 1))


class LiveConsole:
    """
    Real-time terminal display powered by rich.

    The display_mode is automatically selected:
      - "single"  : one group  → full-width panel
      - "split"   : 2-3 groups → side-by-side columns
    """

    def __init__(self, num_groups: int = 1) -> None:
        self._console = Console()
        self._groups: dict[str, _GroupBuffer] = {}
        self._num_groups = num_groups
        self._live: Live | None = None
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        self._live = Live(
            console=self._console,
            refresh_per_second=4,
            auto_refresh=True,
        )
        self._live.start()

    def stop(self) -> None:
        if self._live:
            self._live.stop()

    # ------------------------------------------------------------------
    # Event handler (called by InterviewSession via on_event callback)
    # ------------------------------------------------------------------

    async def on_event(self, event_type: str, payload: dict[str, Any]) -> None:
        async with self._lock:
            session_id: str = payload.get("session_id", "unknown")
            buf = self._get_or_create(session_id, payload.get("group_index", 1))

            if event_type == "session_start":
                buf.status = "in_progress"

            elif event_type == "round_start":
                buf.current_round = payload.get("round", "")
                buf.current_persona = payload.get("persona", "")

            elif event_type == "message":
                buf.add_message(
                    role=payload.get("role", "system"),
                    content=payload.get("content", ""),
                    turn=payload.get("turn", 0),
                    persona=payload.get("persona", buf.current_persona),
                )

            elif event_type == "evaluation":
                result = payload.get("result", {})
                score = result.get("score", "?")
                rec = result.get("recommendation", "")
                buf.score_line = (
                    f"[{payload.get('round', '')}] 评分: {score}/100 | 建议: {rec}"
                )

            elif event_type == "session_complete":
                buf.status = "completed"
                overall = payload.get("overall_score", "?")
                final_rec = payload.get("final_recommendation", "")
                buf.score_line = (
                    f"✅ 面试完成 | 综合分: {overall}/100 | {final_rec}"
                )

            self._refresh()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _get_or_create(self, session_id: str, group_index: int) -> _GroupBuffer:
        if session_id not in self._groups:
            self._groups[session_id] = _GroupBuffer(session_id, group_index)
        return self._groups[session_id]

    def _refresh(self) -> None:
        if not self._live:
            return
        panels = [buf.render() for buf in self._groups.values()]
        if not panels:
            return
        if len(panels) == 1:
            renderable = panels[0]
        else:
            renderable = Columns(panels, equal=True, expand=True)
        self._live.update(renderable)

    def print_summary(self, text: str) -> None:
        """Print a non-live summary after the Live context exits."""
        self._console.print(text)
