#!/usr/bin/env python3
"""
Multi-Agent Interview Simulation System
Entry point
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

# Ensure project root is on the path so relative imports work
_ROOT = Path(__file__).parent
sys.path.insert(0, str(_ROOT))

from display.live_console import LiveConsole
from display.replay import InterviewReplay
from display.weakness_analyzer import WeaknessAnalyzer
from models.provider import LLMProvider
from orchestrator.dispatcher import Dispatcher
from utils.logger import get_logger
from utils.resume_parser import ResumeParser

load_dotenv()
console = Console()
logger = get_logger()


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

def load_config(config_path: Path) -> dict:
    with open(config_path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

async def run_interview(args: argparse.Namespace, config: dict) -> None:
    """Default mode: run a live interview simulation."""
    resume_path = Path(args.resume)
    num_groups: int = args.groups
    quiet: bool = args.quiet
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Parse resume
    console.print(Panel(f"[bold cyan]📄 解析简历: {resume_path.name}[/bold cyan]"))
    resume_text = ResumeParser.parse(resume_path)
    resume_summary = ResumeParser.summarise(resume_text)

    # Save parsed resume
    (output_dir / "resume_parsed.md").write_text(resume_text, encoding="utf-8")

    console.print(f"[green]✓ 简历解析完成 ({len(resume_text)} 字符)[/green]")
    console.print(f"[dim]摘要预览:\n{resume_summary[:300]}...[/dim]\n")

    # Build provider
    provider = LLMProvider(config)

    # Build display
    live_console: LiveConsole | None = None
    on_event = None

    if not quiet:
        live_console = LiveConsole(num_groups=num_groups)
        live_console.start()
        on_event = live_console.on_event

    interview_config = config.get("interview", {})
    interview_config["max_turns_per_round"] = interview_config.get("max_turns_per_round", 12)

    dispatcher = Dispatcher(
        provider=provider,
        interview_config=interview_config,
        output_dir=output_dir,
        on_event=on_event,
    )

    try:
        console.print(
            f"\n[bold yellow]🚀 启动 {num_groups} 组并发面试...[/bold yellow]\n"
        )
        final_report = await dispatcher.run(
            resume_text=resume_text,
            resume_summary=resume_summary,
            num_groups=num_groups,
        )
    finally:
        if live_console:
            live_console.stop()

    # Print final summary
    console.print("\n")
    console.print(
        Panel(
            f"[bold]综合评分:[/bold] {final_report.overall_score}/100\n"
            f"[bold]最终建议:[/bold] {final_report.final_recommendation}\n\n"
            f"{final_report.consistency_analysis}",
            title="[bold green]面试结束 — 综合报告[/bold green]",
            border_style="green",
        )
    )

    # Run weakness analysis
    console.print("\n[bold cyan]🔍 生成简历改进建议...[/bold cyan]")
    analyzer = WeaknessAnalyzer(provider)
    weakness_report = await analyzer.analyze(
        session_results=final_report.sessions,
        resume_text=resume_text,
    )

    # Save weakness report as markdown
    weakness_md = _render_weakness_md(weakness_report)
    (output_dir / "weakness_analysis.md").write_text(weakness_md, encoding="utf-8")

    # Cost summary
    cost = provider.get_cost_summary()
    total = cost.get("__total__", {})
    console.print(
        f"\n[dim]Token 用量: {total.get('tokens', 0):,} | "
        f"预估成本: ${total.get('estimated_cost_usd', 0):.4f}[/dim]"
    )
    console.print(f"[dim]输出目录: {output_dir.resolve()}[/dim]")


async def run_replay(args: argparse.Namespace) -> None:
    """Replay mode: re-display a saved transcript."""
    replay = InterviewReplay()
    transcript_path = Path(args.replay)

    if transcript_path.is_dir():
        # Replay all transcripts in the directory
        for json_file in sorted(transcript_path.glob("**/*_transcript.json")):
            console.print(f"\n[bold cyan]--- {json_file.name} ---[/bold cyan]")
            await replay.replay(json_file, speed=args.speed)
            await replay.highlight_weaknesses(json_file)
    else:
        await replay.replay(transcript_path, speed=args.speed)
        await replay.highlight_weaknesses(transcript_path)


async def run_analyze(args: argparse.Namespace, config: dict) -> None:
    """Analyze mode: generate weakness report from existing output directory."""
    import json as _json
    from models.schemas import EvaluationResult, RoundTranscript, SessionResult

    analyze_dir = Path(args.analyze)
    resume_text = ResumeParser.parse(Path(args.resume))

    # Load all session results
    session_results: list[SessionResult] = []
    for group_dir in sorted(analyze_dir.glob("group_*")):
        if not group_dir.is_dir():
            continue
        rounds = []
        for transcript_file in sorted(group_dir.glob("*_transcript.json")):
            data = _json.loads(transcript_file.read_text(encoding="utf-8"))
            rounds.append(RoundTranscript(**data))
        if rounds:
            result = SessionResult(
                session_id=group_dir.name,
                group_index=len(session_results) + 1,
                rounds=rounds,
            )
            session_results.append(result)

    if not session_results:
        console.print("[red]在指定目录中未找到面试记录。[/red]")
        return

    provider = LLMProvider(config)
    analyzer = WeaknessAnalyzer(provider)
    weakness_report = await analyzer.analyze(session_results, resume_text)

    weakness_md = _render_weakness_md(weakness_report)
    output_path = analyze_dir / "weakness_analysis.md"
    output_path.write_text(weakness_md, encoding="utf-8")
    console.print(f"[green]✓ 分析报告已保存: {output_path}[/green]")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _render_weakness_md(report) -> str:  # type: ignore[no-untyped-def]
    from models.schemas import WeaknessReport
    r: WeaknessReport = report
    lines = ["# 简历弱点分析报告", "", f"## 总体印象", "", r.overall_impression, ""]

    if r.weak_points:
        lines += ["## 薄弱点", ""]
        SEV = {"high": "🔴 高", "medium": "🟡 中", "low": "🟢 低"}
        for w in r.weak_points:
            lines += [
                f"### {SEV.get(w.severity, w.severity)}优先级 — {w.area}",
                f"- **证据**: {w.evidence}",
                f"- **简历缺口**: {w.resume_gap}",
                "- **改进建议**:",
            ] + [f"  - {a}" for a in w.action_items] + [""]

    if r.strong_points:
        lines += ["## 优势亮点", ""]
        for s in r.strong_points:
            lines += [f"### {s.area}", f"- 证据: {s.evidence}"]
            if s.suggestion:
                lines.append(f"- 建议: {s.suggestion}")
            lines.append("")

    if r.resume_rewrite_suggestions:
        lines += ["## 简历修改建议（逐条）", ""]
        for sug in r.resume_rewrite_suggestions:
            lines += [
                f"### {sug.section}",
                "**原文:**",
                f"> {sug.original}",
                "",
                "**建议改为:**",
                f"> {sug.suggested}",
                "",
                f"**原因:** {sug.reason}",
                "",
            ]

    if r.interview_prep_suggestions:
        lines += ["## 面试准备建议", ""]
        for i, tip in enumerate(r.interview_prep_suggestions, 1):
            lines.append(f"{i}. {tip}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multi-Agent Interview Simulation System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 单组面试（实时显示）
  python main.py --resume ./resume.pdf

  # 3 组并发面试
  python main.py --resume ./resume.pdf --groups 3

  # 静默模式
  python main.py --resume ./resume.pdf --groups 2 --quiet

  # 复盘回放
  python main.py --replay ./output/2026-03-28_14-30-00/group_1

  # 只运行简历分析
  python main.py --analyze ./output/2026-03-28_14-30-00 --resume ./resume.pdf
""",
    )
    parser.add_argument("--resume", help="简历文件路径 (.txt / .md / .pdf)")
    parser.add_argument("--groups", type=int, default=1, help="并发面试组数 (默认 1)")
    parser.add_argument("--output", default="./output", help="输出目录 (默认 ./output)")
    parser.add_argument("--config", default="./config.yaml", help="配置文件路径")
    parser.add_argument("--quiet", action="store_true", help="静默模式，不实时显示对话")
    parser.add_argument("--replay", help="复盘模式：传入 transcript 文件或目录路径")
    parser.add_argument("--speed", type=float, default=1.0, help="复盘回放速度 (0=立即, 1.0=正常)")
    parser.add_argument("--analyze", help="分析模式：传入已有输出目录路径")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        console.print(f"[red]配置文件不存在: {config_path}[/red]")
        sys.exit(1)
    config = load_config(config_path)

    # Dispatch to appropriate mode
    if args.replay:
        asyncio.run(run_replay(args))

    elif args.analyze:
        if not args.resume:
            console.print("[red]--analyze 模式需要同时提供 --resume 参数[/red]")
            sys.exit(1)
        asyncio.run(run_analyze(args, config))

    elif args.resume:
        asyncio.run(run_interview(args, config))

    else:
        parser.print_help()
        sys.exit(0)


if __name__ == "__main__":
    main()
