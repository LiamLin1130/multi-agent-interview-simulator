from __future__ import annotations

import re
from pathlib import Path


class ResumeParser:
    """
    Lightweight resume parser supporting .txt, .md, and .pdf files.

    Returns the raw text content.  For PDFs, PyPDF2 is used if available;
    otherwise falls back to a helpful error message.
    """

    @staticmethod
    def parse(file_path: str | Path) -> str:
        """
        Read and return the resume text.

        Supports: .txt, .md, .pdf
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Resume file not found: {path}")

        suffix = path.suffix.lower()

        if suffix in (".txt", ".md"):
            return path.read_text(encoding="utf-8")

        if suffix == ".pdf":
            return ResumeParser._parse_pdf(path)

        raise ValueError(
            f"Unsupported resume format '{suffix}'. "
            "Please provide a .txt, .md, or .pdf file."
        )

    @staticmethod
    def _parse_pdf(path: Path) -> str:
        try:
            import PyPDF2  # type: ignore[import]
        except ImportError:
            raise ImportError(
                "PyPDF2 is required to parse PDF resumes. "
                "Install it with: pip install PyPDF2"
            )

        text_parts: list[str] = []
        with open(path, "rb") as fh:
            reader = PyPDF2.PdfReader(fh)
            for page in reader.pages:
                page_text = page.extract_text() or ""
                text_parts.append(page_text)

        return "\n".join(text_parts)

    @staticmethod
    def summarise(resume_text: str, max_chars: int = 800) -> str:
        """
        Return a short summary of the resume for injecting into interviewer prompts.

        Attempts to extract the candidate's name, education, and project bullets.
        Falls back to a simple truncation if structure can't be determined.
        """
        lines = [line.strip() for line in resume_text.splitlines() if line.strip()]

        # Try to find a name (first non-empty line heuristic)
        name = lines[0] if lines else "候选人"

        # Collect lines that look like section headers or bullet points
        key_lines: list[str] = []
        for line in lines[:60]:  # scan first 60 lines
            if len(line) > 3:
                key_lines.append(line)
            if len("\n".join(key_lines)) > max_chars:
                break

        summary = "\n".join(key_lines)
        if len(summary) > max_chars:
            summary = summary[:max_chars] + "..."

        return f"候选人姓名（猜测）：{name}\n\n{summary}"
