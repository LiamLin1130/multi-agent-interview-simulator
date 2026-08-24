from pathlib import Path

import pytest

from utils.resume_parser import ResumeParser


def test_parse_markdown_resume(tmp_path: Path):
    resume = tmp_path / "resume.md"
    resume.write_text("# 张三\n\n## 项目\n- 多 Agent 面试系统", encoding="utf-8")

    assert "多 Agent" in ResumeParser.parse(resume)


def test_rejects_unsupported_format(tmp_path: Path):
    resume = tmp_path / "resume.docx"
    resume.write_bytes(b"placeholder")

    with pytest.raises(ValueError, match="Unsupported resume format"):
        ResumeParser.parse(resume)


def test_summarise_is_bounded():
    summary = ResumeParser.summarise("张三\n" + "项目经验很丰富\n" * 100, max_chars=80)

    assert summary.startswith("候选人姓名（猜测）：张三")
    assert len(summary) < 130

