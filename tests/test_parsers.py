"""Tests for rag_kit.parsers (FR-3)."""

from __future__ import annotations

from pathlib import Path

import docx as docx_lib
import pytest

from rag_kit.parsers import SUPPORTED_TYPES, get_parser, normalize_text
from rag_kit.parsers.base import ParseError
from rag_kit.parsers.docx import DocxParser
from rag_kit.parsers.markdown import MarkdownParser
from rag_kit.parsers.pdf import PdfParser
from rag_kit.parsers.text import TextParser

FIXTURES = Path(__file__).parent / "fixtures"


def _minimal_pdf(text: str = "Hello PDF", title: str | None = None) -> bytes:
    """Hand-craft a minimal valid one-page PDF with a short text stream."""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        None,  # placeholder for the content stream, built below
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    stream = f"BT /F1 24 Tf 72 720 Td ({text}) Tj ET".encode()
    objects[3] = (
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
    )
    if title is not None:
        objects.append(b"<< /Title (" + title.encode() + b") >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    trailer = f"<< /Size {len(objects) + 1} /Root 1 0 R"
    if title is not None:
        trailer += f" /Info {len(objects)} 0 R"
    trailer += " >>"
    out += b"trailer\n" + trailer.encode() + f"\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    return bytes(out)


@pytest.fixture
def pdf_file(tmp_path: Path) -> Path:
    path = tmp_path / "report.pdf"
    path.write_bytes(_minimal_pdf("Hello PDF", title="Quarterly Report"))
    return path


@pytest.fixture
def docx_file(tmp_path: Path) -> Path:
    document = docx_lib.Document()
    document.add_heading("Meeting Notes", level=1)
    document.add_paragraph("Opening remarks were brief.")
    document.add_heading("Decisions", level=2)
    document.add_paragraph("We chose option B.")
    document.add_paragraph("Budget was approved.")
    path = tmp_path / "meeting.docx"
    document.save(str(path))
    return path


# --- registry ---------------------------------------------------------------


def test_supported_types():
    assert SUPPORTED_TYPES == {"md", "txt", "pdf", "docx"}


def test_get_parser_returns_instances():
    assert isinstance(get_parser("md"), MarkdownParser)
    assert isinstance(get_parser("txt"), TextParser)
    assert isinstance(get_parser("pdf"), PdfParser)
    assert isinstance(get_parser("DOCX"), DocxParser)  # case-insensitive
    assert get_parser("exe") is None


def test_normalize_text_collapses_blank_runs_and_trailing_spaces():
    raw = "a  \n\n\n\n\nb\t\nc   "
    assert normalize_text(raw) == "a\n\nb\nc"


# --- markdown ----------------------------------------------------------------


def test_markdown_headings_and_title():
    doc = MarkdownParser().parse(FIXTURES / "sample.md")
    assert doc.title == "Project Aurora"
    headings = [s.heading for s in doc.sections]
    assert headings == ["Project Aurora", "Architecture", "Storage", "Roadmap"]


def test_markdown_strips_syntax_lightly():
    doc = MarkdownParser().parse(FIXTURES / "sample.md")
    intro = doc.sections[0].text
    assert "bold" in intro and "**" not in intro
    assert "emphasis" in intro and "*emphasis*" not in intro
    assert "inline code" in intro and "`" not in intro
    assert "link" in intro and "https://example.com" not in intro
    assert "diagram" in intro and "![" not in intro


def test_markdown_normalizes_whitespace_and_keeps_code_content():
    doc = MarkdownParser().parse(FIXTURES / "sample.md")
    arch = doc.sections[1].text
    assert "\n\n\n" not in arch
    assert "trailing spaces." in arch and "spaces.   " not in arch
    assert "x = 1" in arch  # fenced code content kept
    assert "```" not in arch  # fence lines dropped
    assert "# not a heading" in arch  # heading inside fence did not split


def test_markdown_blockquote_and_no_h1_title(tmp_path: Path):
    storage = MarkdownParser().parse(FIXTURES / "sample.md").sections[2]
    assert storage.text == "Quoted wisdom here."
    path = tmp_path / "no-title.md"
    path.write_text("## Only h2\n\nBody.\n")
    doc = MarkdownParser().parse(path)
    assert doc.title == "no-title"


def test_markdown_missing_file_raises_parse_error(tmp_path: Path):
    with pytest.raises(ParseError):
        MarkdownParser().parse(tmp_path / "missing.md")


# --- text --------------------------------------------------------------------


def test_text_single_section_and_title():
    doc = TextParser().parse(FIXTURES / "notes.txt")
    assert doc.title == "notes"
    assert len(doc.sections) == 1
    text = doc.sections[0].text
    assert text.startswith("First paragraph")
    assert "Third paragraph" in text
    assert "\n\n\n" not in text
    assert doc.sections[0].heading is None


def test_text_missing_file_raises_parse_error(tmp_path: Path):
    with pytest.raises(ParseError):
        TextParser().parse(tmp_path / "missing.txt")


# --- pdf ---------------------------------------------------------------------


def test_pdf_pages_and_metadata_title(pdf_file: Path):
    doc = PdfParser().parse(pdf_file)
    assert doc.title == "Quarterly Report"
    assert len(doc.sections) == 1
    assert doc.sections[0].page == 1
    assert "Hello PDF" in doc.sections[0].text


def test_pdf_title_falls_back_to_stem(tmp_path: Path):
    path = tmp_path / "untitled.pdf"
    path.write_bytes(_minimal_pdf("Body text"))
    doc = PdfParser().parse(path)
    assert doc.title == "untitled"


def test_pdf_corrupt_raises_parse_error(tmp_path: Path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4 this is not really a pdf at all")
    with pytest.raises(ParseError):
        PdfParser().parse(path)


def test_pdf_encrypted_raises_parse_error(tmp_path: Path, pdf_file: Path):
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter()
    writer.append(PdfReader(str(pdf_file)))
    writer.encrypt("secret", algorithm="RC4-128")
    path = tmp_path / "locked.pdf"
    with path.open("wb") as fh:
        writer.write(fh)
    with pytest.raises(ParseError, match="encrypted"):
        PdfParser().parse(path)


# --- docx --------------------------------------------------------------------


def test_docx_headings_split_sections(docx_file: Path):
    doc = DocxParser().parse(docx_file)
    assert doc.title == "Meeting Notes"
    headings = [s.heading for s in doc.sections]
    assert headings == ["Meeting Notes", "Decisions"]
    assert "Opening remarks" in doc.sections[0].text
    decisions = doc.sections[1].text
    assert "option B" in decisions and "Budget was approved." in decisions


def test_docx_core_properties_title(tmp_path: Path):
    document = docx_lib.Document()
    document.core_properties.title = "Official Title"
    document.add_paragraph("Just a body paragraph.")
    path = tmp_path / "props.docx"
    document.save(str(path))
    doc = DocxParser().parse(path)
    assert doc.title == "Official Title"
    assert len(doc.sections) == 1
    assert doc.sections[0].heading is None


def test_docx_corrupt_raises_parse_error(tmp_path: Path):
    path = tmp_path / "broken.docx"
    path.write_bytes(b"this is not a zip archive")
    with pytest.raises(ParseError):
        DocxParser().parse(path)


# --- shared contract -----------------------------------------------------------


def test_full_text_property(docx_file: Path):
    doc = DocxParser().parse(docx_file)
    assert "Opening remarks were brief." in doc.full_text
