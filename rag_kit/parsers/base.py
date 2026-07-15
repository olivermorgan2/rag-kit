"""Parser protocol. One parser per file type; register in PARSERS."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from rag_kit.types import ParsedDocument


class ParseError(Exception):
    """Raised when a file cannot be parsed; recorded per file, never fatal to a run."""


class Parser(Protocol):
    def parse(self, path: Path) -> ParsedDocument: ...
