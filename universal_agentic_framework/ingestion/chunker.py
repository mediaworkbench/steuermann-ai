"""Text chunking for embedding."""

import re
from typing import Iterator, List, Tuple

# Where a paragraph that is too long for one chunk may be cut, best place first: after a
# sentence, at a line end (lists, tables), between words. A single letter or a one- or
# two-digit number before the dot is an abbreviation or a date ("z. B.", "3. Oktober").
_BREAKS = (
    re.compile(r"(?<=[.!?])(?<!\b\w\.)(?<!\b\d\d\.)\s+"),
    re.compile(r"\s*\n\s*"),
    re.compile(r"\s+"),
)

# A piece of text and the whitespace that separates it from the piece before.
_Unit = Tuple[str, str]


class TextChunker:
    """Chunks text into overlapping segments for embedding.

    Chunks carry the source text unchanged (only the space around paragraphs is
    normalized) and are never longer than ``chunk_size``: embedding models silently cut
    off long input, and the rest of such a chunk could not be found.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        separator: str = "\n\n"
    ):
        """Initialize chunker.

        Args:
            chunk_size: Maximum characters per chunk
            chunk_overlap: Characters to repeat from the previous chunk, in whole words
                and only where they fit
            separator: Primary separator for splitting (paragraphs by default)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator

    def chunk(self, text: str) -> List[str]:
        """Split text into overlapping chunks."""
        if not text or not text.strip():
            return []

        if len(text) <= self.chunk_size:
            return [text]

        chunks: List[str] = []
        current = ""
        for gap, piece in self._units(text):
            if not current:
                current = piece
            elif len(current) + len(gap) + len(piece) <= self.chunk_size:
                current += gap + piece
            else:
                chunks.append(current)
                overlap = self._overlap(current)
                fits = overlap and len(overlap) + len(gap) + len(piece) <= self.chunk_size
                current = overlap + gap + piece if fits else piece
        chunks.append(current)
        return chunks

    def _units(self, text: str) -> Iterator[_Unit]:
        """Paragraphs, with those longer than a chunk broken down further."""
        for paragraph in text.split(self.separator):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            pieces = self._split_long(paragraph)
            yield self.separator, pieces[0][1]
            yield from pieces[1:]

    def _split_long(self, text: str, level: int = 0) -> List[_Unit]:
        if len(text) <= self.chunk_size:
            return [("", text)]
        if level == len(_BREAKS):
            return [("", text[i:i + self.chunk_size]) for i in range(0, len(text), self.chunk_size)]

        units: List[_Unit] = []
        gap, start = "", 0
        for match in [*_BREAKS[level].finditer(text), None]:
            pieces = self._split_long(text[start:match.start()] if match else text[start:], level + 1)
            units.append((gap, pieces[0][1]))
            units.extend(pieces[1:])
            if match:
                gap, start = match.group(), match.end()
        return units

    def _overlap(self, chunk: str) -> str:
        """The last whole words of a chunk, at most ``chunk_overlap`` characters."""
        if self.chunk_overlap <= 0:
            return ""
        if len(chunk) <= self.chunk_overlap:
            return chunk
        tail = chunk[-self.chunk_overlap:]
        if not chunk[-self.chunk_overlap - 1].isspace():
            tail = re.sub(r"^\S*", "", tail)
        return tail.strip()
