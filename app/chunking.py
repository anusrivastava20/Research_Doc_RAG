"""Split text at paragraphs, pack them up to a size limit, and keep a small overlap."""
import re

from .logs import log

MAX_CHARS = 1600   # roughly 400 tokens
OVERLAP_CHARS = 200


def _pieces(text):
    """Yield (joiner, text). Paragraphs first, then sentences, then a hard cut."""
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)  # rejoin words split across PDF lines
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if len(para) <= MAX_CHARS:
            if para:
                yield "\n\n", para
            continue
        for sentence in re.split(r"(?<=[.;:?!]) ", para):
            for i in range(0, len(sentence), MAX_CHARS):
                yield " ", sentence[i:i + MAX_CHARS]


def _tail(text):
    """The last few words of a chunk, starting at a word boundary."""
    if len(text) <= OVERLAP_CHARS:
        return text
    return text[-OVERLAP_CHARS:].split(" ", 1)[-1]


def chunk(text):
    chunks, current = [], ""
    for joiner, piece in _pieces(text):
        if current and len(current) + len(piece) + 2 > MAX_CHARS:
            chunks.append(current)
            current = _tail(current)
            if len(current) + len(piece) + 2 > MAX_CHARS:
                current = ""
        current = f"{current}{joiner}{piece}" if current else piece
    if current:
        chunks.append(current)
    log.debug("%d chars -> %d chunks, sizes %s", len(text), len(chunks), [len(c) for c in chunks])
    return chunks
