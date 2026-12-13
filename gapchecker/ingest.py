"""Load a document and split it into chunks that remember their page and section."""
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

PAGE_MARKER = re.compile(r"^--- Page (\d+) ---\s*$", re.M)
MD_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.M)
NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,80})$", re.M)


@dataclass
class Chunk:
    text: str       # the passage as written in the document
    doc_id: str
    page: int
    section: str    # nearest heading above the passage, e.g. "3.1 Data quality"


def load_pages(path):
    """Return [(page_number, text), ...]. PDFs use real pages; .md/.txt use '--- Page N ---' markers."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]

    text = path.read_text(encoding="utf-8")
    parts = PAGE_MARKER.split(text)  # [front, num, body, num, body, ...]
    if len(parts) == 1:
        return [(1, text)]
    front = parts[0].strip()
    pages = []
    for i in range(1, len(parts), 2):
        number, body = int(parts[i]), parts[i + 1]
        if front and not pages:
            body = front + "\n\n" + body  # title block before the first marker belongs to page 1
        pages.append((number, body))
    return pages


def chunk_document(path, doc_id=None, chunk_size=700, chunk_overlap=100):
    path = Path(path)
    doc_id = doc_id or path.stem
    heading_pattern = NUMBERED_HEADING if path.suffix.lower() == ".pdf" else MD_HEADING
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
        add_start_index=True,
    )

    chunks, carried_heading = [], ""
    for page_number, body in load_pages(path):
        # cut the page at every heading first, so a chunk never mixes two sections
        marks = [(m.start(), m.group(1)) for m in heading_pattern.finditer(body)]
        starts = [0] + [pos for pos, _ in marks if pos > 0]
        ends = starts[1:] + [len(body)]
        for start, end in zip(starts, ends):
            above = [h for pos, h in marks if pos <= start]
            section = above[-1] if above else carried_heading
            for piece in splitter.split_text(body[start:end]):
                text = piece.strip()
                if text:
                    chunks.append(Chunk(text=text, doc_id=doc_id, page=page_number, section=section))
        if marks:
            carried_heading = marks[-1][1]
    return chunks
