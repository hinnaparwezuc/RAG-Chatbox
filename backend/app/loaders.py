"""Turn files into plain text.

Supports .txt, .md, .pdf and .html/.htm. Unknown extensions raise
``UnsupportedFileType`` rather than being guessed at, so ingestion failures are
explicit instead of silently producing garbage chunks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".html", ".htm", ".rst"}


class UnsupportedFileType(ValueError):
    pass


@dataclass
class LoadedDocument:
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _load_pdf(data: bytes) -> tuple[str, dict[str, Any]]:
    import io

    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    text = "\n\n".join(p for p in pages if p)
    return text, {"page_count": len(reader.pages)}


def _load_html(data: bytes) -> tuple[str, dict[str, Any]]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(data.decode("utf-8", errors="replace"), "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else ""
    text = soup.get_text("\n")
    return text, ({"title": title} if title else {})


def load_bytes(filename: str, data: bytes) -> LoadedDocument:
    """Extract text from raw bytes, dispatching on the filename's extension."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileType(
            f"Cannot read '{filename}'. Supported types: "
            f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if suffix == ".pdf":
        text, extra = _load_pdf(data)
    elif suffix in {".html", ".htm"}:
        text, extra = _load_html(data)
    else:
        text, extra = data.decode("utf-8", errors="replace"), {}

    metadata: dict[str, Any] = {"source": filename, "file_type": suffix.lstrip(".")}
    metadata.update(extra)
    return LoadedDocument(text=text, metadata=metadata)


def load_file(path: Path) -> LoadedDocument:
    doc = load_bytes(path.name, path.read_bytes())
    doc.metadata["source"] = path.name
    doc.metadata["path"] = str(path)
    return doc


def discover_files(root: Path) -> list[Path]:
    """List every supported file under ``root`` (or ``root`` itself if it's a file)."""
    if root.is_file():
        return [root] if root.suffix.lower() in SUPPORTED_EXTENSIONS else []
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
