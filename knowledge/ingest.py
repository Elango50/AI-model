"""Build the knowledge index from local sources. Run: python -m knowledge.ingest"""
from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

from .store import Chunk, KnowledgeBase

logging.getLogger("pypdf").setLevel(logging.ERROR)
ROOT = Path(__file__).resolve().parents[1]
STRATEGY_DIR = Path(r"D:\trade\swing-trading-strategies\swing-trading-strategies-main")
BOOK_PDF = Path(r"C:\Users\elang\Downloads\Swing Trading For Dummies 2008.pdf")
LESSONS = ROOT / "knowledge" / "lessons.md"
MAX_CHARS = 1800


def split_markdown(text: str, source: str, license_: str, claim_type: str = "concept") -> list[Chunk]:
    """Split by headings; long sections are split on paragraph boundaries."""
    chunks, path, buf = [], [], []

    def flush():
        body = "\n".join(buf).strip()
        if not body:
            return
        title = " > ".join(path) or source
        parts, cur = [], ""
        for para in re.split(r"\n\s*\n", body):
            if len(cur) + len(para) > MAX_CHARS and cur:
                parts.append(cur)
                cur = ""
            cur += para + "\n\n"
        parts.append(cur)
        for n, p in enumerate(parts):
            ct = claim_type
            low = title.lower()
            if "entry" in low or "exit" in low or "stop" in low:
                ct = "rule"
            elif "risk" in low or "failure" in low:
                ct = "risk"
            chunks.append(Chunk(id=f"{source}#{len(chunks)}", source=source, title=title, text=p.strip(),
                                claim_type=ct, license=license_, locator=f"{title} ({n + 1}/{len(parts)})"))

    for line in text.splitlines():
        m = re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            flush()
            buf = []
            lvl = len(m.group(1))
            path[:] = path[: lvl - 1] + [m.group(2).strip()]
        else:
            buf.append(line)
    flush()
    return chunks


def ingest_markdown_dir(kb: KnowledgeBase, base: Path, rel: str, license_: str, label: str) -> int:
    n = 0
    for f in sorted((base / rel).glob("*.md")) if rel else sorted(base.glob("*.md")):
        for c in split_markdown(f.read_text(encoding="utf-8", errors="ignore"), f"{label}/{f.name}", license_):
            kb.add(c)
            n += 1
    return n


def ingest_book(kb: KnowledgeBase, pdf: Path) -> int:
    import pypdf
    r = pypdf.PdfReader(str(pdf))
    n = 0
    for pno, page in enumerate(r.pages, 1):
        txt = (page.extract_text() or "").replace("\ufffd", "'")
        txt = re.sub(r"\s+\n", "\n", txt).strip()
        if len(txt) < 200:
            continue
        # one chunk per PDF page; locator = PDF page index (private personal-use copy)
        kb.add(Chunk(id=f"book#{pno}", source="Swing Trading For Dummies (2008, Omar Bassal)", title=f"book p.{pno}",
                     text=txt, claim_type="concept", license="user-owned copy; private index, not redistributed",
                     locator=f"pdf page {pno}"))
        n += 1
    return n


def build() -> KnowledgeBase:
    kb = KnowledgeBase()
    counts = {}
    if (STRATEGY_DIR / "strategies").exists():
        counts["strategies"] = ingest_markdown_dir(kb, STRATEGY_DIR, "strategies", "MIT (sofus-nl)", "sofus-nl/strategies")
        counts["resources"] = ingest_markdown_dir(kb, STRATEGY_DIR, "resources", "MIT (sofus-nl)", "sofus-nl/resources")
    if LESSONS.exists():
        for c in split_markdown(LESSONS.read_text(encoding="utf-8"), "own-research/lessons", "own work", "lesson"):
            c.claim_type = "lesson"
            kb.add(c)
            counts["lessons"] = counts.get("lessons", 0) + 1
    if BOOK_PDF.exists():
        counts["book_pages"] = ingest_book(kb, BOOK_PDF)
    kb.save()
    print("indexed", len(kb.chunks), "chunks", counts)
    return kb


if __name__ == "__main__":
    build()
