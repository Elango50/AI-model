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


RAW = ROOT / "data" / "knowledge" / "raw"
# file -> (citation, license note, tags)
PAPERS = {
    "tsmom.pdf": ("Moskowitz, Ooi, Pedersen - Time Series Momentum", "author-hosted (NYU Stern)", ["momentum", "trend"]),
    "valmom.pdf": ("Asness, Moskowitz, Pedersen - Value and Momentum Everywhere", "author-hosted (NYU Stern)", ["momentum", "value"]),
    "fact_fiction_momentum.pdf": ("Asness et al. - Fact, Fiction and Momentum Investing", "AQR-hosted", ["momentum"]),
    "momentum_crashes.pdf": ("Daniel, Moskowitz - Momentum Crashes", "author institution working paper", ["momentum", "regime", "risk"]),
    "india_momentum_arxiv.pdf": ("Devulapally, Tripurana - Momentum in the Indian stock market", "arXiv", ["momentum", "india"]),
    "nse_joshipura.pdf": ("Joshipura - Momentum on NSE (NSE research)", "NSE research archive", ["momentum", "india"]),
    "nse_cnx100_momentum.pdf": ("NSE research - CNX 100 momentum study 2012", "NSE research archive", ["momentum", "india"]),
    "pairs_gatev.pdf": ("Gatev, Goetzmann, Rouwenhorst - Pairs Trading", "Yale SOM working paper", ["mean-reversion", "pairs"]),
    "deflated_sharpe.pdf": ("Bailey, Lopez de Prado - The Deflated Sharpe Ratio", "author-hosted", ["overfitting", "validation"]),
    "pbo.pdf": ("Bailey et al. - Probability of Backtest Overfitting", "author-hosted", ["overfitting", "validation"]),
    "harvey_cross_section.pdf": ("Harvey, Liu, Zhu - ...and the Cross-Section of Expected Returns", "author-hosted (Duke)", ["overfitting", "multiple-testing"]),
    "ml_funds_fail.pdf": ("Lopez de Prado - 10 Reasons Most ML Funds Fail", "GARP-hosted", ["ml", "validation"]),
    "osler_support_resistance.pdf": ("Osler (NY Fed) - Support for Resistance", "Federal Reserve Bank of NY", ["support-resistance", "technical"]),
    "lo_foundations_ta.pdf": ("Lo, Mamaysky, Wang - Foundations of Technical Analysis", "course-hosted copy", ["technical", "patterns"]),
    "park_irwin_ta.pdf": ("Park, Irwin - Profitability of Technical Analysis: A Review", "open repository (AgEcon)", ["technical", "evidence"]),
    "sebi_fo_fy22_24.pdf": ("SEBI - Analysis of Profits & Losses in Equity Derivatives FY22-24", "regulator publication", ["retail", "evidence"]),
    "sebi_fo_fy25.pdf": ("SEBI - Equity derivatives study FY25", "regulator publication", ["retail", "evidence"]),
    "sebi_trader_behaviour.pdf": ("SEBI - Trading behaviour of individual traders (2026)", "regulator publication", ["retail", "evidence"]),
    "jump_model_regime.pdf": ("Shu, Yu, Mulvey - Regime-switching jump model", "arXiv", ["regime", "risk"]),
    "dynamic_factor_regime.pdf": ("Dynamic factor allocation with regime-switching signals", "arXiv", ["regime", "momentum"]),
    "gu_kelly_xiu.pdf": ("Gu, Kelly, Xiu - Empirical Asset Pricing via Machine Learning", "author-hosted", ["ml", "evidence"]),
}


def ingest_papers(kb: KnowledgeBase) -> int:
    import pypdf
    n = 0
    for fn, (cite, lic, tags) in PAPERS.items():
        f = RAW / fn
        if not f.exists():
            continue
        try:
            r = pypdf.PdfReader(str(f))
            pages = [(i, (p.extract_text() or "")) for i, p in enumerate(r.pages, 1)]
        except Exception as e:  # noqa: BLE001
            print("skip", fn, e)
            continue
        cur, start = "", 1
        for pno, txt in pages:
            txt = re.sub(r"\s+", " ", txt)
            if not cur:
                start = pno
            cur += txt + " "
            if len(cur) >= MAX_CHARS:
                kb.add(Chunk(id=f"{fn}#{start}", source=cite, title=cite, text=cur.strip(), claim_type="evidence",
                             license=lic, locator=f"pp.{start}-{pno}", tags=tags))
                n += 1
                cur = ""
        if cur.strip():
            kb.add(Chunk(id=f"{fn}#{start}", source=cite, title=cite, text=cur.strip(), claim_type="evidence",
                         license=lic, locator=f"pp.{start}-{pages[-1][0]}", tags=tags))
            n += 1
    return n


class _Text(__import__("html.parser", fromlist=["HTMLParser"]).HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self.skip, self.in_article = [], 0, 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "nav", "footer", "header", "noscript"):
            self.skip += 1
        if tag in ("h1", "h2", "h3"):
            self.parts.append("\n\n## ")
        elif tag in ("p", "li", "br", "tr"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "nav", "footer", "header", "noscript") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip and data.strip():
            self.parts.append(data.strip() + " ")


def ingest_varsity(kb: KnowledgeBase) -> int:
    n = 0
    for f in sorted((RAW / "varsity").glob("*/*.html")):
        t = _Text()
        t.feed(f.read_text(encoding="utf-8", errors="ignore"))
        text = "".join(t.parts)
        if len(text) < 800:
            continue
        module = f.parent.name
        name = re.sub(r"^\d+-", "", f.stem).replace("-", " ")
        for c in split_markdown(f"# {name}\n" + text, f"Zerodha Varsity/{module}/{name}", "free to read (Zerodha); private index", "concept"):
            c.tags = [module]
            kb.add(c)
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
    counts["papers"] = ingest_papers(kb)
    counts["varsity"] = ingest_varsity(kb)
    kb.save()
    print("indexed", len(kb.chunks), "chunks", counts)
    return kb


if __name__ == "__main__":
    build()
