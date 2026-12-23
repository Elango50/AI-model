"""Chunk store + BM25 retriever. Index is a JSON file under data/knowledge (gitignored)."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, asdict, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = ROOT / "data" / "knowledge" / "index.json"
_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("a an the of to in on and or for is are was be as at by it its this that with from not no".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


@dataclass
class Chunk:
    id: str
    source: str            # e.g. "sofus-nl/strategies/23-trend-pullback.md"
    title: str             # heading path
    text: str
    claim_type: str = "concept"   # concept | rule | evidence | lesson | risk
    license: str = ""
    locator: str = ""      # page or section reference
    tags: list[str] = field(default_factory=list)


class KnowledgeBase:
    def __init__(self, chunks: list[Chunk] | None = None):
        self.chunks: list[Chunk] = chunks or []
        self._built = False

    # ---- build / persist
    def add(self, chunk: Chunk) -> None:
        self.chunks.append(chunk)
        self._built = False

    def _build(self) -> None:
        self._tf = [Counter(tokenize(c.title + " " + c.title + " " + " ".join(c.tags) + " " + c.text)) for c in self.chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 1.0
        df: Counter = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(self.chunks)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self._built = True

    def save(self, path: Path = INDEX_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([asdict(c) for c in self.chunks]), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = INDEX_PATH) -> "KnowledgeBase":
        if not path.exists():
            return cls([])
        return cls([Chunk(**d) for d in json.loads(path.read_text(encoding="utf-8"))])

    # ---- retrieval
    def retrieve(self, query: str, k: int = 5, claim_types: set[str] | None = None,
                 k1: float = 1.5, b: float = 0.75) -> list[dict]:
        if not self.chunks:
            return []
        if not self._built:
            self._build()
        q = tokenize(query)
        out = []
        for i, c in enumerate(self.chunks):
            if claim_types and c.claim_type not in claim_types:
                continue
            tf, dl, s = self._tf[i], self._len[i], 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self._idf.get(t, 0.0) * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self._avg))
            if s > 0:
                out.append((s, c))
        out.sort(key=lambda x: -x[0])
        return [{"score": round(s, 3), "source": c.source, "locator": c.locator, "title": c.title,
                 "claim_type": c.claim_type, "license": c.license, "text": c.text} for s, c in out[:k]]
