"""Search the KB: python -m knowledge "query words" [k]"""
import sys

from .store import KnowledgeBase

if __name__ == "__main__":
    kb = KnowledgeBase.load()
    for r in kb.retrieve(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5):
        print(f"[{r['score']}] {r['source']} | {r['locator']} | {r['claim_type']}\n    {r['text'][:300]!r}\n")
