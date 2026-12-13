"""Check retrieval alone: does the right passage come back in the top k?

For every checklist item whose answer key names evidence (e.g. "Section 3.1, page 2"),
this looks for that section and page among the TOP_K retrieved passages and prints the rank.
It makes no Claude calls, so it is free and runs in CI on every push.

If the hit rate falls below MIN_HIT_RATE the script exits with an error, which fails
the CI job (same idea as promote_if_passes in the credit risk project).

Run from the repo root:
    python scripts/check_retrieval.py
"""
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gapchecker.index import build_index, get_embedder  # noqa: E402
from gapchecker.ingest import chunk_document  # noqa: E402
from gapchecker.retrieve import TOP_K, load_checklist, retrieve  # noqa: E402

DOC_PATH = Path("test_docs/TD-001.md")
KEY_PATH = Path("answer_key/TD-001.yaml")
CHECKLIST_PATH = Path("checklist/SR26-2-Checklist.yaml")
MIN_HIT_RATE = 0.7

EVIDENCE = re.compile(r"Section ([\d.]+), page (\d+)")


def is_hit(passage, number, page):
    return passage["page"] == page and re.match(rf"{re.escape(number)}\b", passage["section"]) is not None


def check_retrieval():
    chunks = chunk_document(DOC_PATH)
    collection = build_index(chunks, get_embedder())
    items = load_checklist(CHECKLIST_PATH)
    key = yaml.safe_load(KEY_PATH.read_text(encoding="utf-8"))["items"]
    print(f"\n===== Retrieval Check: {DOC_PATH} ({len(chunks)} chunks, top {TOP_K}) =====")

    hits, total = 0, 0
    for item in items:
        expected = key[item["id"]]
        passages = retrieve(collection, item)
        match = EVIDENCE.search(expected["evidence"] or "")
        if match:
            number, page = match.group(1), int(match.group(2))
            rank = next((i + 1 for i, p in enumerate(passages) if is_hit(p, number, page)), None)
            total += 1
            hits += rank is not None
            status = f"hit at rank {rank}" if rank else "MISS"
            print(f"  {item['id']} expected section {number}, page {page}: {status}")
        else:
            top = passages[0]
            print(f"  {item['id']} no evidence expected; top passage '{top['section']}' "
                  f"(page {top['page']}, distance {top['distance']})")

    hit_rate = round(hits / total, 4)
    print(f"\n  Hit rate: {hits} of {total} = {hit_rate}")
    return hit_rate


if __name__ == "__main__":
    hit_rate = check_retrieval()
    if hit_rate < MIN_HIT_RATE:
        raise SystemExit(f"Retrieval check failed: hit rate {hit_rate} below {MIN_HIT_RATE}")
