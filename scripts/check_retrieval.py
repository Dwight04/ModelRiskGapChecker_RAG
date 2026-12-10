"""Does retrieval put the right passage in the top k? Uses the answer key's evidence location.

Run from the repo root:
    python scripts/check_retrieval.py --doc test_docs/TD-001.md --key answer_key/TD-001.yaml --embedder st
"""
import argparse
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gapchecker.index import build_index, get_embedder  # noqa: E402
from gapchecker.ingest import chunk_document  # noqa: E402
from gapchecker.retrieve import load_checklist, retrieve  # noqa: E402

EVIDENCE = re.compile(r"Section ([\d.]+), page (\d+)")


def is_hit(passage, number, page):
    return passage["page"] == page and re.match(rf"{re.escape(number)}\b", passage["section"]) is not None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--checklist", default="checklist/SR26-2-Checklist.yaml")
    parser.add_argument("--embedder", default="st", choices=["st", "hash"])
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()

    chunks = chunk_document(args.doc)
    collection = build_index(chunks, get_embedder(args.embedder))
    items = load_checklist(args.checklist)
    key = yaml.safe_load(open(args.key, encoding="utf-8"))["items"]
    print(f"{len(chunks)} chunks from {args.doc}, embedder={args.embedder}, k={args.k}\n")

    hits, total = 0, 0
    for item in items:
        expected = key[item["id"]]
        passages = retrieve(collection, item, k=args.k)
        match = EVIDENCE.search(expected["evidence"] or "")
        if match:
            number, page = match.group(1), int(match.group(2))
            rank = next((i + 1 for i, p in enumerate(passages) if is_hit(p, number, page)), None)
            total += 1
            hits += rank is not None
            status = f"hit at rank {rank}" if rank else "MISS"
            print(f"{item['id']} {expected['result']:<12} expected section {number}, page {page}: {status}")
        else:
            top = passages[0]
            print(f"{item['id']} {expected['result']:<12} no evidence expected; top passage is "
                  f"'{top['section']}' (page {top['page']}, distance {top['distance']})")
    print(f"\nEvidence found in top {args.k}: {hits} of {total} items that have evidence")


if __name__ == "__main__":
    main()