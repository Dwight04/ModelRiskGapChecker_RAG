"""Run the gap-checker on one document and save the findings.

Steps: chunk the document -> embed into Chroma -> for each checklist item,
retrieve the top-k passages -> Claude judges met / partly_met / not_found / not_applicable.

Prints a short report and saves results/<doc>_findings.json, which holds each finding
and the passages it was based on. evaluate.py reads that file, so the paid step
(Claude calls) runs once and scoring can be repeated for free.

Run from the repo root:
    python scripts/run_modelrisk_check.py --doc test_docs/TD-001.md
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gapchecker.index import build_index, get_embedder  # noqa: E402
from gapchecker.ingest import chunk_document  # noqa: E402
from gapchecker.judge import DEFAULT_MODEL, get_client, judge_item  # noqa: E402
from gapchecker.retrieve import load_checklist, retrieve  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc", required=True)
    parser.add_argument("--checklist", default="checklist/SR26-2-Checklist.yaml")
    parser.add_argument("--embedder", default="st", choices=["st", "hash"])
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    collection = build_index(chunk_document(args.doc), get_embedder(args.embedder))
    client = get_client()

    findings = []
    for item in load_checklist(args.checklist):
        passages = retrieve(collection, item, k=args.k)
        finding = judge_item(client, item, passages, model=args.model)
        finding["passages"] = passages  # kept for evaluate.py (RAGAS needs them)
        findings.append(finding)

        where = ", ".join(f"{e['section']} (p.{e['page']})" for e in finding["evidence"]) or "-"
        print(f"{finding['id']} {finding['title']}: {finding['result'].upper()}")
        print(f"    {finding['reason']}")
        print(f"    evidence: {where}")
        if finding["quote"]:
            check = "" if finding["quote_verified"] else "  [quote not found in passage: check by hand]"
            print(f"    quote: \"{finding['quote']}\"{check}")

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"{Path(args.doc).stem}_findings.json"
    report = {"doc": args.doc, "model": args.model, "embedder": args.embedder, "k": args.k,
              "findings": findings}
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_file}")


if __name__ == "__main__":
    main()
