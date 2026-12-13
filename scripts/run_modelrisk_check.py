"""Run the gap-checker on one document and save the findings.

Steps: chunk the document -> embed into Chroma -> for each checklist item,
retrieve the top-k passages -> Claude judges met / partly_met / not_found / not_applicable.

Prints a short report and saves results/<doc>_findings.json, which holds each finding
and the passages it was based on. evaluate.py reads that file, so the paid step
(Claude calls) runs once and scoring can be repeated for free.

Run from the repo root (change DOC_PATH to check another document):
    python scripts/run_modelrisk_check.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gapchecker.index import EMBEDDING_MODEL, build_index, get_embedder  # noqa: E402
from gapchecker.ingest import chunk_document  # noqa: E402
from gapchecker.judge import JUDGE_MODEL, get_client, judge_item  # noqa: E402
from gapchecker.retrieve import TOP_K, load_checklist, retrieve  # noqa: E402

DOC_PATH = Path("test_docs/TD-001.md")
CHECKLIST_PATH = Path("checklist/SR26-2-Checklist.yaml")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_check(doc_path):
    collection = build_index(chunk_document(doc_path), get_embedder())
    client = get_client()
    print(f"\n===== Gap Check: {doc_path} =====")

    findings = []
    for item in load_checklist(CHECKLIST_PATH):
        passages = retrieve(collection, item)
        finding = judge_item(client, item, passages)
        finding["passages"] = passages  # kept for evaluate.py (RAGAS needs them)
        findings.append(finding)

        where = ", ".join(f"{e['section']} (p.{e['page']})" for e in finding["evidence"]) or "-"
        print(f"\n{finding['id']} {finding['title']}: {finding['result'].upper()}")
        print(f"    {finding['reason']}")
        print(f"    evidence: {where}")
        if finding["quote"]:
            check = "" if finding["quote_verified"] else "  [quote not found in passage: check by hand]"
            print(f"    quote: \"{finding['quote']}\"{check}")
    return findings


if __name__ == "__main__":
    findings = run_check(DOC_PATH)
    report = {"doc": str(DOC_PATH), "judge_model": JUDGE_MODEL, "embedding_model": EMBEDDING_MODEL,
              "top_k": TOP_K, "findings": findings}
    out_file = RESULTS_DIR / f"{DOC_PATH.stem}_findings.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_file}")
