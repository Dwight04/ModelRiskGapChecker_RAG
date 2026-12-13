"""Score the gap-checker on a test document: answer key first, RAGAS optional.

What it does:
  1. Runs the full pipeline on one document: chunk -> index -> retrieve top-k -> Claude judge,
     once per checklist item.
  2. Scores the findings against the answer key (free, plain code):
       - accuracy: share of items where the result matches the key
       - gap recall: of the items the key says are gaps (partly_met or not_found),
         the share the tool also flagged as a gap. For a gap-checker, missing a gap
         is worse than a false alarm, so this is the number to watch.
       - evidence match: whether a passage the judge cited is the section/page in the key
  3. With --ragas, also scores with RAGAS, using Claude as the RAGAS judge
     (langchain-anthropic, the same API credits). Only items whose key has evidence are sent:
       - faithfulness: is the judge's reason supported by the retrieved passages?
       - context precision (with reference): were the relevant passages ranked near the top?
  4. Prints a summary and writes everything to results/<doc>_eval.json.

Run from the repo root:
    python scripts/evaluate.py --doc test_docs/TD-001.md --key answer_key/TD-001.yaml
    python scripts/evaluate.py --doc test_docs/TD-001.md --key answer_key/TD-001.yaml --ragas

Needs ANTHROPIC_API_KEY. RAGAS judge model: RAGAS_MODEL env var (default Haiku, cheaper).
"""
import argparse
import json
import os
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gapchecker.index import build_index, get_embedder  # noqa: E402
from gapchecker.ingest import chunk_document  # noqa: E402
from gapchecker.judge import DEFAULT_MODEL, get_client, judge_item  # noqa: E402
from gapchecker.retrieve import load_checklist, retrieve  # noqa: E402

EVIDENCE = re.compile(r"Section ([\d.]+), page (\d+)")
GAPS = {"partly_met", "not_found"}
RAGAS_MODEL = os.environ.get("RAGAS_MODEL", "claude-haiku-5-5")


def run_pipeline(doc, checklist, embedder, k, model):
    chunks = chunk_document(doc)
    collection = build_index(chunks, get_embedder(embedder))
    client = get_client()
    rows = []
    for item in load_checklist(checklist):
        passages = retrieve(collection, item, k=k)
        finding = judge_item(client, item, passages, model=model)
        rows.append({"item": item, "passages": passages, "finding": finding})
    return rows


def evidence_match(finding, expected):
    """True/False if the key names a section and page, None if the key expects no evidence."""
    match = EVIDENCE.search(expected.get("evidence") or "")
    if not match:
        return None
    number, page = match.group(1), int(match.group(2))
    return any(
        e["page"] == page and re.match(rf"{re.escape(number)}\b", e["section"] or "")
        for e in finding["evidence"]
    )


def score_against_key(rows, key):
    per_item, confusion = [], Counter()
    for row in rows:
        item_id = row["item"]["id"]
        expected, finding = key[item_id], row["finding"]
        confusion[(expected["result"], finding["result"])] += 1
        per_item.append({
            "id": item_id,
            "expected": expected["result"],
            "predicted": finding["result"],
            "correct": expected["result"] == finding["result"],
            "evidence_match": evidence_match(finding, expected),
            "quote_verified": finding["quote_verified"],
            "reason": finding["reason"],
        })

    key_gaps = [r for r in per_item if r["expected"] in GAPS]
    with_evidence = [r for r in per_item if r["evidence_match"] is not None]
    summary = {
        "accuracy": sum(r["correct"] for r in per_item) / len(per_item),
        "gap_recall": (sum(r["predicted"] in GAPS for r in key_gaps) / len(key_gaps)) if key_gaps else None,
        "evidence_match": (sum(r["evidence_match"] for r in with_evidence) / len(with_evidence))
        if with_evidence else None,
        "confusion": {f"{e} -> {p}": n for (e, p), n in sorted(confusion.items())},
    }
    return per_item, summary


def score_with_ragas(rows, key, model=RAGAS_MODEL):
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    from langchain_anthropic import ChatAnthropic
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference

    samples, ids = [], []
    for row in rows:
        item, finding = row["item"], row["finding"]
        expected = key[item["id"]]
        if not expected.get("evidence"):
            continue  # nothing relevant to retrieve, so these metrics have nothing to score
        requirement = " ".join(item["requirement"].split())
        samples.append(SingleTurnSample(
            user_input=f"Does the document meet this requirement? {item['title']}: {requirement}",
            retrieved_contexts=[p["text"] for p in row["passages"]],
            response=f"{finding['result']}. {finding['reason']}",
            reference=f"{expected['result']}. {expected['note']}",
        ))
        ids.append(item["id"])

    llm = LangchainLLMWrapper(ChatAnthropic(model=model, temperature=0, max_tokens=2048))
    metrics = [Faithfulness(), LLMContextPrecisionWithReference()]
    result = evaluate(EvaluationDataset(samples=samples), metrics=metrics, llm=llm, show_progress=False)

    table = result.to_pandas()
    names = [m.name for m in metrics]
    per_item = {item_id: {n: _round(table.iloc[i][n]) for n in names} for i, item_id in enumerate(ids)}
    means = {n: _round(table[n].mean()) for n in names}
    return per_item, means


def _round(value):
    return None if value != value else round(float(value), 3)  # NaN -> None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--checklist", default="checklist/SR26-2-Checklist.yaml")
    parser.add_argument("--embedder", default="st", choices=["st", "hash"])
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Claude model for the gap judge")
    parser.add_argument("--ragas", action="store_true", help="also score with RAGAS (extra API calls)")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    key = yaml.safe_load(open(args.key, encoding="utf-8"))["items"]
    rows = run_pipeline(args.doc, args.checklist, args.embedder, args.k, args.model)
    per_item, summary = score_against_key(rows, key)

    print(f"{args.doc}  judge={args.model}  embedder={args.embedder}  k={args.k}\n")
    for r in per_item:
        mark = "OK  " if r["correct"] else "DIFF"
        evidence = {True: "evidence ok", False: "evidence wrong", None: ""}[r["evidence_match"]]
        flag = "" if r["quote_verified"] or r["predicted"] == "not_found" else "  quote not verified"
        print(f"{mark} {r['id']}  key={r['expected']:<14} tool={r['predicted']:<14} {evidence}{flag}")

    pct = lambda v: "n/a" if v is None else f"{v:.0%}"  # noqa: E731
    print(f"\nAccuracy: {pct(summary['accuracy'])}   Gap recall: {pct(summary['gap_recall'])}   "
          f"Evidence match: {pct(summary['evidence_match'])}")

    report = {"doc": args.doc, "judge_model": args.model, "embedder": args.embedder, "k": args.k,
              "answer_key": summary, "items": per_item}

    if args.ragas:
        ragas_items, ragas_means = score_with_ragas(rows, key)
        print(f"RAGAS (judge {RAGAS_MODEL}): " + "   ".join(f"{n}: {v}" for n, v in ragas_means.items()))
        report["ragas"] = {"judge_model": RAGAS_MODEL, "means": ragas_means, "items": ragas_items}

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"{Path(args.doc).stem}_eval.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_file}")


if __name__ == "__main__":
    main()
