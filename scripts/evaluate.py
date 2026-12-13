"""Score saved findings against the answer key, and optionally with RAGAS.

Reads results/<doc>_findings.json (made by run_modelrisk_check.py) and the answer key.
No pipeline is re-run, so the answer-key scoring costs nothing.

1. Answer key (free):
   - accuracy:   share of items where the tool's result matches the key
   - gap recall: of the items the key marks as gaps (partly_met / not_found),
                 the share the tool also flagged. Missing a gap is the costly error.
2. RAGAS (--ragas, uses API credits; Claude is the RAGAS judge):
   - faithfulness:      is the judge's reason supported by the retrieved passages? (generation)
   - context precision: were the relevant passages ranked near the top? (retrieval)
   Only items whose key names evidence are scored, since the others have nothing to retrieve.

Saves results/<doc>_eval.json.

Run from the repo root:
    python scripts/evaluate.py --findings results/TD-001_findings.json --key answer_key/TD-001.yaml
    python scripts/evaluate.py --findings results/TD-001_findings.json --key answer_key/TD-001.yaml --ragas
"""
import argparse
import json
import os
import warnings
from pathlib import Path

import yaml

GAPS = {"partly_met", "not_found"}
RAGAS_MODEL = os.environ.get("RAGAS_MODEL", "claude-haiku-5-5")


def score_against_key(findings, key):
    rows = [(f["id"], key[f["id"]]["result"], f["result"]) for f in findings]
    gaps = [r for r in rows if r[1] in GAPS]
    accuracy = sum(exp == got for _, exp, got in rows) / len(rows)
    gap_recall = sum(got in GAPS for _, _, got in gaps) / len(gaps) if gaps else None
    for item_id, exp, got in rows:
        print(f"{'OK  ' if exp == got else 'DIFF'} {item_id}  key={exp:<14} tool={got}")
    return {"accuracy": round(accuracy, 3), "gap_recall": gap_recall and round(gap_recall, 3)}


def score_with_ragas(findings, key):
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    from langchain_anthropic import ChatAnthropic
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference

    samples = [
        SingleTurnSample(
            user_input=f"Does the document cover: {f['title']}?",
            retrieved_contexts=[p["text"] for p in f["passages"]],
            response=f"{f['result']}. {f['reason']}",
            reference=f"{key[f['id']]['result']}. {key[f['id']]['note']}",
        )
        for f in findings if key[f["id"]].get("evidence")
    ]
    llm = LangchainLLMWrapper(ChatAnthropic(model=RAGAS_MODEL, temperature=0, max_tokens=2048))
    result = evaluate(EvaluationDataset(samples=samples),
                      metrics=[Faithfulness(), LLMContextPrecisionWithReference()], llm=llm)
    means = result.to_pandas().mean(numeric_only=True)
    return {name: round(float(value), 3) for name, value in means.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--findings", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--ragas", action="store_true")
    args = parser.parse_args()

    findings = json.load(open(args.findings, encoding="utf-8"))["findings"]
    key = yaml.safe_load(open(args.key, encoding="utf-8"))["items"]

    report = {"answer_key": score_against_key(findings, key)}
    print(f"\nAccuracy: {report['answer_key']['accuracy']}   Gap recall: {report['answer_key']['gap_recall']}")

    if args.ragas:
        report["ragas"] = score_with_ragas(findings, key)
        print(f"RAGAS ({RAGAS_MODEL}): {report['ragas']}")

    out_file = Path(args.findings).with_name(Path(args.findings).name.replace("_findings", "_eval"))
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
