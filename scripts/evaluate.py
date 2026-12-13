"""Score saved findings against the answer key and with RAGAS, and log the run to MLflow.

Reads results/<doc>_findings.json (made by run_modelrisk_check.py) and the answer key.
The pipeline is not re-run, so the answer-key scoring costs nothing.

1. Answer key (free):
   - accuracy:   share of items where the tool's result matches the key
   - gap recall: of the items the key marks as gaps (partly_met / not_found),
                 the share the tool also flagged. Missing a gap is the costly error.
2. RAGAS (uses API credits; Claude is the RAGAS judge; set RUN_RAGAS = False to skip):
   - faithfulness:      is the judge's reason supported by the retrieved passages? (generation)
   - context precision: were the relevant passages ranked near the top? (retrieval)
   Only items whose key names evidence are scored, since the others have nothing to retrieve.
3. MLflow: logs the settings (judge model, embedding model, top_k) as params and the scores
   as metrics, so runs with different settings can be compared side by side.

Run from the repo root:
    python scripts/evaluate.py
"""
import json
import os
import warnings
from pathlib import Path

import mlflow
import yaml

FINDINGS_PATH = Path("results/TD-001_findings.json")
KEY_PATH = Path("answer_key/TD-001.yaml")
EVAL_PATH = Path("results/TD-001_eval.json")
RUN_RAGAS = True
RAGAS_MODEL = os.environ.get("RAGAS_MODEL", "claude-haiku-5-5")
EXPERIMENT_NAME = "model-risk-gap-checker"
GAPS = {"partly_met", "not_found"}

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))


def score_against_key(findings, key):
    print("\n===== Answer Key =====")
    rows = [(f["id"], key[f["id"]]["result"], f["result"]) for f in findings]
    for item_id, expected, got in rows:
        print(f"  {'OK  ' if expected == got else 'DIFF'} {item_id}  key={expected:<14} tool={got}")
    gaps = [r for r in rows if r[1] in GAPS]
    accuracy = round(sum(expected == got for _, expected, got in rows) / len(rows), 4)
    gap_recall = round(sum(got in GAPS for _, _, got in gaps) / len(gaps), 4)
    print(f"\n  Accuracy:    {accuracy}")
    print(f"  Gap recall:  {gap_recall}")
    return {"accuracy": accuracy, "gap_recall": gap_recall}


def claude_finished(response):
    """RAGAS only recognises OpenAI-style 'stop'; Claude ends a normal answer with 'end_turn'.
    Treat any answer as finished unless it was cut off by the token limit."""
    for gen in response.generations[0]:
        meta = gen.message.response_metadata if hasattr(gen, "message") else (gen.generation_info or {})
        if meta.get("stop_reason") == "max_tokens":
            return False
    return True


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
    llm = LangchainLLMWrapper(ChatAnthropic(model=RAGAS_MODEL, max_tokens=2048), bypass_temperature=True,
                              is_finished_parser=claude_finished)
    result = evaluate(EvaluationDataset(samples=samples),
                      metrics=[Faithfulness(), LLMContextPrecisionWithReference()], llm=llm)
    means = result.to_pandas().mean(numeric_only=True)
    scores = {name: round(float(value), 4) for name, value in means.items()}
    print(f"\n===== RAGAS ({RAGAS_MODEL}) =====")
    for name, value in scores.items():
        print(f"  {name}: {value}")
    return scores


def log_to_mlflow(run_info, scores):
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name="evaluation"):
        mlflow.log_param("doc", run_info["doc"])
        mlflow.log_param("judge_model", run_info["judge_model"])
        mlflow.log_param("embedding_model", run_info["embedding_model"])
        mlflow.log_param("top_k", run_info["top_k"])
        mlflow.log_metrics(scores)
        mlflow.log_artifact(str(FINDINGS_PATH))
        mlflow.log_artifact(str(EVAL_PATH))


if __name__ == "__main__":
    run_info = json.loads(FINDINGS_PATH.read_text(encoding="utf-8"))
    findings = run_info["findings"]
    key = yaml.safe_load(KEY_PATH.read_text(encoding="utf-8"))["items"]

    scores = score_against_key(findings, key)
    if RUN_RAGAS:
        scores.update(score_with_ragas(findings, key))

    EVAL_PATH.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    log_to_mlflow(run_info, scores)
    print(f"\nSaved {EVAL_PATH} and logged to MLflow experiment '{EXPERIMENT_NAME}'")
