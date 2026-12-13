# Model Risk Documentation Gap-Checker

A retrieval-augmented generation (RAG) tool that reads a model development or validation document and checks it against a checklist drawn from the public interagency guidance on model risk management (SR 26-2 / OCC Bulletin 2026-13 / FDIC FIL-15-2026, April 17, 2026). For each checklist item it reports whether the document covers it, partly covers it, or misses it, and points to the passage, section and page it relied on.

> **Status:** pipeline, API, evaluation and CI are built. Results on the test document are recorded below after each evaluation run.

## How it works

1. **Ingest:** loads a model document (PDF, Markdown or text) and splits it into passages. Each passage keeps its page and section heading.
2. **Index:** embeds each passage locally with bge-small (Sentence Transformers) and stores it in an in-memory Chroma index.
3. **Retrieve:** for each checklist item, finds the top 4 passages using the item's title, requirement and evidence hints.
4. **Judge:** Claude reads the item and the numbered passages and returns **met**, **partly met**, **not found** or **not applicable**, with a reason, the passages used and a quote.
5. **Report:** each finding shows its section, page and quote. The code checks that the quote really appears in a cited passage; if not, the finding is flagged for a human.

## Design choices

- **Local embeddings:** bge-small runs on the machine, so it is free and document text only leaves the machine for the judging step.
- **Structured output:** Claude answers through a forced tool call, so every result is valid JSON with a fixed set of values.
- **Grounded citations:** Claude cites passage numbers only; the code looks up section and page, so page numbers cannot be invented.
- **One index per request:** in the API, each upload gets its own Chroma collection, deleted afterwards, so concurrent users never mix passages.
- **Paid step runs once:** the checker saves its findings to JSON, and evaluation reads that file, so scoring can be repeated without new Claude calls.

## Checklist

`checklist/SR26-2-Checklist.yaml` has 13 items, for example purpose and intended use, data quality review, out-of-sample and out-of-time testing, outcomes analysis, ongoing monitoring plan, effective challenge and materiality tier. Each item lists the guidance section it comes from. The wording is paraphrased from the public guidance.

## Stack

| Part | Tool |
|---|---|
| Document processing | PyPDF, LangChain text splitters |
| Embeddings | Sentence Transformers (BAAI/bge-small-en-v1.5) |
| Vector store | Chroma |
| LLM judge | Claude API |
| Evaluation | Answer key, RAGAS (Claude as judge) |
| Experiment tracking | MLflow |
| Serving | FastAPI, Docker |
| CI | GitHub Actions |

## Structure

```
repo/
├── README.md
├── requirements.txt
├── Dockerfile
├── .github/workflows/ci.yaml
├── checklist/
│   └── SR26-2-Checklist.yaml
├── test_docs/
│   └── TD-001.md                 # fictional credit scorecard document
├── answer_key/
│   └── TD-001.yaml               # expected result for each item, written before any run
├── gapchecker/
│   ├── ingest.py                 # load pages, chunk with page + section
│   ├── index.py                  # embed into Chroma (bge-small)
│   ├── retrieve.py               # load checklist, top-k query per item
│   ├── judge.py                  # Claude judgment with structured output and quote check
│   └── api.py                    # FastAPI service: /health, /check
└── scripts/
    ├── check_retrieval.py        # retrieval hit rate vs answer key (free)
    ├── run_modelrisk_check.py    # run the checker, save findings
    └── evaluate.py               # answer key + RAGAS scores, logged to MLflow
```

## How to run

```bash
pip install -r requirements.txt
```

Create a `.env` file (never committed) with `ANTHROPIC_API_KEY=sk-ant-...`, or set it in your shell.

```bash
python scripts/check_retrieval.py          # free: does retrieval find the right passages?
python scripts/run_modelrisk_check.py      # runs the checker on TD-001, saves results/TD-001_findings.json
python scripts/evaluate.py                 # scores the findings, logs to MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db   # compare runs
```

API:

```bash
uvicorn gapchecker.api:app --reload        # then open http://127.0.0.1:8000/docs
```

Docker:

```bash
docker build -t gapchecker .
docker run -p 8000:8000 --env-file .env gapchecker
```

## How it is evaluated

The fictional test document was written with a fixed answer key (which items it meets, partly meets or misses) before the tool was run. It includes a deliberate trap: the word "monitoring" appears only in a sentence about IT access control, not model performance monitoring.

- **Accuracy:** share of items where the tool's result matches the key.
- **Gap recall:** of the items the key marks as gaps, the share the tool also flagged. Missing a gap is the costly error for a gap-checker, so this is the headline metric.
- **Retrieval hit rate:** whether the expected section and page appear in the top 4 passages.
- **RAGAS:** faithfulness (is the reason supported by the passages?) and context precision (were the relevant passages ranked near the top?).

Every evaluation run is logged to MLflow with its settings (judge model, embedding model, top-k), so changes can be compared side by side.

**CI:** on every push, GitHub Actions runs a lint check and the retrieval check, which fails the build if the hit rate drops below 0.7. The full gap check and evaluation, which use API credits, run only on manual trigger.

### Results (TD-001)

| Metric | Value |
|---|---|
| Accuracy | 0.85 (11 of 13 items match the answer key) |
| Gap recall | 0.83 (5 of 6 real gaps flagged) |
| Retrieval hit rate | 0.78 (7 of 9 expected passages in the top 4) |
| RAGAS faithfulness | 0.76 |
| RAGAS context precision | 0.78 |

Judge: Claude Sonnet; RAGAS judge: Claude Haiku; embeddings: bge-small; top-k: 4.

Faithfulness reads lower than it really is for a gap-checker: reasons such as "no benchmark or challenger model" describe something missing, which no passage can support.

## Limitations

- This is a checklist drawn from public guidance. It is not a regulator's test and does not replace a model validator.
- SR 26-2 is non-enforceable guidance, most relevant to banking organizations with over $30 billion in total assets.
- Generative and agentic AI models are outside the scope of that guidance, so the tool is meant for documents about traditional models such as a credit-risk model.
- An LLM judge can be wrong. Every finding links to its source passage, and quotes that cannot be found in the passage are flagged for human review.
- Evaluation uses one test document so far; more fictional documents would make the scores more reliable.
- Only fictional documents are used. No real or confidential bank documents belong in this repository.
