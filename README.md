# Model Risk Documentation Gap-Checker

A retrieval-augmented generation (RAG) tool that reads a model development or validation document and checks it against a checklist drawn from the public interagency guidance on model risk management (SR 26-2, April 2026). For each checklist item it reports whether the document covers it, partly covers it, or misses it, and points to the passage it relied on.

> **Status:** work in progress. The checklist is written. The retrieval pipeline, test documents and evaluation are not built yet.

## What it does

1. Loads a model document (PDF or text) and splits it into passages, keeping the page and section of each passage.
2. For each checklist item, retrieves the passages most likely to address it.
3. Asks an LLM to judge: **met**, **partly met** or **not found**, with a short reason.
4. Returns a report that quotes the supporting passage and its page, so a reviewer can verify each finding quickly.

## Checklist

`checklist/SR26-2-Checklist.yaml` has 13 items, for example purpose and intended use, data quality review, out-of-sample and out-of-time testing, outcomes analysis, ongoing monitoring plan, effective challenge and materiality tier. Each item lists the guidance section it comes from. The wording is paraphrased from the public guidance.

## Planned stack

| Part | Tool |
|---|---|
| Document processing | PyPDF or Docling |
| Orchestration | LangChain |
| Embeddings | Sentence Transformers |
| Vector store | Chroma |
| LLM | Claude API |
| Evaluation | RAGAS and an answer key |
| Serving | FastAPI, Docker |

## Planned structure

repo/
├── README.md
├── requirements.txt
├── checklist/
│   └── SR26-2-Checklist.yaml
├── test_docs/
│   └── TD-001.md
├── answer_key/
│   └── TD-001.yaml
├── gapchecker/
│   ├── ingest.py      # load pages, chunk with page + section
│   ├── index.py       # embed into Chroma (bge-small or hash)
│   └── retrieve.py    # load checklist, top-k query per item
└── scripts/
    └── check_retrieval.py   # retrieval hit rate vs answer key

## How it will be evaluated

Fictional test documents are written with a fixed answer key (which items each one meets, partly meets or misses) before the tool is run on them. The tool is then scored against that key.

## Limitations

- This is a checklist drawn from public guidance. It is not a regulator's test and does not replace a model validator.
- SR 26-2 is non-enforceable guidance, mainly relevant to banks over $30 billion in assets.
- Generative and agentic AI are outside the scope of that guidance, so the tool is meant for documents about traditional models such as a credit-risk model.
- An LLM judge can be wrong. Every finding links to its source passage for human review.
- Only fictional documents are used. No real or confidential bank documents belong in this repository.
