"""Embed chunks and store them in Chroma.

- The embedding model (bge-small) runs locally through Sentence Transformers:
  it is free, and the document text does not leave the machine at this step.
- Each chunk is embedded together with its section heading
  (e.g. "3.1 Data quality" + the text), so a passage keeps its context.
- Chroma compares vectors with cosine distance: smaller distance = closer meaning.
- The index lives in memory (EphemeralClient) and is rebuilt for each document.
"""
import chromadb
from chromadb.utils import embedding_functions

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


def get_embedder():
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)


def build_index(chunks, embedder, collection_name="doc"):
    client = chromadb.EphemeralClient()
    collection = client.create_collection(
        name=collection_name, embedding_function=embedder, metadata={"hnsw:space": "cosine"}
    )
    collection.add(
        ids=[f"{c.doc_id}-{i}" for i, c in enumerate(chunks)],
        documents=[f"{c.section}\n{c.text}" if c.section else c.text for c in chunks],
        metadatas=[{"doc_id": c.doc_id, "page": c.page, "section": c.section, "raw": c.text}
                   for c in chunks],
    )
    return collection
