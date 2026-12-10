"""Embed chunks and store them in Chroma."""
import chromadb
from chromadb.utils import embedding_functions

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class HashEmbedder(chromadb.EmbeddingFunction):
    """Word-hashing stand-in used only to test the plumbing without downloading a model.
    It matches shared words, not meaning, so do not judge retrieval quality with it."""

    def __init__(self):
        from sklearn.feature_extraction.text import HashingVectorizer
        self._vec = HashingVectorizer(n_features=2048, alternate_sign=False, norm="l2",
                                      ngram_range=(1, 2), stop_words="english")

    def __call__(self, input):
        return self._vec.transform(list(input)).toarray().tolist()

    @staticmethod
    def name():
        return "hash-embedder"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return HashEmbedder()


def get_embedder(kind="st", model=DEFAULT_MODEL):
    if kind == "st":
        return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model)
    if kind == "hash":
        return HashEmbedder()
    raise ValueError(f"unknown embedder: {kind}")


def build_index(chunks, embedder, collection_name="doc"):
    client = chromadb.EphemeralClient()
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(
        name=collection_name, embedding_function=embedder, metadata={"hnsw:space": "cosine"}
    )
    collection.add(
        ids=[f"{c.doc_id}-{i}" for i, c in enumerate(chunks)],
        # the section heading is embedded with the text so each passage carries its context
        documents=[f"{c.section}\n{c.text}" if c.section else c.text for c in chunks],
        metadatas=[{"doc_id": c.doc_id, "page": c.page, "section": c.section, "raw": c.text}
                   for c in chunks],
    )
    return collection
