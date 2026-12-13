"""Find the passages most likely to address one checklist item.

- The query is built from the item's title, its requirement and its evidence hints
  (extra terms a document might use, e.g. "holdout" for out-of-sample testing).
- Chroma returns the TOP_K closest passages, each with its page, section and distance.
- TOP_K is a tuning knob: too small can miss the evidence, too large adds noise
  for the judge and costs more tokens.
"""
import yaml

TOP_K = 4


def load_checklist(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["items"]


def query_for(item):
    hints = ", ".join(item.get("evidence_hints", []))
    return f"{item['title']}. {' '.join(item['requirement'].split())} Related terms: {hints}"


def retrieve(collection, item, k=TOP_K):
    result = collection.query(query_texts=[query_for(item)], n_results=k)
    passages = []
    for meta, distance in zip(result["metadatas"][0], result["distances"][0]):
        passages.append({
            "text": meta["raw"],
            "page": meta["page"],
            "section": meta["section"],
            "distance": round(distance, 3),
        })
    return passages
