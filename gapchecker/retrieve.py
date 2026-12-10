"""Find the passages most likely to address one checklist item."""
import yaml


def load_checklist(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["items"]


def query_for(item):
    hints = ", ".join(item.get("evidence_hints", []))
    return f"{item['title']}. {' '.join(item['requirement'].split())} Related terms: {hints}"


def retrieve(collection, item, k=4):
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
