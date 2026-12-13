"""Ask Claude to judge one checklist item against the passages retrieval found.

Flow for one item:
  1. Number the retrieved passages [P1]..[Pk], each with its section and page.
  2. Send the requirement and the passages to Claude, forcing a structured answer
     through a tool: result (met | partly_met | not_found | not_applicable),
     a short reason, the passage numbers it relied on and an exact quote.
  3. Map the cited passage numbers back to section/page in code, so the model
     never invents a page number.
  4. Check that the quote really appears in a cited passage (quote_verified).
     A failed check flags the finding for a human instead of trusting it.

Needs: pip install anthropic, and ANTHROPIC_API_KEY set in the environment.
"""
import os

import anthropic

DEFAULT_MODEL = os.environ.get("GAPCHECKER_MODEL", "claude-sonnet-5-5")
RESULTS = ["met", "partly_met", "not_found", "not_applicable"]

SYSTEM = """You review bank model documentation against a model risk checklist.
Judge only from the numbered passages given. Do not use outside knowledge or assume content that is not shown.
- met: the passages cover every part of the requirement.
- partly_met: they cover some parts but not others. Say which part is missing.
- not_found: no passage addresses the requirement. A shared word is not enough
  (for example, monitoring of IT system access is not monitoring of model performance).
- not_applicable: the item's condition does not hold for this model
  (for example, a vendor-model item when the model was built in-house).
Cite the passage numbers you relied on and copy one short, exact quote from them."""

TOOL = {
    "name": "record_judgment",
    "description": "Record the judgment for one checklist item.",
    "input_schema": {
        "type": "object",
        "properties": {
            "result": {"type": "string", "enum": RESULTS},
            "reason": {
                "type": "string",
                "description": "One or two sentences. For partly_met, name what is missing.",
            },
            "passages_used": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Numbers of the passages relied on (1 for P1). Empty for not_found.",
            },
            "quote": {
                "type": "string",
                "description": "Short exact quote from a cited passage. Empty for not_found.",
            },
        },
        "required": ["result", "reason", "passages_used", "quote"],
    },
}


def get_client():
    return anthropic.Anthropic()  # reads ANTHROPIC_API_KEY


def format_passages(passages):
    return "\n\n".join(
        f"[P{i}] Section: {p['section'] or '(none)'} | Page {p['page']}\n{p['text']}"
        for i, p in enumerate(passages, 1)
    )


def build_prompt(item, passages):
    requirement = " ".join(item["requirement"].split())
    condition = "" if item.get("applies", "always") == "always" else f"\nApplies: {item['applies']}"
    return (
        f"Checklist item {item['id']}: {item['title']}\n"
        f"Requirement: {requirement}{condition}\n\n"
        f"Passages:\n{format_passages(passages)}"
    )


def _norm(text):
    return " ".join(text.split()).lower()


def judge_item(client, item, passages, model=DEFAULT_MODEL):
    response = client.messages.create(
        model=model,
        max_tokens=500,
        temperature=0,
        system=SYSTEM,
        tools=[TOOL],
        tool_choice={"type": "tool", "name": "record_judgment"},
        messages=[{"role": "user", "content": build_prompt(item, passages)}],
    )
    raw = next(block.input for block in response.content if block.type == "tool_use")

    # keep only passage numbers that exist, then look up section/page in code
    cited = [passages[n - 1] for n in raw["passages_used"] if 1 <= n <= len(passages)]
    quote = raw["quote"].strip()
    quote_verified = bool(quote) and any(_norm(quote) in _norm(p["text"]) for p in cited)

    return {
        "id": item["id"],
        "title": item["title"],
        "result": raw["result"],
        "reason": raw["reason"],
        "quote": quote,
        "quote_verified": quote_verified,
        "evidence": [{"section": p["section"], "page": p["page"]} for p in cited],
    }
