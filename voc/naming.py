"""Optional: Claude turns c-TF-IDF keywords + sample quotes into a short business-friendly theme name."""
import os

TOOL = {"name": "name_theme", "description": "Name a customer feedback theme",
        "input_schema": {"type": "object", "properties": {
            "name": {"type": "string", "description": "2-5 word theme name, e.g. 'Slow support response'"},
            "sentiment": {"type": "string", "enum": ["positive", "negative", "mixed"]}}, "required": ["name", "sentiment"]}}


def name_themes(d, client=None, model=None, n_quotes=6):
    if client is None:
        if not os.getenv("ANTHROPIC_API_KEY"): return {}
        import anthropic; client = anthropic.Anthropic()
    names = {}
    for c, g in d[d.cluster >= 0].groupby("cluster"):
        quotes = "\n".join(f"- {q}" for q in g.comment.sample(min(n_quotes, len(g)), random_state=0))
        try:
            msg = client.messages.create(model=model or os.getenv("CLAUDE_MODEL", "claude-haiku-4-5"), max_tokens=100, temperature=0,
                tools=[TOOL], tool_choice={"type": "tool", "name": "name_theme"},
                messages=[{"role": "user", "content": f"Keywords: {g.theme_keywords.iloc[0]}\nSample comments:\n{quotes}"}])
            names[c] = next(b for b in msg.content if b.type == "tool_use").input["name"]
        except Exception:
            pass                                    # keep keyword label on any failure
    return names


def apply_names(d, names):
    if names:
        d["theme_keywords"] = [names.get(c, k) for c, k in zip(d.cluster, d.theme_keywords)]
    return d
