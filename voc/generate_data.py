"""Synthetic NPS survey responses with hidden ground-truth themes (for measuring clustering quality).

Each theme is built from several phrasing *fragments* combined randomly, so comments about the
same theme share meaning but not exact wording - closer to real survey verbatims.
"""
import numpy as np, pandas as pd

THEMES = {
 "reporting_limits": {"nps": (3, 7), "frags": [
   ["The reporting", "Reports", "Custom reports", "The analytics section", "Dashboards"],
   ["are too basic", "lack flexibility", "can't be customised enough", "don't let us slice by region", "are very limited"],
   ["so we export everything to Excel", "we still build decks by hand", "and leadership wants more detail", "compared to what we had before", ""]]},
 "support_speed": {"nps": (0, 5), "frags": [
   ["Support", "Your support team", "Getting help", "Ticket responses", "The helpdesk"],
   ["takes days to reply", "is slow to respond", "keeps us waiting", "needs too many follow-ups", "escalations take forever"],
   ["when something is urgent", "even for critical issues", "and we lose time", "which hurts our operations", ""]]},
 "pricing": {"nps": (2, 7), "frags": [
   ["The price", "Pricing", "The cost per seat", "The renewal increase", "Licensing"],
   ["is too high", "went up too much", "is hard to justify", "is expensive for a team our size", "doesn't match the value"],
   ["for what we actually use", "compared to alternatives", "given our budget", "this year", ""]]},
 "onboarding": {"nps": (3, 7), "frags": [
   ["Onboarding", "Implementation", "Getting set up", "The rollout", "Training new users"],
   ["was confusing", "took much longer than promised", "needed more hand-holding", "was poorly documented", "was painful"],
   ["for our team", "and we nearly gave up", "especially the data migration", "with too few training materials", ""]]},
 "mobile_bugs": {"nps": (1, 6), "frags": [
   ["The mobile app", "The app on Android", "The iOS app", "Mobile", "The app"],
   ["crashes often", "is buggy", "freezes when uploading", "logs us out randomly", "is slow and unstable"],
   ["for our field staff", "out on site", "after the last update", "on older phones", ""]]},
 "integrations": {"nps": (4, 8), "frags": [
   ["We need", "Please add", "Missing", "We'd love", "Still waiting for"],
   ["a Salesforce integration that actually syncs", "native SAP connectivity", "better API coverage", "a working HubSpot sync", "more integrations with our tools"],
   ["to avoid double entry", "so data stays in sync", "for our finance team", "it's a gap", ""]]},
 "ease_of_use": {"nps": (9, 10), "frags": [
   ["Really easy to use", "Very intuitive", "Simple and clean interface", "Our team picked it up quickly", "Super user friendly"],
   ["and it saves us hours every week", "and adoption was quick", "with almost no training", "and everyone likes it", ""],
   ["great product", "keep it up", "", "love it", ""]]},
 "great_csm": {"nps": (9, 10), "frags": [
   ["Our customer success manager", "Our account manager", "The CSM", "Our success team", "Our rep"],
   ["is fantastic", "is proactive and responsive", "really understands our business", "goes above and beyond", "is always available"],
   ["and drives real value", "thank you", "best partner we have", "", ""]]},
}
WEIGHTS = [0.15, 0.15, 0.12, 0.1, 0.1, 0.12, 0.14, 0.12]

NOISE = ["n/a", "no comment", "fine", "ok", "good", "nothing to add", "its ok i guess", "-", "decent overall", "all good thanks"]
FILLER = ["Overall", "Honestly", "To be fair", "In general", "As a team", "Generally"]
CONNECT = [" but ", ". Also ", ", however ", " and "]

def _typos(text, rng, rate=0.02):
    out = []
    for ch in text:
        r = rng.random()
        if ch.isalpha() and r < rate / 2: continue                       # dropped letter
        out.append(ch + (ch if ch.isalpha() and r > 1 - rate / 2 else "")) # doubled letter
    return "".join(out)

def _sentence(theme, rng):
    return " ".join(str(rng.choice(f)) for f in THEMES[theme]["frags"]).strip().replace("  ", " ")

def generate(n=600, seed=5):
    """Realistic mix: 72% single-theme, 18% two-theme (primary theme = first), 10% noise."""
    rng = np.random.default_rng(seed); rows = []; names = list(THEMES)
    for i in range(n):
        r = rng.random(); seg = rng.choice(["Enterprise", "Mid-Market", "SMB"], p=[0.25, 0.35, 0.4])
        arr = round({"Enterprise": 250_000, "Mid-Market": 60_000, "SMB": 12_000}[seg] * rng.uniform(0.5, 1.5), -2)
        if r < 0.10:
            rows.append({"response_id": f"R{i:04d}", "segment": seg, "arr_usd": arr, "nps_score": int(rng.integers(5, 9)),
                         "comment": str(rng.choice(NOISE)), "true_theme": "noise"}); continue
        t = rng.choice(names, p=WEIGHTS); text = _sentence(t, rng)
        if rng.random() < 0.3: text = f"{rng.choice(FILLER)}, {text[0].lower()}{text[1:]}"
        if r > 0.82:
            t2 = rng.choice([x for x in names if x != t]); s2 = _sentence(t2, rng)
            text = text + str(rng.choice(CONNECT)) + s2[0].lower() + s2[1:]
        text = _typos(text, rng) + str(rng.choice([".", "!", "", "."]))
        lo, hi = THEMES[t]["nps"]
        rows.append({"response_id": f"R{i:04d}", "segment": seg, "arr_usd": arr,
                     "nps_score": int(rng.integers(lo, hi + 1)), "comment": text, "true_theme": t})
    return pd.DataFrame(rows)

def _old_generate(n=600, seed=5):
    rng = np.random.default_rng(seed); rows = []
    names = list(THEMES)
    for i in range(n):
        t = rng.choice(names, p=WEIGHTS); spec = THEMES[t]
        text = " ".join(rng.choice(f) for f in spec["frags"]).strip()
        text = text.replace("  ", " ") + rng.choice([".", "!", "", "."])
        seg = rng.choice(["Enterprise", "Mid-Market", "SMB"], p=[0.25, 0.35, 0.4])
        arr = {"Enterprise": 250_000, "Mid-Market": 60_000, "SMB": 12_000}[seg] * rng.uniform(0.5, 1.5)
        rows.append({"response_id": f"R{i:04d}", "segment": seg, "arr_usd": round(arr, -2),
                     "nps_score": int(rng.integers(spec["nps"][0], spec["nps"][1] + 1)), "comment": text, "true_theme": t})
    return pd.DataFrame(rows)

if __name__ == "__main__":
    df = generate(); df.to_csv("data/nps_responses.csv", index=False); print(df.true_theme.value_counts().to_string())
