"""Turn clusters into a prioritised, business-weighted insights report."""
import numpy as np
import pandas as pd


def nps(scores):
    s = np.asarray(scores); return round((np.mean(s >= 9) - np.mean(s <= 6)) * 100)


def theme_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total_arr = d.arr_usd.sum()
    for c, g in d[d.cluster >= 0].groupby("cluster"):
        det = g[g.nps_score <= 6]
        rows.append({"cluster": c, "theme": g.theme_keywords.iloc[0], "mentions": len(g), "share": len(g) / len(d),
                     "theme_nps": nps(g.nps_score), "detractor_share": len(det) / len(g),
                     "detractor_arr_usd": det.arr_usd.sum(), "enterprise_mentions": int((g.segment == "Enterprise").sum()),
                     "example_quote": g.loc[g.comment.str.len().sort_values().index[len(g) // 2], "comment"]})
    t = pd.DataFrame(rows)
    t["type"] = np.where(t.theme_nps >= 30, "Strength", "Pain point")
    # Impact = share of detractor ARR affected x how negative the theme is (pain points only)
    t["impact_score"] = np.where(t.type == "Pain point",
                                 (t.detractor_arr_usd / total_arr * 100) * (1 + t.detractor_share), 0).round(2)
    return t.sort_values(["type", "impact_score", "mentions"], ascending=[True, False, False]).reset_index(drop=True)


def report_md(d, t, overall_nps):
    pains, strengths = t[t.type == "Pain point"], t[t.type == "Strength"]
    L = ["# Voice of Customer Report", "",
         f"**{len(d)} responses** · overall NPS **{overall_nps:+d}** · {int((d.cluster >= 0).sum())} substantive comments analysed "
         f"· {int((d.cluster < 0).sum())} low-content responses filtered", "",
         "## Top pain points (ranked by detractor ARR impact)", "",
         "| # | Theme (auto-labelled) | Mentions | Theme NPS | Detractor ARR | Example |", "|---|---|---|---|---|---|"]
    for i, r in enumerate(pains.itertuples(), 1):
        L.append(f"| {i} | {r.theme} | {r.mentions} | {r.theme_nps:+d} | ${r.detractor_arr_usd:,.0f} | \"{r.example_quote}\" |")
    L += ["", "## What customers love", ""] + [f"- **{r.theme}** ({r.mentions} mentions, NPS {r.theme_nps:+d}): \"{r.example_quote}\"" for r in strengths.itertuples()]
    top = pains.head(3)
    L += ["", "## Recommended product & CS actions", ""] + [
        f"{i}. Address **{r.theme}**: affects ${r.detractor_arr_usd:,.0f} of detractor ARR "
        f"({r.enterprise_mentions} Enterprise mentions). Assign an owner and close the loop with detractors."
        for i, r in enumerate(top.itertuples(), 1)]
    return "\n".join(L)
