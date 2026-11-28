"""End-to-end: discover themes -> impact table -> markdown report + chart."""
import argparse
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from voc.impact import nps, report_md, theme_table
from voc.naming import apply_names, name_themes
from voc.pipeline import discover, load

ap = argparse.ArgumentParser(); ap.add_argument("--input", default="data/nps_responses.csv"); ap.add_argument("--k", type=int)
a = ap.parse_args()
df = load(a.input); d, k = discover(df, k=a.k); d = apply_names(d, name_themes(d)); t = theme_table(d)
d.drop(columns=[c for c in ["true_theme"] if c in d]).to_csv("outputs/responses_with_themes.csv", index=False)
t.to_csv("outputs/theme_summary.csv", index=False)
open("outputs/voc_report.md", "w").write(report_md(d, t, nps(df.nps_score)))

pains = t[t.type == "Pain point"].head(8).iloc[::-1]; strengths = t[t.type == "Strength"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
ax[0].barh(pains.theme, pains.detractor_arr_usd / 1e6, color="#d64545")
ax[0].set_title("Pain points by detractor ARR affected ($M)"); ax[0].tick_params(axis="y", labelsize=9)
allt = t.sort_values("theme_nps")
ax[1].barh(allt.theme, allt.theme_nps, color=["#3a9d5d" if v >= 30 else "#d64545" for v in allt.theme_nps])
ax[1].axvline(0, color="#999", lw=0.8); ax[1].set_title("NPS by theme"); ax[1].tick_params(axis="y", labelsize=8)
for x in ax: x.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("outputs/voc_overview.png", dpi=150)
print(f"{len(t)} themes found (k={k}); report -> outputs/voc_report.md")
print(t[["theme", "type", "mentions", "theme_nps", "detractor_arr_usd", "impact_score"]].to_string(index=False))
