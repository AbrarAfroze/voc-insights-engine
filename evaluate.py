import sys
from sklearn.metrics import adjusted_rand_score
from voc.pipeline import discover, load
df = load("data/nps_responses.csv")
d, k = discover(df)
m = (d.true_theme != "noise") & (d.cluster >= 0)
noise_caught = ((d.true_theme == "noise") & (d.cluster == -1)).sum() / (d.true_theme == "noise").sum()
false_drop = ((d.true_theme != "noise") & (d.cluster == -1)).sum()
print(f"k={k}  ARI={adjusted_rand_score(d.true_theme[m], d.cluster[m]):.3f}  noise filtered={noise_caught:.0%}  real comments dropped={false_drop}")
for c, g in d[d.cluster >= 0].groupby("cluster"):
    print(f"  C{c:<2} n={len(g):3}  [{g.theme_keywords.iloc[0]}]  dominant={g.true_theme.value_counts().index[0]} ({g.true_theme.value_counts(normalize=True).iloc[0]:.0%})")
