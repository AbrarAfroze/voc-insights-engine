"""Out-of-sample validation: settings were chosen on seed 5; report ARI on unseen seeds."""
import json
from sklearn.metrics import adjusted_rand_score
from voc.generate_data import generate
from voc.pipeline import discover
res = {}
for seed in (101, 202, 303):
    df = generate(600, seed); d, k = discover(df); m = (d.true_theme != "noise") & (d.cluster >= 0)
    res[seed] = {"k": int(k), "ari": round(adjusted_rand_score(d.true_theme[m], d.cluster[m]), 3),
                 "noise_filtered": round(float(((d.true_theme == "noise") & (d.cluster < 0)).sum() / (d.true_theme == "noise").sum()), 3)}
    print(seed, res[seed])
json.dump(res, open("outputs/validation.json", "w"), indent=2)
