import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from types import SimpleNamespace
from sklearn.metrics import adjusted_rand_score
from voc.generate_data import generate
from voc.impact import nps, theme_table
from voc.naming import apply_names, name_themes
from voc.pipeline import discover, is_substantive

def test_na_comment_is_not_missing(tmp_path):
    import pandas as pd
    p = tmp_path / "x.csv"; pd.DataFrame({"comment": ["n/a", "fine"]}).to_csv(p, index=False)
    from voc.pipeline import load
    assert load(p).comment.tolist() == ["n/a", "fine"]

def test_noise_filter():
    assert not is_substantive("all good thanks") and is_substantive("Support takes days to reply when urgent")

def test_nps_formula():
    assert nps([10, 9, 0, 7]) == 25

def test_clustering_beats_floor_on_unseen_data():
    df = generate(500, 999); d, k = discover(df); m = (d.true_theme != "noise") & (d.cluster >= 0)
    assert adjusted_rand_score(d.true_theme[m], d.cluster[m]) > 0.45

def test_pain_points_ranked_and_strengths_found():
    d, _ = discover(generate(500, 7)); t = theme_table(d)
    assert (t.type == "Strength").any() and t[t.type == "Pain point"].impact_score.is_monotonic_decreasing

def test_claude_naming_with_fake_client():
    d, _ = discover(generate(300, 3))
    fake = SimpleNamespace(); fake.messages = fake
    fake.create = lambda **kw: SimpleNamespace(content=[SimpleNamespace(type="tool_use", input={"name": "Slow support", "sentiment": "negative"})])
    d = apply_names(d, name_themes(d, client=fake))
    assert (d[d.cluster >= 0].theme_keywords == "Slow support").all()
