# Voice-of-Customer Insights Engine

> Turns hundreds of messy NPS and CSAT comments into a **ranked list of what's hurting revenue and what customers love**, with no manual tagging.

![overview](outputs/voc_overview.png)

## The business problem
Every quarter, companies collect hundreds of survey comments, and most go unread. Someone skims a few, tags them by hand in a spreadsheet, and Product hears "customers want better reporting" with no sense of *how many*, *which customers* or *how much revenue* sits behind it. This engine closes that gap between Customer Success and Product.

## What it does
1. **Filters low-content responses** ("n/a", "fine", "all good thanks") so they don't pollute the themes.
2. **Discovers themes automatically** with typo-robust text vectors (word + character n-gram TF-IDF), then LSA, then k-means, choosing the number of themes from the data (silhouette score).
3. **Labels each theme** with class-based TF-IDF keywords (the labelling method used by BERTopic), plus *optional* Claude naming ("Slow support response") from keywords and sample quotes.
4. **Scores business impact:** theme NPS, detractor share, **detractor ARR affected** and Enterprise mentions, then ranks pain points and surfaces strengths.
5. **Writes the report:** `outputs/voc_report.md` with ranked pain points, representative quotes and recommended actions, plus a chart and CSVs.

## Results
Benchmarked on synthetic surveys with hidden ground-truth themes and realistic mess: 18% of comments mix two topics, 10% are noise, and there are typos throughout.

| Version | Adjusted Rand Index (1.0 = perfect) |
|---|---|
| Plain TF-IDF + k-means (baseline) | 0.45 |
| Final pipeline, tuning dataset | 0.75 |
| **Final pipeline, 3 unseen datasets** | **0.57 / 0.66 / 0.69** |

- **100%** of noise responses filtered, with only 1% of real comments wrongly dropped.
- Example finding: **reporting limitations** and **slow support** each sit behind roughly **$6M of detractor ARR**, while ease of use and the CSM relationship drive promoters (NPS +88 to +92).

## Iteration log (5 build-run-improve cycles)
| Run | Change | Result |
|---|---|---|
| 1 | TF-IDF + k-means with k=8 | ARI 0.99, **suspiciously perfect**: the synthetic data was too clean and k was handed to the model |
| 2 | Made the data realistic (multi-topic comments, noise, typos); k chosen automatically | Honest baseline: **ARI 0.45**. Also caught a real bug: pandas reads the comment "n/a" as a missing value |
| 3 | Noise filter, char n-grams for typos, LSA, c-TF-IDF labels | ARI **0.62**, 100% noise filtered, clusters 75-97% pure |
| 4 | Tried centroid merging (fixed and silhouette-chosen thresholds) | No gain, a useful negative result. A label-free sweep showed **20 LSA dimensions** works best: ARI **0.75** |
| 5 | Validated on 3 unseen datasets; impact scoring by detractor ARR; label clean-up; optional Claude naming; tests | Out-of-sample ARI **0.57-0.69**; 6/6 tests pass |

**Honest note:** themes still split when customers describe one issue in very different words (e.g. "HubSpot sync" and "Salesforce integration" become two integration clusters). Plugging in sentence embeddings via the `encoder=` hook, or naming themes with Claude, is the natural next step.

## Quick start
```bash
pip install -r requirements.txt
python run.py                                 # -> outputs/voc_report.md, theme_summary.csv, voc_overview.png
python run.py --input your_survey.csv         # needs columns: comment, nps_score, arr_usd, segment
python validate.py                            # out-of-sample benchmark
export ANTHROPIC_API_KEY=... && python run.py # Claude-named themes
pytest -q
```

## Structure
```
voc/generate_data.py   realistic synthetic surveys with ground truth
voc/pipeline.py        filter -> vectorise -> LSA -> k-means -> c-TF-IDF labels
voc/impact.py          theme NPS, detractor ARR, ranking, markdown report
voc/naming.py          optional Claude theme naming (tool use, keyword fallback)
evaluate.py / validate.py   in-sample and out-of-sample evaluation
```

## Note on data
All survey responses are synthetic. No real customer feedback is used.

---
Built by **Abrar Afroze**, Customer Success & Service Delivery leader.
