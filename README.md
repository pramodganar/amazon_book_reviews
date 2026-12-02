# Amazon Book Reviews: Reviewer Segmentation

Unsupervised segmentation of ~300k Amazon book reviews into six reviewer personas, with no labels, ratings or helpfulness scores. Features come from review text, writing style, reviewer activity and time. The pipeline is reproducible, shared between training and prediction, and tested in CI.

[![tests](https://github.com/pramodganar/amazon_book_reviews/actions/workflows/tests.yml/badge.svg)](https://github.com/pramodganar/amazon_book_reviews/actions/workflows/tests.yml)
[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://amazonbookreviews-iskdx2dws2x2txevtrle7e.streamlit.app/)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## The six segments

MiniBatchKMeans, k = 6, on a 210-dimensional feature space: 200 topic dimensions from TF-IDF + SVD, plus 10 structural, temporal and activity features. Sizes are from the training split.

| # | Segment | Share | Signature terms | Profile |
|---|---|---|---|---|
| 0 | How-to / reference | 19% | helpful, useful, guide, illustrations | Short, practical, product-focused |
| 1 | Enthusiastic reactor | 21% | loved, best, wait, buy | Short, many exclamations, popular titles |
| 2 | Prolific plot-summarizer | 8% | novel, tale, war | Long (~1.7k chars), ~55 reviews per user |
| 3 | General opinion | 20% | think, like, thought | Medium length, catch-all |
| 4 | Argumentative deep-diver | 10% | question, does, people | Long, ~2.2 questions per review |
| 5 | Analytical critic | 21% | reader, author, history, fact | Long, no questions |

Full ranked term lists are in `artifacts/cluster_meta.json`.

## Key findings

- **Segments come from tone, length and behaviour, not just topic.** The strongest separators are the number of rhetorical questions, review length, day of week (largely an artifact of a feature with few distinct values) and user activity.
- **The data is a continuum, not crisp clusters.** Silhouette is 0.034 for the shipped model and no higher than 0.064 at any k from 2 to 15. Across random seeds the clusterings agree with a mean ARI of 0.32, so the personas reappear but individual labels shift. k = 6 was chosen as the most interpretable, balanced option, and that the metrics don't single out a k is itself a finding.
- **A time-ordered split exposes real drift.** The prolific-reviewer segment nearly vanishes on later data because user-activity counts don't carry over to new reviewers. This is a documented trade-off in the feature design.

![k selection: elbow and silhouette across k](reports/figures/k_selection.png)

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The fitted pipeline, model, cluster metadata and 2D map are committed in `artifacts/`, so the app and predictions work without the dataset or retraining. In the app you can classify a review, browse the segments, and see the model-selection and evaluation results.

Assign segments to new reviews:

```bash
python predict.py reviews.csv --out labelled.csv   # any CSV with the six input columns
```

## How it works

1. **Clean:** drop exact duplicates, bad timestamps and empty text. Anonymous reviewers are kept as distinct.
2. **Split:** time-ordered 70 / 20 / 10 (train / eval / live) by `review/time`.
3. **Features:** TF-IDF → TruncatedSVD (200) for text; six structural and tone features, day of week, year, and user/product activity counts for the numeric block; `log1p` on skewed features; both blocks scaled to equal variance.
4. **Model:** MiniBatchKMeans, k = 6, chosen after sweeping k = 2–15 on inertia, silhouette, Davies-Bouldin and Calinski-Harabasz. DBSCAN was rejected because it collapses in high dimensions.
5. **Evaluate:** internal metrics on each split, drift in cluster shares and centroid distances, and representative reviews per cluster.

Everything with state (TF-IDF, SVD, scalers, activity counts, KMeans) is fitted on the training split only. `pipeline.py` holds all of it, and `train.py` and `predict.py` both import it, so features are identical at training and prediction time.

The reasoning, ablations and full metrics are in [reports/report.md](reports/report.md). The design decisions are in [DECISIONS.md](DECISIONS.md).

## Data

The source is the `amazon_book_reviews` table in the course's `clustering.db` (300,000 rows), which is not redistributed here. It is a subset of the public [Amazon Books Reviews](https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews) dataset with six columns:

`Id, Title, User_id, profileName, review/time, review/text`

The rating, price, helpfulness and summary columns listed in the data card are absent from the delivered table, so every feature is derived from the text, its shape, reviewer activity and time. The mismatch is documented in [report section 1](reports/report.md).

To retrain, place the export at `data/raw/amazon_book_reviews.csv`, or put `clustering.db` at `data/raw/clustering.db`, then run:

```bash
pip install -r requirements-dev.txt
python train.py                         # fit pipeline + model, write artifacts/
python evaluate.py                      # train/eval/live metrics + drift
python experiments/model_selection.py   # k sweep + DBSCAN/Agglomerative comparison
python analyze_clusters.py              # rebuild cluster metadata for the app
```

## Project structure

```
pipeline.py           shared loading, cleaning and feature pipeline
train.py              fit and save artifacts
predict.py            assign segments to new reviews
evaluate.py           metrics per split + drift
analyze_clusters.py   cluster metadata + 2D map for the app
app.py                Streamlit app
experiments/          model selection, seed stability, ablations, sensitivity
artifacts/            fitted pipeline, model and metadata
reports/              full report and figures
tests/                pytest suite
```

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q
```

The 8 tests cover preprocessing, feature-matrix shape, handling of unseen vocabulary and unseen users at prediction time, and seed reproducibility. They build small in-memory frames, so they run without the dataset. CI runs them on every push.

## Limitations

- **Weak separation.** The segments are tendencies along a continuum, not clean partitions, and segment 3 is a soft catch-all.
- **Activity features don't carry forward.** Most future reviewers are unseen and get a count of 1, so the prolific segment shrinks on new data.
- **Sensitive to the random seed.** Fix the seed for a deterministic model, and treat the segment definitions, not the label of each review, as the deliverable.
- **Topics are diffuse.** 200 SVD components keep ~16% of the TF-IDF variance.

See [report section 7](reports/report.md) for the full discussion.

## License

[MIT](LICENSE)
