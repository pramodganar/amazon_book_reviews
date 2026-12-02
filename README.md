# Amazon Book Reviews: Reviewer Segmentation

I clustered ~300k Amazon book reviews into six kinds of reviewer, without any labels, ratings or helpfulness scores to go on. Everything comes from the review text, how it's written, how active the reviewer is, and when it was posted. The pipeline is reproducible, training and prediction share it, and the tests run in CI.

[![tests](https://github.com/pramodganar/amazon_book_reviews/actions/workflows/tests.yml/badge.svg)](https://github.com/pramodganar/amazon_book_reviews/actions/workflows/tests.yml)
[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://amazonbookreviews-iskdx2dws2x2txevtrle7e.streamlit.app/)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## The six segments

MiniBatchKMeans with k = 6, on 210 features: 200 topic dimensions from TF-IDF + SVD, plus 10 features for structure, time and activity. Sizes are from the training split.

| # | Segment | Share | Signature terms | Profile |
|---|---|---|---|---|
| 0 | How-to / reference | 19% | helpful, useful, guide, illustrations | Short, practical, product-focused |
| 1 | Enthusiastic reactor | 21% | loved, best, wait, buy | Short, many exclamations, popular titles |
| 2 | Prolific plot-summarizer | 8% | novel, tale, war | Long (~1.7k chars), ~55 reviews per user |
| 3 | General opinion | 20% | think, like, thought | Medium length, catch-all |
| 4 | Argumentative deep-diver | 10% | question, does, people | Long, ~2.2 questions per review |
| 5 | Analytical critic | 21% | reader, author, history, fact | Long, no questions |

The full ranked term lists are in `artifacts/cluster_meta.json`.

## What I found

Tone, length and behaviour separate the segments more than topic does. The strongest separators are how many rhetorical questions a review asks, how long it is, the day of the week (mostly an artifact, because that feature only has seven values) and how active the user is.

The reviews form a continuum, not neat clusters. Silhouette is 0.034 for the model I shipped, and no k from 2 to 15 gets above 0.064. Across random seeds the clusterings only agree with a mean ARI of 0.32, so the same personas come back each time but individual reviews move between them. I chose k = 6 because it gave the most interpretable, balanced segments. The fact that the metrics don't point to any k is a result in itself.

Splitting by time showed real drift. The prolific-reviewer segment almost disappears on later data, because user-activity counts don't carry over to new reviewers. It's a trade-off that comes from how I designed the features, and it's documented in the report.

![k selection: elbow and silhouette across k](reports/figures/k_selection.png)

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The fitted pipeline, model, cluster metadata and 2D map are committed in `artifacts/`, so the app and predictions work without the dataset or retraining. In the app you can classify your own review, browse the segments, and see how the model was chosen and evaluated.

To assign segments to new reviews:

```bash
python predict.py reviews.csv --out labelled.csv   # any CSV with the six input columns
```

## How it works

1. Clean: drop exact duplicates, bad timestamps and empty text. I keep anonymous reviewers as separate people.
2. Split: 70 / 20 / 10 (train / eval / live), in time order by `review/time`.
3. Features: TF-IDF → TruncatedSVD (200) for the text. For the numeric side, six structure and tone features, day of week, year, and user and product activity counts, with `log1p` on the skewed ones. Both blocks are scaled to equal variance.
4. Model: MiniBatchKMeans with k = 6, chosen after sweeping k = 2–15 on inertia, silhouette, Davies-Bouldin and Calinski-Harabasz. I dropped DBSCAN because it collapses in high dimensions.
5. Evaluate: internal metrics on each split, drift in cluster shares and centroid distances, and example reviews for each cluster.

Anything that learns from data (TF-IDF, SVD, scalers, activity counts, KMeans) is fitted on the training split only. It all lives in `pipeline.py`, and both `train.py` and `predict.py` import it, so the features are built the same way at training and prediction time.

The reasoning, ablations and full metrics are in [reports/report.md](reports/report.md), and the design decisions are in [DECISIONS.md](DECISIONS.md).

## Data

The source is the `amazon_book_reviews` table in the course's `clustering.db` (300,000 rows). I don't redistribute it. It's a subset of the public [Amazon Books Reviews](https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews) dataset with six columns:

`Id, Title, User_id, profileName, review/time, review/text`

The data card also lists rating, price, helpfulness and summary columns, but they aren't in the table I was given. So every feature comes from the text, its shape, reviewer activity and time. I wrote up the mismatch in [report section 1](reports/report.md).

To retrain, put the export at `data/raw/amazon_book_reviews.csv`, or put `clustering.db` at `data/raw/clustering.db`, then run:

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

There are 8 tests. They cover preprocessing, the shape of the feature matrix, what happens with unseen words and unseen users at prediction time, and whether results repeat with the same seed. They build small frames in memory, so you don't need the dataset, and CI runs them on every push.

## Limitations

The clusters don't separate cleanly. They're tendencies along a continuum, and segment 3 is a loose catch-all.

Activity features don't carry forward. Most future reviewers are new and get a count of 1, so the prolific segment shrinks on new data.

The labels depend on the random seed. Fix the seed if you need a deterministic model, and treat the segment definitions as the result, not the label of any one review.

The topics are fuzzy: 200 SVD components keep only ~16% of the TF-IDF variance.

[Report section 7](reports/report.md) goes into all of this in more detail.

## License

[MIT](LICENSE)
