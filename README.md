# IMDb sentiment classification

Natural language processing course project by Eric Monne.

We classify movie reviews as positive or negative using TF-IDF and logistic regression. The notebook covers text cleaning, WordNet lemmatization, training, and evaluation. It also plots the features with the largest positive and negative coefficients.

The TF-IDF vectorizer uses word n-grams from 1 to 4, a cap of 50,000 features, `min_df=40`, and `max_df=0.5`. The classifier uses `C=0.7`.

## Results

The original experiment combines IMDb's two labelled splits, then makes a new 80/20 split with `random_state=42`: 40,000 training reviews and 10,000 test reviews. The vectorizer is fitted on training reviews only.

Reproduced with the settings above:

| Metric | Value |
| --- | ---: |
| Training accuracy | 92.18% |
| Test accuracy | 89.02% |
| Test ROC AUC | 0.9571 |

The fitted vocabulary contains 15,880 features after filtering.

This local split was also used to compare model settings during the course project. The test score is therefore exploratory and should not be compared directly with results on the official IMDb test split.

## Run

The analysis was checked with Python 3.13.7 and the pinned analysis packages in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab ClassificationAvis.ipynb
```

Run the cells from top to bottom. The first run downloads IMDb and WordNet; later runs can use the local cache. The repository does not include the dataset or a saved model.

The final cell is an optional course submission step. It runs only if `testSentiment.txt` is present in the working directory and writes predictions to `submission-movie-7.csv`.

## Notes

The preprocessing and model settings are kept from the submitted notebook. The English stop-word list removes words such as “not” and “no”; keeping negation would be a useful experiment.

Data: [Large Movie Review Dataset, Maas et al. (2011)](https://ai.stanford.edu/~amaas/data/sentiment/), loaded through Hugging Face Datasets.
