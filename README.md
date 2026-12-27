# Amazon Review Sentiment and Text Analysis

Explore the language and star ratings in 568,454 Amazon food reviews.<br>
Compare positive and negative summaries, then examine review length, frequent words and reviewer activity.

## Prerequisites

- Python 3 and JupyterLab. The SQLite examples use Python’s built-in `sqlite3` module.
- Get `Reviews.csv` from [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) and place it beside the notebooks. The SQL examples also use `database.sqlite` and its `Reviews` table. The repository contains the notebooks only.
- Install the libraries and download the English stopwords before running the text-cleaning cells.

```bash
python -m pip install jupyterlab pandas numpy matplotlib seaborn plotly textblob nltk wordcloud
python -m nltk.downloader stopwords
python -m jupyter lab
```

## How it works

| Notebook | Where to start |
| --- | --- |
| [Amazon_Data_Sales.ipynb](./Amazon_Data_Sales.ipynb) | Loads `Reviews.csv`, scores review summaries, groups reviewers by activity and explores ratings and comment length. |
| [Amazon_Text_analysis-deploy.ipynb](./Amazon_Text_analysis-deploy.ipynb) | Shows SQLite and CSV loading, then walks through punctuation removal, stopwords, URL cleanup and word clouds. Replace its original machine-specific paths with `"database.sqlite"` and `"Reviews.csv"`, or skip the SQL cells for a CSV-only run. |

### From summaries to sentiment

TextBlob assigns a polarity score to each `Summary`. Positive values go into one group and negative values into another. The saved text-analysis notebook reports **331,665 positive** and **52,516 negative** summaries. The scoring loop assigns zero if it cannot process a summary, so the zero group also includes unscored rows.

The star rating comes from the separate `Score` field. A positive summary and a five-star rating measure different things.

### From review text to charts

pandas and NumPy support filtering and grouping. The notebooks count review records by `UserId` and calculate average ratings. Multiple records can refer to the same product, so these counts measure review activity.

For the detailed text analysis, the notebooks use 2,000 reviews. Python’s `re` and `string` modules clean text, NLTK filters common words, and WordCloud visualizes frequent terms. Matplotlib, Seaborn and Plotly display rating counts and review-length distributions.

## Check the input first

Run this cell in the repository folder to verify the expected columns and inspect a small sample before scoring the full dataset.

```python
import pandas as pd

reviews = pd.read_csv(
    "Reviews.csv", nrows=2000,
    usecols=["UserId", "ProductId", "Score", "Summary", "Text"]
)
print(reviews["Score"].value_counts().sort_index())
print(reviews["Text"].str.split().str.len().describe())
```

In `Amazon_Data_Sales.ipynb`, the final cleanup loop overwrites the whole text column with one review at a time. Skip that loop. To remove HTML line breaks without changing words such as “bread”, run this before the punctuation step on the 2,000-row sample.

```python
df1 = df1.copy()
df1["Text"] = df1["Text"].str.replace(r"(?i)<br\s*/?>", " ", regex=True)
```
