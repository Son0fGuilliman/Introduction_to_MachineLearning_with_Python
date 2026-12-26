# Introduction to Machine Learning with Python

Code reproduction, chapter summaries and theory explanations for
**_Introduction to Machine Learning with Python: A Guide for Data Scientists_**
by Andreas C. Müller and Sarah Guido (O'Reilly).

Each chapter has one Jupyter notebook that contains:

- a summary of the chapter,
- a reproduction of the chapter's code, with saved outputs and figures,
- an explanation of the theory behind each method, written in our own words,
- an interpretation of the results and a list of key takeaways.

GitHub renders the notebooks directly, so they can be read without running anything.

## Contents

| # | Chapter | Notebook | Main topics |
|---|---|---|---|
| 1 | Introduction | [01_introduction.ipynb](01_introduction.ipynb) | Tools, first application (Iris) |
| 2 | Supervised Learning | [02_supervised_learning.ipynb](02_supervised_learning.ipynb) | k-NN, linear models, trees, ensembles, SVM, neural networks, uncertainty |
| 3 | Unsupervised Learning and Preprocessing | [03_unsupervised_learning_and_preprocessing.ipynb](03_unsupervised_learning_and_preprocessing.ipynb) | Scaling, PCA, NMF, t-SNE, clustering |
| 4 | Representing Data and Engineering Features | [04_representing_data_and_engineering_features.ipynb](04_representing_data_and_engineering_features.ipynb) | Encoding, binning, interactions, feature selection |
| 5 | Model Evaluation and Improvement | [05_model_evaluation_and_improvement.ipynb](05_model_evaluation_and_improvement.ipynb) | Cross-validation, grid search, metrics |
| 6 | Algorithm Chains and Pipelines | [06_algorithm_chains_and_pipelines.ipynb](06_algorithm_chains_and_pipelines.ipynb) | `Pipeline`, information leakage, model selection |
| 7 | Working with Text Data | [07_working_with_text_data.ipynb](07_working_with_text_data.ipynb) | Bag-of-words, tf–idf, n-grams, topic modeling |
| 8 | Wrapping Up | [08_wrapping_up.ipynb](08_wrapping_up.ipynb) | Practice, production, custom estimators |

## Chapter overviews

### Chapter 1 — Introduction

Machine learning replaces hand-written decision rules with patterns estimated from
examples. It works best when there is a clear question and data that can answer it.
The chapter introduces the Python tool set (NumPy, SciPy, matplotlib, pandas,
scikit-learn) and then runs a complete small project: classifying iris flowers into
three species from four measurements. It establishes the vocabulary used everywhere
else (samples, features, labels, classes) and the basic workflow
**split → build → fit → evaluate**. A 1-nearest-neighbor model reaches 0.97 test
accuracy on the split used in the book.

### Chapter 2 — Supervised Learning

Supervised learning learns a mapping from inputs to known outputs, either a class
(**classification**) or a number (**regression**). The central idea is
**generalization**: a model that is too simple underfits, one that is too complex
overfits. For each algorithm family the notebook explains how it works, which
parameter controls complexity, and when to use it:

- **k-nearest neighbors**: predicts from the closest training points.
- **Linear models** (linear regression, ridge, lasso, logistic regression, linear SVM):
  weighted sums with regularization, strong on high-dimensional data.
- **Naive Bayes**: very fast probabilistic classifiers that treat features independently.
- **Decision trees, random forests, gradient boosting**: rule-based models and their
  ensembles; they do not need feature scaling.
- **Kernel SVMs**: non-linear boundaries through the kernel trick; sensitive to scaling.
- **Neural networks (MLP)**: stacked non-linear layers; powerful but need tuning.

It closes with uncertainty estimates through `decision_function` and `predict_proba`.

### Chapter 3 — Unsupervised Learning and Preprocessing

Here there are only inputs and the goal is to find structure.

- **Preprocessing**: the scalers must be fitted on the training data only. On the
  cancer data, scaling raises SVC accuracy from 0.63 to 0.97 (with `gamma="auto"`).
- **Dimensionality reduction**: PCA finds directions of maximum variance, NMF finds
  additive non-negative parts, t-SNE makes 2D maps for visualization.
- **Clustering**: k-means (round clusters around centers), agglomerative clustering
  (a hierarchy shown as a dendrogram) and DBSCAN (dense regions of any shape, plus noise).

Without labels, evaluation is hard, so the results should be inspected rather than
trusted automatically. Face images are used to compare the methods.

### Chapter 4 — Representing Data and Engineering Features

How the data is represented often matters more than which algorithm is used. The
chapter covers one-hot encoding of categorical variables, binning, interaction and
polynomial features, `log`/`exp`/`sin` transforms, and three kinds of automatic feature
selection (univariate, model-based, iterative). The bike rental example shows the value
of expert knowledge: with a raw timestamp a random forest scores below zero in R²,
while hour of day and day of week bring it to about 0.85.

### Chapter 5 — Model Evaluation and Improvement

A single train/test split can be misleading. **Cross-validation** (k-fold, stratified,
leave-one-out, shuffle-split, grouped) gives a more reliable estimate. **Grid search**
tunes parameters, and needs validation data that is separate from the final test set
(nested cross-validation goes one step further). Accuracy is not enough for imbalanced
problems, so the chapter introduces the confusion matrix, precision, recall, F-score,
precision–recall curves, ROC/AUC and multiclass metrics, and shows how to use them
for model selection through `scoring=`.

### Chapter 6 — Algorithm Chains and Pipelines

`Pipeline` joins preprocessing steps and a model into one estimator. Besides making code
shorter, it prevents **information leakage**: inside cross-validation every step is
fitted only on the training part of each fold. On pure noise data, selecting features
outside the folds reports R² = 0.91, while the correct pipeline reports −0.25. Grid search
can then tune preprocessing and model together, or even choose between models.

### Chapter 7 — Working with Text Data

Text has to be turned into numbers before a model can use it. Using 50,000 IMDb movie
reviews, the chapter builds a **bag-of-words** representation and then studies
`min_df`, stopwords, **tf–idf** rescaling, **n-grams**, stemming and lemmatization.
Logistic regression on unigrams to trigrams reaches about 0.90 test accuracy.
**Latent Dirichlet Allocation** is used to discover topics without labels.

### Chapter 8 — Wrapping Up

A mostly conceptual chapter: define the problem and the success metric before choosing
an algorithm, keep humans in the loop where mistakes are costly, treat production as a
different setting from prototyping, test live systems with A/B tests, and write your own
scikit-learn compatible estimator when needed. It also points to further directions:
theory, other libraries, ranking and recommender systems, probabilistic modeling,
neural networks and large-scale learning.

## Running the notebooks

Python 3.11 or newer is required (the saved outputs were produced with Python 3.12 and
scikit-learn 1.8).

```bash
git clone https://github.com/Son0fGuilliman/Introduction_to_MachineLearning_with_Python.git
cd Introduction_to_MachineLearning_with_Python
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
jupyter notebook
```

Notes:

- **Internet access is needed on the first run** for the LFW faces dataset (chapter 3,
  about 200 MB, fetched by scikit-learn) and the IMDb reviews (chapter 7, about 80 MB,
  downloaded into `data/aclImdb`).
- Most notebooks finish within a few minutes. Chapter 7 runs grid searches and topic
  models on the full IMDb data and can take about an hour.
- The Graphviz system program is not required.

## Differences from the printed book

The book was written for much older library versions, so some code had to be updated.
Examples:

- `load_boston` no longer exists in scikit-learn. A copy of the Boston Housing data
  (from OpenML) is stored in `data/boston.csv` and loaded by `book_setup.py`. The dataset
  is used only to reproduce the book; it has
  [known ethical problems](https://scikit-learn.org/1.0/modules/generated/sklearn.datasets.load_boston.html)
  and should not be used for new work.
- Removed or renamed APIs are replaced (for example `get_feature_names_out` and
  `OneHotEncoder(sparse_output=...)`).
- Changed defaults (SVC `gamma`, logistic regression solver and others) are set
  explicitly where that is needed to match the book.
- Figures that needed the Graphviz program are redrawn with matplotlib and `plot_tree`.

Some numbers still differ from the book because the algorithms themselves have changed.
The notebooks point out the main differences.

## Repository structure

```
.
├── 01_introduction.ipynb … 08_wrapping_up.ipynb
├── book_setup.py        # local Boston data loader used by the notebooks
├── data/boston.csv
├── requirements.txt
└── README.md
```

## Reference

Müller, A. C., & Guido, S. (2016). _Introduction to Machine Learning with Python: A Guide
for Data Scientists_. O'Reilly Media. The authors' original code is available at
[amueller/introduction_to_ml_with_python](https://github.com/amueller/introduction_to_ml_with_python).

This repository is a study assignment. The book itself is not included.
