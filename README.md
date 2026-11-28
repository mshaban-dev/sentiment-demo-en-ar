# Sentiment demo: English and Egyptian Arabic

A small text-classification pipeline in Python with scikit-learn and NLTK. It reads a
sentence in English or Egyptian Arabic and says if it is positive or negative.

I built it as a learning demo to practise the NLP skills I use in my data-annotation work:
cleaning text, tokenizing it, turning it into features, training models, and measuring them
honestly. It is **not** a production model. The dataset is tiny, see the limits below.

## Run it

Python 3.10 or newer.

```
pip install -r requirements.txt
python -m sentiment_demo.cli "I loved this movie" "الأكل حلو أوي"
python -m sentiment_demo.benchmark
python tests/test_all.py
```

The classifier prints the language it detected, the label and the model's confidence:

```
[en] pos, confidence 0.67  <-  I loved this, it was wonderful
[en] neg, confidence 0.74  <-  This is awful and I hate it
[ar] pos, confidence 0.78  <-  الأكل حلو أوي
[ar] neg, confidence 0.70  <-  الخدمة وحشة جدا
```

No downloads, no API keys. NLTK is used only for its regular-expression tokenizer, which needs no data files.

## What it does

1. `text.py` cleans text: lowercase, remove URLs, squeeze repeated letters (`sooooo` becomes `soo`).
   For Arabic it removes diacritics and the stretching character, and unifies spelling variants
   (all alef forms, ya, ta marbuta).
2. It tokenizes with NLTK's `RegexpTokenizer`, keeping apostrophes (`can't`).
3. `models.py` builds five scikit-learn pipelines: TF-IDF on words and word pairs with Naive Bayes,
   logistic regression and a linear SVM, and TF-IDF on letter 2- to 4-grams with logistic
   regression and a linear SVM.
4. `benchmark.py` compares them with repeated cross-validation.
5. `cli.py` trains the best one (letter n-grams with logistic regression) and classifies what you type.

## The data

`data/sentiment.csv` has 160 short sentences: 40 positive and 40 negative in English, and the
same in Egyptian Arabic written in Arabic script, in everyday chat style (topics like food,
phones, school, travel, service). The sentences are hand-written for this demo.
`data/make_csv.py` builds the CSV from the lists in it.

## Results

Mean accuracy over 5-fold cross-validation repeated 5 times (25 test folds), seed 42:

| Model | Overall | English | Arabic |
|---|---|---|---|
| majority-class baseline | 50.0% | 50.0% | 50.0% |
| Naive Bayes (words) | 71.6% +/- 7.4 | 67.8% | 75.5% |
| Logistic regression (words) | 67.4% +/- 9.1 | 67.0% | 67.8% |
| Linear SVM (words) | 67.8% +/- 8.8 | 67.5% | 68.0% |
| **Logistic regression (letters)** | **76.0% +/- 7.0** | 70.8% | 81.2% |
| Linear SVM (letters) | 75.8% +/- 6.6 | 70.5% | 81.0% |

Seed 7 gives the same picture (letters about 76%, words about 68 to 73%). The number after +/- is
the standard deviation across folds. It is large, so I would not trust differences of a few points
between models.

### A mistake I made and fixed

My first benchmark scored **below chance** (23% to 41%). The cause: I wrote the sentences in matching
sets, so sentence number 12 in every list is about the same thing (for example the exam) and shares
words. With normal cross-validation the model learned "exam" from the negative sentence and was
then tested on the positive one. Now every sentence has a topic number, and the cross-validation
keeps a whole topic in the training part or in the test part (`grouped_folds` in
`benchmark.py`, with a test that checks no topic is split). The table above is the grouped result.

## Limits

- 160 sentences is very small. 76% on this set says little about real social-media text.
- Both languages are written by one person, in one style, so the test sentences are easier than the real world.
- Negation breaks it. `not bad at all` is classified as negative, and `مش وحش` (not bad) too,
  because the words `bad` and `وحش` push the score. Word pairs help a little, but there is not enough data.
- Only two classes. No neutral class, no sarcasm.
- The language detector only checks if most letters are Arabic script.

## Ideas for next

- A bigger real dataset, with a proper held-out test set.
- Handle negation (mark words after `not` / `مش`).
- A neutral class, and an error analysis of what each model gets wrong.

## Tests

`tests/test_all.py` has 14 assert-based tests: cleaning and Arabic normalization, tokenizing,
language detection, dataset balance and duplicates, folds never splitting a topic, every model
training and predicting, the benchmark beating the baseline, and the command-line classifier.
