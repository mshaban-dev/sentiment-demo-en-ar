"""The models I compare. Every one is a scikit-learn Pipeline starting from raw text."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .text import preprocess


def word_tfidf():
    # words and word pairs, so "not good" is different from "good"
    return TfidfVectorizer(preprocessor=preprocess, tokenizer=str.split, token_pattern=None,
                           ngram_range=(1, 2), sublinear_tf=True)


def char_tfidf():
    # letter n-grams inside words: helps with spelling variants and Arabic prefixes
    return TfidfVectorizer(preprocessor=preprocess, analyzer="char_wb",
                           ngram_range=(2, 4), sublinear_tf=True)


def build_models():
    """name -> fresh untrained pipeline"""
    return {
        "naive_bayes (word)": Pipeline([("vec", word_tfidf()), ("clf", MultinomialNB(alpha=0.5))]),
        "logreg (word)": Pipeline([("vec", word_tfidf()),
                                   ("clf", LogisticRegression(C=10, max_iter=1000))]),
        "linear_svm (word)": Pipeline([("vec", word_tfidf()), ("clf", LinearSVC(C=1.0))]),
        "logreg (char)": Pipeline([("vec", char_tfidf()),
                                   ("clf", LogisticRegression(C=10, max_iter=1000))]),
        "linear_svm (char)": Pipeline([("vec", char_tfidf()), ("clf", LinearSVC(C=1.0))]),
    }
