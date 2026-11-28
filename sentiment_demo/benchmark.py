"""Repeated cross-validation for every model, with the sentences grouped by topic.

Why grouped: my dataset is small (160 sentences) and I wrote it in matching sets. Sentence
number i in the four lists (English positive, English negative, Arabic positive, Arabic
negative) is about the same thing, for example the pizza, the exam or the flight, and
often shares words. With normal cross-validation a model sees "the exam" as negative
in training and then gets the positive "exam" sentence in the test fold: it scored BELOW
chance (about 30 to 40 percent) in my first run. So the folds are built over topic
groups: all sentences of one topic are in the train part or all in the test part.

5-fold CV x 5 repeats = 25 test folds per model, so I can report a mean and a spread.
"""
import argparse
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import RepeatedKFold

from .data import load_data
from .models import build_models


def grouped_folds(groups, n_splits=5, n_repeats=5, seed=42):
    """Yield (train_idx, test_idx). Splits the topic ids, then maps back to sentences."""
    groups = np.array(groups)
    topics = np.unique(groups)
    cv = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    for train_topics, test_topics in cv.split(topics):
        train = np.where(np.isin(groups, topics[train_topics]))[0]
        test = np.where(np.isin(groups, topics[test_topics]))[0]
        yield train, test


def evaluate(model_factory, texts, labels, langs, groups, n_splits=5, n_repeats=5, seed=42):
    """Returns (overall, english, arabic) accuracy arrays, one value per fold."""
    texts = np.array(texts, dtype=object)
    labels = np.array(labels)
    langs = np.array(langs)
    overall, en, ar = [], [], []
    for train, test in grouped_folds(groups, n_splits, n_repeats, seed):
        model = model_factory()
        model.fit(texts[train], labels[train])
        correct = model.predict(texts[test]) == labels[test]
        overall.append(correct.mean())
        en.append(correct[langs[test] == "en"].mean())
        ar.append(correct[langs[test] == "ar"].mean())
    return np.array(overall), np.array(en), np.array(ar)


def run(seed=42, n_repeats=5):
    texts, labels, langs, groups = load_data()
    entries = [("majority-class baseline", lambda: DummyClassifier(strategy="most_frequent"))]
    for name in build_models():
        entries.append((name, (lambda n=name: build_models()[n])))
    rows = []
    for name, factory in entries:
        o, e, a = evaluate(factory, texts, labels, langs, groups, n_repeats=n_repeats, seed=seed)
        rows.append((name, o.mean(), o.std(), e.mean(), a.mean()))
    return rows


def print_table(rows):
    print(f"{'model':26s} {'overall':>16s} {'English':>9s} {'Arabic':>9s}")
    for name, m, s, e, a in rows:
        print(f"{name:26s} {m*100:6.1f}% +/- {s*100:4.1f} {e*100:8.1f}% {a*100:8.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Benchmark the sentiment models.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    texts, labels, langs, groups = load_data()
    print(f"{len(texts)} sentences, {langs.count('en')} English, {langs.count('ar')} Arabic, "
          f"{len(set(groups))} topic groups")
    print(f"grouped 5-fold CV x {args.repeats} repeats, seed {args.seed}\n")
    print_table(run(args.seed, args.repeats))


if __name__ == "__main__":
    main()
