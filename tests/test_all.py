"""Plain assert tests. Run:  python tests/test_all.py   (pytest also finds the test_ functions)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sentiment_demo.text import clean, tokenize, preprocess, detect_language, normalize_arabic
from sentiment_demo.data import load_data
from sentiment_demo.models import build_models
from sentiment_demo.benchmark import grouped_folds, run
from sentiment_demo.cli import train, classify


# ---- cleaning and tokenizing ----
def test_clean_lowercases_and_removes_urls():
    assert clean("Hello WORLD https://example.com/x") == "hello world"

def test_clean_squeezes_repeated_letters():
    assert clean("sooooo goood") == "soo good"
    assert clean("ok") == "ok"          # nothing to squeeze

def test_arabic_normalization():
    assert normalize_arabic("أحمد") == normalize_arabic("احمد")        # alef forms
    assert normalize_arabic("مدرسة") == "مدرسه"                         # ta marbuta
    assert normalize_arabic("حلــو") == "حلو"                           # tatweel
    assert normalize_arabic("حَلْو") == "حلو"                           # diacritics

def test_tokenize_keeps_apostrophes_and_drops_punctuation():
    assert tokenize("I can't wait!") == ["i", "can't", "wait"]
    assert tokenize("") == []
    assert preprocess("Great, really great.") == "great really great"

def test_tokenize_arabic():
    assert tokenize("الأكل حلو، أوي!") == ["الاكل", "حلو", "اوي"]

def test_detect_language():
    assert detect_language("this is english") == "en"
    assert detect_language("الأكل حلو أوي") == "ar"
    assert detect_language("12345 !!!") == "en"      # no letters: default English
    assert detect_language("") == "en"


# ---- the dataset ----
def test_dataset_is_balanced_and_clean():
    texts, labels, langs, groups = load_data()
    assert len(texts) == 160
    for lang in ("en", "ar"):
        for label in ("pos", "neg"):
            n = sum(1 for l, y in zip(langs, labels) if l == lang and y == label)
            assert n == 40, (lang, label, n)
    assert len(set(texts)) == len(texts), "duplicate sentences"
    assert all(t.strip() for t in texts)
    assert set(groups) == set(range(40))

def test_language_column_matches_script():
    texts, _, langs, _ = load_data()
    for t, l in zip(texts, langs):
        assert detect_language(t) == l, t


# ---- the benchmark folds ----
def test_grouped_folds_never_split_a_group():
    _, _, _, groups = load_data()
    groups = np.array(groups)
    folds = list(grouped_folds(groups, n_splits=5, n_repeats=2, seed=1))
    assert len(folds) == 10
    for train, test in folds:
        assert set(groups[train]).isdisjoint(set(groups[test]))
        assert len(set(train) & set(test)) == 0
        assert len(train) + len(test) == len(groups)


# ---- models ----
def test_every_model_trains_and_predicts_valid_labels():
    texts, labels, _, _ = load_data()
    for name, model in build_models().items():
        model.fit(texts, labels)
        pred = model.predict(["good", "bad", "حلو", "وحش"])
        assert set(pred) <= {"pos", "neg"}, name

def test_models_fit_their_own_training_data():
    texts, labels, _, _ = load_data()
    model = build_models()["logreg (char)"]
    model.fit(texts, labels)
    acc = (model.predict(texts) == np.array(labels)).mean()
    assert acc > 0.95, acc

def test_benchmark_beats_the_majority_baseline():
    rows = {name: overall for name, overall, *_ in run(seed=3, n_repeats=1)}
    assert abs(rows["majority-class baseline"] - 0.5) < 1e-9
    assert rows["logreg (char)"] > 0.60, rows        # not a high bar: my small data is noisy


# ---- the command line part ----
def test_classify_obvious_sentences():
    model = train()
    assert classify(model, "I loved this, it was wonderful")[0] == "pos"
    assert classify(model, "This is awful and I hate it")[0] == "neg"
    assert classify(model, "الأكل حلو أوي")[0] == "pos"
    assert classify(model, "الخدمة وحشة جدا")[0] == "neg"

def test_classify_returns_label_confidence_language():
    label, conf, lang = classify(train(), "great")
    assert label in ("pos", "neg") and 0.5 <= conf <= 1.0 and lang == "en"
    assert classify(train(), "ممتاز")[2] == "ar"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("ok  ", name)
        except AssertionError as e:
            failed += 1
            print("FAIL", name, e)
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
