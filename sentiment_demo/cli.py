"""Classify a sentence:  python -m sentiment_demo.cli "I loved it"  """
import argparse
import numpy as np

from .data import load_data
from .models import build_models
from .text import detect_language


def train(model_name="logreg (char)"):
    texts, labels, _, _ = load_data()
    model = build_models()[model_name]
    model.fit(texts, labels)
    return model


def classify(model, sentence):
    """Returns (label, confidence, language). Confidence is the model's probability when it has one."""
    label = model.predict([sentence])[0]
    clf = model.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        confidence = float(np.max(model.predict_proba([sentence])[0]))
    else:
        confidence = None
    return label, confidence, detect_language(sentence)


def main():
    parser = argparse.ArgumentParser(description="English / Egyptian Arabic sentiment classifier")
    parser.add_argument("sentence", nargs="+", help="the sentence(s) to classify")
    parser.add_argument("--model", default="logreg (char)", choices=list(build_models()))
    args = parser.parse_args()
    model = train(args.model)
    for s in args.sentence:
        label, conf, lang = classify(model, s)
        extra = f", confidence {conf:.2f}" if conf is not None else ""
        print(f"[{lang}] {label}{extra}  <-  {s}")


if __name__ == "__main__":
    main()
