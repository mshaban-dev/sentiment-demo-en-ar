"""Loading the small sentiment dataset."""
import csv
import os

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "data", "sentiment.csv")


def load_data(path=DATA_PATH):
    """Returns four lists: texts, labels ('pos'/'neg'), langs ('en'/'ar'), groups (topic number)."""
    texts, labels, langs, groups = [], [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            texts.append(row["text"])
            labels.append(row["label"])
            langs.append(row["lang"])
            groups.append(int(row["group"]))
    return texts, labels, langs, groups
