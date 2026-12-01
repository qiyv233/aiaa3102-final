"""Offline replay of the frozen Financial PhraseBank proposal and fixed control."""
import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, make_pipeline


def normalized(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[\W_]+", "", re.sub(r"\d+(?:[.,]\d+)*", "number", text))


def estimate(balanced):
    features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=40000)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True, max_features=40000)),
    ])
    head = LogisticRegression(C=1, class_weight="balanced" if balanced else None, random_state=113, max_iter=1000)
    return make_pipeline(features, head)


def replay(source):
    evidence = json.loads(Path(__file__).with_name("evidence.json").read_text(encoding="utf8"))
    protocol = evidence["protocol"]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == protocol["source_sha256"]
    assert evidence["proposal"]["recipe"] == protocol["base"]
    with ZipFile(source) as archive:
        lines = archive.read(protocol["dataset"]).decode("latin-1").splitlines()
    data = pd.DataFrame([line.rsplit("@", 1) for line in lines if line], columns=["text", "label"])
    data["group"] = data.text.map(normalized)
    data = data[data.groupby("group").label.transform("nunique") == 1].reset_index(drop=True)
    split = StratifiedGroupKFold(5, shuffle=True, random_state=3102)
    train_idx, outer_idx = next(split.split(data, data.label, data.group))
    train, outer = data.iloc[train_idx], data.iloc[outer_idx]
    assert set(train.group).isdisjoint(outer.group)
    scores, models = {}, {}
    for arm in ("baseline", "local"):
        oof = np.empty(len(train), dtype=object)
        for fit, held in StratifiedGroupKFold(3, shuffle=True, random_state=113).split(train, train.label, train.group):
            a, b = train.iloc[fit], train.iloc[held]
            assert set(a.group).isdisjoint(b.group)
            oof[held] = estimate(arm=="local").fit(a.text, a.label).predict(b.text)
        scores[arm] = f1_score(train.label, oof, average="macro")
        models[arm] = estimate(arm=="local").fit(train.text, train.label)
    best = "local" if scores["local"] > scores["baseline"] else "baseline"
    assert evidence["selection"] == {"local":best, "deepseek":"baseline"}
    for arm, source_arm in (("local",best),("deepseek","baseline")):
        score = f1_score(outer.label, models[source_arm].predict(outer.text), average="macro")
        np.testing.assert_allclose(score, evidence["outer"][arm], rtol=0, atol=1e-10)
        print(f"{arm}: macro F1 {score:.6f} on {len(outer)} public held-out rows")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="FinancialPhraseBank-v1.0.zip")
    replay(parser.parse_args().source)
