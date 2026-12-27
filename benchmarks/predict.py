"""Estimate generalization to new people, then check against the original UCI test subjects."""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from benchmarks.har import URL
from benchmarks.run import Case, score, sklearn_folds, splitproof
from splitproof import __version__


def read_part(archive, part):
    def read(name, dtype):
        path = f"UCI HAR Dataset/{part}/{name}_{part}.txt"
        with archive.open(path) as stream:
            return np.loadtxt(stream, dtype=dtype)

    x, y, groups = read("X", float), read("y", int), read("subject", int)
    n = 7352 if part == "train" else 2947
    if x.shape != (n, 561) or y.shape != (n,) or groups.shape != (n,) or not np.isfinite(x).all():
        raise ValueError(f"Unexpected {part} data")
    return x, y, groups


def accuracy(model, x, y, folds):
    from sklearn.base import clone

    if set(folds) != set(range(5)) or len(folds) != len(y):
        raise ValueError("Incomplete partition")
    predictions = np.empty_like(y)
    for k in range(5):
        test = np.asarray(folds) == k
        predictions[test] = clone(model).fit(x[~test], y[~test]).predict(x[test])
    return int(np.sum(predictions == y))


def measure(evaluate):
    import sklearn
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from threadpoolctl import threadpool_limits

    with urlopen(URL, timeout=120) as response:
        payload = response.read()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != json.loads(Path(__file__).with_name("har.json").read_text())["sha256"]:
        raise ValueError("UCI archive changed")
    archive = zipfile.ZipFile(io.BytesIO(payload))
    if "UCI HAR Dataset.zip" in archive.namelist():
        archive = zipfile.ZipFile(io.BytesIO(archive.read("UCI HAR Dataset.zip")))
    x, y, groups = read_part(archive, "train")
    case = Case("uci-train", 7, 5, tuple(groups.tolist()), tuple(y.tolist()))
    methods = {
        "splitproof": splitproof(case),
        "GroupKFold": sklearn_folds(case, GroupKFold(5)),
        "StratifiedGroupKFold": sklearn_folds(case, StratifiedGroupKFold(5)),
        "StratifiedKFold": sklearn_folds(case, StratifiedKFold(5, shuffle=True, random_state=7)),
    }
    models = {
        "1-NN": KNeighborsClassifier(n_neighbors=1, algorithm="brute"),
        "linear": SVC(kernel="linear", C=1),
        "rbf": SVC(kernel="rbf", C=10),
    }
    report = {"schema": "activity-v1", "sha256": digest, "sklearn": sklearn.__version__,
              "version": __version__, "train": len(y), "methods": {}}
    with threadpool_limits(limits=1):
        for name, folds in methods.items():
            leaks, size, drift = score(case, folds)
            if leaks and name != "StratifiedKFold":
                raise ValueError(f"{name} shared subjects across folds")
            correct = {key: accuracy(model, x, y, folds) for key, model in models.items()}
            row = {"leaks": leaks, "size": size, "drift": drift, "correct": correct,
                   "selected": max(correct, key=correct.get)}
            report["methods"][name] = row
            print(name, row, flush=True)
        if evaluate:
            tx, ty, tg = read_part(archive, "test")
            if set(groups) & set(tg):
                raise ValueError("Test participant in training")
            report.update(test=len(ty), subjects=len(set(tg)))
            report["test_correct"] = {
                name: int(np.sum(model.fit(x, y).predict(tx) == ty)) for name, model in models.items()
            }
            print("External test", report["test_correct"])
    return report


def compare(current, previous):
    for key in ("schema", "sha256", "sklearn", "train", "test", "subjects", "test_correct"):
        if key not in current or current[key] != previous.get(key):
            raise ValueError(f"Different or missing {key}")
    test = current["test_correct"]

    def losses(report):
        row = report["methods"]["splitproof"]
        if row["leaks"] or row["correct"].keys() != test.keys():
            raise ValueError("Invalid grouped comparison")
        errors = [abs(row["correct"][name] * report["test"] - count * report["train"])
                  for name, count in sorted(test.items())]
        return [*errors, report["test"] - test[row["selected"]]]

    changes = [a - b for a, b in zip(losses(current), losses(previous), strict=True)]
    return 1 if max(changes) > 0 else 0 if min(changes) < 0 else 3


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true", help="Score the frozen models on the UCI test partition")
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.compare and (not args.evaluate or args.save.resolve() == args.compare.resolve()):
        parser.error("Use --evaluate and preserve the reference in a separate file")
    report = measure(args.evaluate)
    args.save.write_text(json.dumps(report, indent=2) + "\n")
    if args.compare:
        raise SystemExit(compare(report, json.loads(args.compare.read_text())))
