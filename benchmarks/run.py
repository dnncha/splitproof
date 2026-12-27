from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from splitproof import Policy, __version__, make_split

ROOT = Path(__file__).resolve().parent
SCHEMA = "grouped-v1"


@dataclass(frozen=True)
class Case:
    name: str
    seed: int
    folds: int
    groups: tuple[int, ...]
    labels: tuple[int, ...]


def cases(suite):
    if suite == "har":
        matrix = json.loads((ROOT / "har.json").read_text())["counts"]
        rows = [(g, y) for g, counts in enumerate(matrix) for y, n in enumerate(counts) for _ in range(n)]
        groups, labels = zip(*rows, strict=True)
        for k in (3, 5):
            for seed in range(5):
                yield Case(f"har-{k}-{seed}", seed, k, groups, labels)
        return
    for i in range(60):
        seed = {"dev": 1000, "holdout": 9000, "fresh": 17000}[suite] + i
        rng = random.Random(seed)
        if i < 20:
            family, k, n = "small", 2 + i % 2, rng.randint(6, 8)
        else:
            family, k, n = ("mixed" if i < 40 else "skew"), (3, 5)[i % 2], rng.randint(18, 45)
        sizes = [rng.randint(3, 13 if family == "small" else 25) for _ in range(n)]
        classes = 2 if family == "small" else 3
        rows = []
        for g, size in enumerate(sizes):
            dominant = rng.randrange(classes)
            for _ in range(size):
                y = dominant if rng.random() < (0.85 if family == "skew" else 0.4) else rng.randrange(classes)
                rows.append((g, y))
        rng.shuffle(rows)
        groups, labels = zip(*rows, strict=True)
        yield Case(f"{family}-{seed}", seed, k, groups, labels)


def splitproof(case):
    policy = Policy.from_dict({
        "splitproof": 1,
        "dataset": {"id": "id", "groups": ["group"], "label": "label", "label_kind": "categorical"},
        "scheme": {"kind": "kfold", "folds": case.folds},
        "constraints": [{"kind": "disjoint", "key": "group"}],
        "seed": case.seed,
    })
    data = {"id": [str(i) for i in range(len(case.groups))], "group": case.groups, "label": case.labels}
    outcome = make_split(policy, data=data)
    names = {name: i for i, name in enumerate(policy.scheme.fold_names)}
    mapping = outcome.fold_of_id
    return [names[mapping[key]] for key in data["id"]]


def sklearn_folds(case, model):
    result = [-1] * len(case.groups)
    groups = None if type(model).__name__ == "StratifiedKFold" else case.groups
    for fold, (train, test) in enumerate(model.split(result, case.labels, groups)):
        if len(train) + len(test) != len(result) or set(train).intersection(test):
            raise ValueError("invalid train/test partition")
        for index in test:
            if result[index] != -1:
                raise ValueError("duplicate test row")
            result[index] = fold
    return result


def score(case, folds):
    k, n = case.folds, len(case.groups)
    if len(folds) != n or set(folds) != set(range(k)):
        raise ValueError("missing rows, unknown folds or empty folds")
    groups = {}
    counts = Counter(folds)
    labels = Counter(case.labels)
    table = Counter(zip(folds, case.labels, strict=True))
    for group, fold in zip(case.groups, folds, strict=True):
        groups.setdefault(group, set()).add(fold)
    leaks = sum(len(seen) > 1 for seen in groups.values())
    size = sum(abs(k * count - n) for count in counts.values()) / (2 * k * n)
    drift = sum(abs(n * table[f, y] - counts[f] * labels[y]) for f in counts for y in labels) / (2 * n * n)
    return leaks, round(size, 10), round(drift, 10)


def optimum(case):
    sizes = list(Counter(case.groups).values())
    k, n = case.folds, len(case.groups)
    best = None
    for rest in itertools.product(range(k), repeat=len(sizes) - 1):
        counts = [0] * k
        for fold, size in zip((0, *rest), sizes, strict=True):
            counts[fold] += size
        if min(counts) == 0:
            continue
        loss = sum(abs(k * count - n) for count in counts)
        if best is None or loss < best:
            best = loss
    return round(best / (2 * k * n), 10)


def identity(case):
    raw = json.dumps([SCHEMA, case.name, case.seed, case.folds, case.groups, case.labels])
    return hashlib.sha256(raw.encode()).hexdigest()


def measure(suite, alternatives=True):
    if alternatives:
        import sklearn
        from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold

    results = {}
    for case in cases(suite):
        methods = {"splitproof": lambda c: splitproof(c)}
        if alternatives:
            methods.update({
                "GroupKFold": lambda c: sklearn_folds(c, GroupKFold(c.folds)),
                "StratifiedGroupKFold": lambda c: sklearn_folds(c, StratifiedGroupKFold(c.folds)),
                "StratifiedKFold": lambda c: sklearn_folds(c, StratifiedKFold(c.folds, shuffle=True, random_state=c.seed)),
            })
        scores = {}
        for name, run in methods.items():
            try:
                scores[name] = score(case, run(case))
            except Exception as exc:
                scores[name] = {"error": f"{type(exc).__name__}: {exc}"}
        results[case.name] = {
            "id": identity(case), "n": len(case.groups), "k": case.folds, "scores": scores,
            "optimum": optimum(case) if case.name.startswith("small-") else None,
        }
    return {"schema": SCHEMA, "version": __version__, "suite": suite, "sklearn": sklearn.__version__ if alternatives else None, "cases": results}


def summary(report):
    rows = list(report["cases"].values())
    for method in rows[0]["scores"]:
        scores = [row["scores"][method] for row in rows]
        ok = [s for s in scores if not isinstance(s, dict)]
        small = [(row["optimum"], s) for row, s in zip(rows, scores, strict=True) if row["optimum"] is not None]
        hits = sum(not isinstance(s, dict) and not s[0] and s[1] == goal for goal, s in small)
        print(f"{method:22} cases={len(rows)} errors={len(rows)-len(ok)} leaky={sum(s[0]>0 for s in ok)}",
              f"optimal={hits}/{len(small)}" if small else "",
              *(f"{metric}={100*statistics.mean(s[i] for s in ok):.4f}%" for i, metric in [(1, 'size'), (2, 'label')] if ok))
        if len(ok) != len(rows):
            print(next(s["error"] for s in scores if isinstance(s, dict)))


def compare(current, previous):
    rows, old = current["cases"], previous["cases"]
    if current["schema"] != previous["schema"] or current["suite"] != previous["suite"] or not rows or rows.keys() != old.keys():
        raise ValueError("different benchmark or case list")
    improved, worse = [], []
    for name, row in rows.items():
        if row["id"] != old[name]["id"]:
            raise ValueError(f"{name}: case changed")
        a, b = old[name]["scores"]["splitproof"], row["scores"]["splitproof"]
        if isinstance(b, dict) or b[0]:
            worse.append(name)
        elif isinstance(a, dict) or a[0]:
            improved.append(name)
        elif b[1] > a[1] or b[2] > a[2]:
            worse.append(name)
        elif b[1] < a[1] or b[2] < a[2]:
            improved.append(name)
    return improved, worse


def main():
    parser = argparse.ArgumentParser(description="Score group-preserving k-fold splits independently.")
    parser.add_argument("--suite", choices=["dev", "holdout", "fresh", "har"], default="dev")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--candidate-only", action="store_true")
    args = parser.parse_args()
    prior = json.loads(args.compare.read_text()) if args.compare else None
    report = measure(args.suite, not args.candidate_only)
    summary(report)
    if prior is not None:
        better, worse = compare(report, prior)
        if args.save and args.save.resolve() == args.compare.resolve():
            parser.error("Choose a separate output path to preserve the reference")
        report["reference_version"] = prior["version"]
        for name, row in report["cases"].items():
            row["scores"]["reference"] = prior["cases"][name]["scores"]["splitproof"]
    if args.save:
        args.save.write_text(json.dumps(report, sort_keys=True) + "\n")
    if prior is not None:
        print(f"Improved {len(better)}, regressed {len(worse)}, unchanged {len(report['cases'])-len(better)-len(worse)}")
        if worse:
            print("Regressions:", *worse)
            return 1
    if any(isinstance(s, dict) or (m != "StratifiedKFold" and s[0])
           for row in report["cases"].values() for m, s in row["scores"].items() if m != "reference"):
        return 1
    if prior is not None and not better:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
