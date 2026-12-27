"""Measure molecular neighbour discovery and prediction on the resulting folds."""

import argparse
import csv
import hashlib
import io
import json
from itertools import combinations
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from splitproof import Policy, __version__, make_split
from splitproof.sim import PairCollector

DATA = {
    "dev": ("delaney-processed.csv", "8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189",
            "measured log solubility in mols per litre"),
    "holdout": ("SAMPL.csv", "ab5895d914ee87cb563bd7b9611e869527bba45bec6b014d34dc495a0f9dcb72", "expt"),
}
THRESHOLDS = (0.5, 0.65, 0.8)


def reference(features):
    collector = PairCollector("exhaustive", min(THRESHOLDS))
    for i, j in combinations(range(len(features)), 2):
        a, b = features[i], features[j]
        similarity = len(a & b) / len(a | b)
        if similarity >= min(THRESHOLDS):
            collector.add(i, j, similarity)
    return collector.finish()


def evaluate_pairs(truth, found, threshold, folds):
    if set(folds) != set(range(5)):
        raise ValueError("Invalid folds")
    links = {(i, j) for i, j, sim in truth if sim >= threshold}
    predicted = set(found.edges())
    if len(predicted) != len(found) or any(not 0 <= i < j < len(folds) for i, j in predicted):
        raise ValueError("Duplicate or invalid pair")
    if any(folds[i] != folds[j] for i, j in predicted):
        raise ValueError("Discovered pair split across folds")
    tp = len(links & predicted)
    return {
        "reference": len(links), "missed": len(links - predicted), "extra": len(predicted - links),
        "recall": tp / len(links) if links else None,
        "precision": tp / len(predicted) if predicted else None,
        "crossing": sum(folds[i] != folds[j] for i, j in links),
    }


def partition(values, threshold, bits):
    constraint = {"kind": "similarity", "key": "structure", "metric": "tanimoto", "threshold": threshold}
    if bits is None:
        constraint["backend"] = "sparse_tanimoto"
    else:
        constraint["params"] = {"bits": bits}
    policy = Policy.from_dict({
        "splitproof": 1,
        "dataset": {"id": "id", "similarity": {"structure": {"column": "smiles", "kind": "molecule"}}},
        "scheme": {"kind": "kfold", "folds": 5}, "constraints": [constraint], "seed": 7,
    })
    ids = list(map(str, range(len(values))))
    out = make_split(policy, data={"id": ids, "smiles": values}, skip_neighbours=True)
    result, = out.graph.similarity.values()
    if not out.ok or out.dropped_ids or result.missing or result.unparsable:
        raise ValueError("Unusable split or missing structure")
    mapping = out.fold_of_id
    return result.pairs, [policy.scheme.fold_names.index(mapping[key]) for key in ids]


def regression(x, y, folds):
    from sklearn.ensemble import ExtraTreesRegressor

    folds = np.asarray(folds)
    if folds.shape != y.shape or set(folds) != set(range(5)):
        raise ValueError("Expected five nonempty folds covering all rows")
    predictions = np.empty_like(y, dtype=float)
    for k in range(5):
        test = folds == k
        model = ExtraTreesRegressor(n_estimators=64, random_state=7, n_jobs=1)
        predictions[test] = model.fit(x[~test], y[~test]).predict(x[test])
    return {"rmse": round(float(np.mean((predictions - y) ** 2) ** 0.5), 8),
            "mae": round(float(np.mean(abs(predictions - y))), 8)}


def measure(suite):
    import rdkit
    import sklearn
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    from sklearn.model_selection import KFold

    from splitproof.sim.chem import standardise

    filename, digest, target = DATA[suite]
    with urlopen("https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/" + filename, timeout=60) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("Dataset changed")
    rows = list(csv.DictReader(io.StringIO(payload.decode())))
    values = [row["smiles"].strip() for row in rows]
    mols = [standardise(Chem, Chem.MolFromSmiles(value)) for value in values]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2)
    truth = reference([set(gen.GetSparseCountFingerprint(m).GetNonzeroElements()) for m in mols])
    x = np.array([[f(m) for f in (Descriptors.MolWt, Descriptors.MolLogP, Descriptors.TPSA,
                   Descriptors.NumHDonors, Descriptors.NumHAcceptors, Descriptors.NumRotatableBonds,
                   Descriptors.RingCount, Descriptors.FractionCSP3)] for m in mols])
    y = np.array([float(row[target]) for row in rows])
    random_folds = np.full(len(rows), -1)
    for fold, (_, test) in enumerate(KFold(5, shuffle=True, random_state=7).split(x)):
        random_folds[test] = fold
    report = {"schema": "morgan-v1", "suite": suite, "sha256": digest, "n": len(rows),
              "version": __version__, "sklearn": sklearn.__version__, "rdkit": rdkit.__version__,
              "random": regression(x, y, random_folds), "cases": {}}
    for t in THRESHOLDS:
        case = {"random_crossing": sum(int(random_folds[i] != random_folds[j]) for i, j, s in truth if s >= t)}
        for bits in (2048, 8192, 65536, None):
            found, folds = partition(values, t, bits)
            result = evaluate_pairs(truth, found, t, folds)
            result.update(regression(x, y, folds))
            case[str(bits or "sparse")] = result
            print(t, bits, result, flush=True)
        report["cases"][str(t)] = case
    return report


def compare(current, previous):
    for key in ("schema", "suite", "sha256", "n", "sklearn", "rdkit"):
        if current[key] != previous[key]:
            raise ValueError(f"Different {key}")
    changes = []
    for t in THRESHOLDS:
        new, old = (r["cases"][str(t)]["sparse"] for r in (current, previous))
        if new["reference"] != old["reference"]:
            raise ValueError("Reference pairs changed")
        changes.extend(new[k] - old[k] for k in ("missed", "extra", "crossing"))
    return 1 if max(changes) > 0 else 0 if min(changes) < 0 else 3


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=DATA, default="dev")
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.compare and args.compare.resolve() == args.save.resolve():
        parser.error("Preserve the reference by using a separate output path")
    report = measure(args.suite)
    args.save.write_text(json.dumps(report, indent=2) + "\n")
    if args.compare:
        raise SystemExit(compare(report, json.loads(args.compare.read_text())))
