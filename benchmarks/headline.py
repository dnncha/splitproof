"""Refresh the first README section from the published benchmark reports."""

import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / "docs" / "benchmarks" / f"{name}.json").read_text())


def headline():
    fresh, chemistry, activity = map(read, ("fresh", "freesolv", "activity"))
    rows = [case["scores"] for case in fresh["cases"].values()]
    methods = {
        "splitproof": "Splitproof " + fresh["version"],
        "reference": "Splitproof " + fresh["reference_version"],
        "StratifiedGroupKFold": "StratifiedGroupKFold",
        "GroupKFold": "GroupKFold",
        "StratifiedKFold": "StratifiedKFold (ignores groups)",
    }

    def average(key, metric):
        return mean(row[key][metric] for row in rows)

    gain = 1 - average("splitproof", 2) / average("StratifiedGroupKFold", 2)
    if gain <= 0 or any(r["splitproof"][0] for r in rows):
        raise ValueError("Revisit the headline before publishing these results")
    table = []
    for key, name in methods.items():
        fields = [name, f"{average(key, 2):.2%}", f"{average(key, 1):.2%}", str(sum(r[key][0] > 0 for r in rows))]
        if key == "splitproof":
            fields = [f"**{v}**" for v in fields]
        table.append("| " + " | ".join(fields) + " |")

    def errors(key):
        return sum(row[key]["missed"] + row[key]["extra"] for row in chemistry["cases"].values())

    def gap(key):
        correct = activity["methods"][key]["correct"]
        return mean(100 * abs(correct[m] / activity["train"] - n / activity["test"])
                    for m, n in activity["test_correct"].items())

    selected = activity["methods"]["splitproof"]["selected"]
    accuracy = activity["test_correct"][selected] / activity["test"]
    return f"""## Benchmark

**{gain:.1%} less class drift than StratifiedGroupKFold, with no shared groups.**
We ran all five methods on the same {len(rows)} new synthetic datasets. Class drift measures how
far each fold’s class mix moves from the full dataset. Size error measures how far
folds are from equal size. Lower is better in every column.

| Splitter | Mean class drift | Mean size error | Cases with shared groups |
| --- | ---: | ---: | ---: |
{chr(10).join(table)}

**Molecular neighbours.** On [FreeSolv](docs/benchmarks/freesolv.json), the opt-in
`sparse_tanimoto` backend made **{errors("sparse")} pair errors** against exhaustive Morgan feature comparisons
at three thresholds. Counting misses and extra pairs separately at each threshold,
the default 2,048-bit fingerprint made {errors("2048")} errors. The 8,192-bit and 65,536-bit
options made {errors("8192")} and {errors("65536")} respectively.

**Prediction on new people.** On [UCI activity recognition](docs/benchmarks/activity.json),
the classifier selected with Splitproof scored **{accuracy:.2%}** on {activity["subjects"]} unseen people.
Across three classifiers, the average gap between cross-validation and test accuracy
was {gap("splitproof"):.2f} percentage points for Splitproof, {gap("StratifiedKFold"):.2f} for row-wise StratifiedKFold,
{gap("GroupKFold"):.2f} for GroupKFold and {gap("StratifiedGroupKFold"):.2f} for StratifiedGroupKFold.

[Methods and reproduction commands](benchmarks/README.md) · [Per-case scores](docs/benchmarks/fresh.json) · [All results](docs/benchmarks)
"""


def benchmark_tables(text):
    grouped = [read(name) for name in ("dev", "holdout", "fresh", "har")]
    activity = read("activity")

    def balance(report, key):
        rows = list(report["cases"].values())
        return " / ".join(f"{mean(row['scores'][key][i] for row in rows):.4%}" for i in (1, 2))

    def line(*cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    tables = [[], [], [], []]
    for key in ("splitproof", "reference", "GroupKFold", "StratifiedGroupKFold", "StratifiedKFold"):
        name = {"splitproof": "Splitproof " + grouped[0]["version"],
                "reference": "Splitproof " + grouped[0]["reference_version"]}.get(key, key)
        tables[0].append(line(name, *(balance(report, key) for report in grouped)))
    for name in ("ESOL", "FreeSolv"):
        report = read(name.lower())
        errors = [report["random"]["rmse"]]
        for threshold in ("0.5", "0.65", "0.8"):
            row = report["cases"][threshold]
            pairs = [f"{row[key]['missed']} / {row[key]['extra']}" for key in ("2048", "8192", "65536", "sparse")]
            tables[1].append(line(name, threshold, row["sparse"]["reference"], *pairs,
                                  row["random_crossing"], row["sparse"]["crossing"]))
            errors.append(row["sparse"]["rmse"])
        tables[2].append(line(name, *(f"{value:.3f}" for value in errors)))
    models = ("1-NN", "linear", "rbf")
    test = [activity["test_correct"][key] / activity["test"] for key in models]
    for key, row in activity["methods"].items():
        cv = [row["correct"][model] / activity["train"] for model in models]
        gap = mean(100 * abs(a - b) for a, b in zip(cv, test, strict=True))
        tables[3].append(line("Splitproof" if key == "splitproof" else key,
                              *(f"{v:.2%}" for v in cv), row["leaks"], f"{gap:.2f}"))
    tables[3].append(line("**External test**", *(f"**{v:.2%}**" for v in test), "**0**", "—"))
    sections = text.split("\n\n")
    indices = [i for i, section in enumerate(sections) if section.startswith("| ")]
    for i, table in zip(indices, tables, strict=True):
        sections[i] = "\n".join(sections[i].splitlines()[:2] + table)
    return "\n\n".join(sections)


if __name__ == "__main__":
    path = ROOT / "README.md"
    text = path.read_text()
    path.write_text(text[:text.index("## Benchmark")] + headline() + "\n" + text[text.index("## Quickstart"):])
    methods = ROOT / "benchmarks" / "README.md"
    methods.write_text(benchmark_tables(methods.read_text()))
