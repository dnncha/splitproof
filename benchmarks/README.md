# Grouped cross-validation benchmark

Compare the checkout against Splitproof 0.2.1, scikit-learn and an exhaustive size optimum on small inputs. This measures the allocation of known groups. It does not evaluate how well a similarity backend discovers groups, downstream prediction accuracy or speed.

## Run a comparison

From the repository root, use Python 3.12 and a fresh environment. The scikit-learn dependency is only for the benchmark.

```sh
python -m pip install -e '.[benchmark]'
bash benchmarks/compare.sh dev --save dev.json
```

The wrapper downloads the published 0.2.1 wheel, checks its SHA-256, runs it in a separate process and scores the checkout on the same inputs. To compare a new edit against the published 0.3.0 results offline, run the following. The core install suffices with `--candidate-only`.

```sh
PYTHONPATH=src python benchmarks/run.py --suite dev --candidate-only --compare docs/benchmarks/dev.json --save trial.json
```

For the next iteration, use `--compare trial.json` only if you kept that change. To see the scikit-learn comparisons again, omit `--candidate-only`. Run with `--save` alone to capture a new baseline. An input fingerprint covers the suite version, case name, seed, fold count and every group and label in row order. Keep the evaluator fixed while comparing candidates. Change the benchmark schema when changing scoring.

With `--compare`, exit 0 means at least one improvement with no regressions. Exit 3 means a tie. Exit 1 means a regression, splitter failure or invalid comparison. A changed case list or fingerprint stops comparison. Missing or duplicate test rows, empty folds and groups crossing folds disqualify a candidate. The row-stratified control deliberately ignores groups. A lower size or label error cannot pay for an increase in the other, even on a single case. This conservative rule can reject useful tradeoffs. Inspect the JSON before deciding on a new objective.

Tune on `dev` only. Freeze the candidate before checking `holdout` and `har`. Generate a fresh evaluation set for future research once these published cases start guiding edits.

```sh
bash benchmarks/compare.sh holdout --save holdout.json
bash benchmarks/compare.sh har --save har.json
```

## Results for 0.3.0

Reported percentages are means over cases, with equal weight per case. Lower is better. Each cell gives fold size error followed by class drift. No splitter raised an exception.

| Method | Development (60) | Held out (60) | UCI HAR (10 runs) | Cases with leakage |
| --- | ---: | ---: | ---: | ---: |
| Splitproof 0.3.0 | 0.5075% / 4.7168% | 0.5442% / 3.6327% | 0.0078% / 0.5075% | 0 |
| Splitproof 0.2.1 | 0.5075% / 8.0929% | 0.5442% / 6.8690% | 0.0078% / 0.9986% | 0 |
| GroupKFold | 1.0624% / 12.4741% | 1.1169% / 11.3261% | 0.1000% / 1.7599% | 0 |
| StratifiedGroupKFold | 2.8923% / 4.3463% | 2.6122% / 4.0810% | 1.3662% / 1.2374% | 0 |
| StratifiedKFold | 0.2753% / 0.6725% | 0.4000% / 0.7110% | 0.0039% / 0.0395% | 130 |

The new allocator exchanges up to three whole units on each side when their row totals match and the exact weighted class drift falls. It searches a subset of exchanges using power-of-two spacing and keeps one candidate per total. This is a local search. StratifiedGroupKFold had lower mean class drift on development. Splitproof had lower mean drift on the held-out suite and UCI HAR. These are comparisons to the specified configurations only.

Python 3.12.15, scikit-learn 1.7.2. GroupKFold and StratifiedGroupKFold use default ordering. StratifiedKFold shuffles with the case seed. The two grouped controls are deterministic across seeds on identical inputs. The UCI runs repeat one table at 3 and 5 folds with five seeds each. They do not represent ten independent datasets.

Raw results for [development](../docs/benchmarks/dev.json), [held-out cases](../docs/benchmarks/holdout.json) and [UCI HAR](../docs/benchmarks/har.json) contain the case hash, row count, fold count, optional size optimum and per-method triples of leaked groups, size error and class drift as fractions. The reference is 0.2.1.

## Independent scoring

For each assignment the scorer reconstructs the contingency table directly from the input labels, group IDs and returned test folds. It never uses Splitproof's reported metrics.

- Leakage counts groups represented in more than one test fold.
- Size error is total variation distance between the fold shares and a uniform distribution. With N rows, k folds and fold sizes nᵢ, this is Σᵢ |nᵢ/N − 1/k| / 2.
- Class drift is the row-weighted mean total variation distance between each fold's class proportions and the global proportions. With class counts nᵢⱼ and global counts nⱼ, it is Σᵢⱼ |nᵢⱼ/N − nᵢ nⱼ/N²| / 2.
- Each generated suite has 20 small binary cases with 6–8 groups and 2 or 3 folds, then 20 mixed and 20 strongly skewed three-class cases with 18–45 groups and 3 or 5 folds. Seeds are 1000–1059 and 9000–9059. The small-case oracle enumerates every nonempty partition up to the first group's fold symmetry and minimizes size error alone. Both Splitproof versions reached that minimum on all 40 cases.

## Real data

The [UCI Human Activity Recognition Using Smartphones dataset](https://doi.org/10.24432/C54S4K) is by J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto and X. Parra (2013), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We combined both original partitions and aggregated 10,299 windows into counts for 30 people and six activities. Each person stays together. The benchmark reconstructs group and label rows only, without sensor readings. It evaluates new folds, not the original train/test partition. To reproduce the counts and archive digest, run `python benchmarks/har.py` and compare the JSON with [har.json](har.json).
