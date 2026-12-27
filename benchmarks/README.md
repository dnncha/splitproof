# Splitproof benchmarks

Three questions guide the comparison.

- [Fold balance](#fold-balance) measures how well splitters preserve the dataset’s label mix while keeping groups together.
- [Similarity discovery](#similarity-discovery) checks molecular pair decisions against exhaustive feature comparisons and measures regression error on the resulting folds.
- [Prediction on new people](#prediction-on-new-people) checks cross-validation estimates against actual test accuracy.

## Reproduce the results

Use a fresh Python 3.12 environment at the repository root. Published runs used Linux, Python 3.12, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.7.2 and RDKit 2026.09.3. The scripts fetch public data and check its SHA-256 before use. No model or dataset download is required for the generated grouped suites.

```sh
python -m pip install -e '.[benchmark,chem]' numpy==2.5.5 scipy==1.18.1 rdkit==2026.9.3
bash benchmarks/compare.sh fresh --save fresh.json
python -m benchmarks.discovery --suite dev --save esol.json
python -m benchmarks.discovery --suite holdout --save freesolv.json
python -m benchmarks.predict --save train.json
python -m benchmarks.predict --evaluate --save activity.json
```

## Improving a candidate

Tune on development cases. Hold the scorer, inputs and model settings fixed. Freeze the candidate before looking at held-out data. Once a published case influences an edit, reserve new data for evaluating that edit.

```sh
PYTHONPATH=src python benchmarks/run.py --suite dev --candidate-only --compare docs/benchmarks/dev.json --save trial.json
PYTHONPATH=src python -m benchmarks.discovery --suite dev --compare docs/benchmarks/esol.json --save pairs.json
PYTHONPATH=src python -m benchmarks.predict --evaluate --compare docs/benchmarks/activity.json --save accuracy.json
```

With `--compare`, exit 0 means at least one improvement and no losses, 3 means a tie and 1 means a regression or failed run. Use the saved trial as the next reference only if you kept it. Regenerate the first README section and all four detailed tables with `python benchmarks/headline.py` after refreshing the reports. The test suite checks its position and numbers.

- Group comparisons reject a missing or duplicated row, an empty fold, any shared group or a rise in either error on any case. A fingerprint covers the suite version, case name, seed, folds, groups and labels in row order. The core install suffices with `--candidate-only`. The shell wrapper checks the published 0.3.0 wheel digest and runs it separately against the same cases.
- Discovery compares sparse misses, extras and reference pairs crossing folds separately at each threshold. A discovered pair crossing folds fails the run. Regression errors describe task difficulty and do not enter this acceptance rule.
- The prediction comparison holds the three fitted-model test scores fixed. It rejects a larger absolute CV error for any classifier, a drop in selected-model test accuracy or a shared subject. Use this as a final check. Repeated selection on this test would bias the estimate.

## Fold balance

Each cell gives mean fold size error followed by mean class drift. Each case has equal weight. Lower is better.

| Method | Dev (60) | Previous holdout (60) | Fresh (60) | UCI HAR (10 runs) |
| --- | ---: | ---: | ---: | ---: |
| Splitproof 0.4.0 | 0.5075% / 4.3123% | 0.5442% / 3.0805% | 0.6365% / 3.8802% | 0.0078% / 0.4952% |
| Splitproof 0.3.0 | 0.5075% / 4.7168% | 0.5442% / 3.6327% | 0.6365% / 4.2850% | 0.0078% / 0.5075% |
| GroupKFold | 1.0624% / 12.4741% | 1.1169% / 11.3261% | 1.1682% / 12.0725% | 0.1000% / 1.7599% |
| StratifiedGroupKFold | 2.8923% / 4.3463% | 2.6122% / 4.0810% | 3.3161% / 4.4924% | 1.3662% / 1.2374% |
| StratifiedKFold | 0.2753% / 0.6725% | 0.4000% / 0.7110% | 0.3654% / 0.7629% | 0.0039% / 0.0395% |

All grouped methods kept every group intact. Row-wise stratification shared groups in all 190 cases. No method failed. The two grouped scikit-learn controls use default ordering. StratifiedKFold shuffles with the case seed. The UCI runs repeat one table at 3 and 5 folds with five seeds each.

On development, keeping both extremes of label surplus at each exchange size reduced drift from 4.7168% to 4.4331%. Trying four groups immediately improved the average but hurt six cases relative to that refinement. Running the refinements in sequence reached 4.3123%. Every exchange preserves fold sizes and strictly decreases weighted class drift. The search samples bundles at power-of-two intervals. It can miss a better combination.

Raw reports include [development](../docs/benchmarks/dev.json), [previous holdout](../docs/benchmarks/holdout.json), [fresh](../docs/benchmarks/fresh.json) and [UCI HAR](../docs/benchmarks/har.json). The fresh suite uses seeds 17000–17059 from the same generator and was first evaluated after picking the changes. The previous holdout serves as a regression suite. Each report gives the case hash, row count, fold count, optional size optimum and per-method triples of leaked groups, size error and class drift as fractions.

### Independent scoring

For each assignment the scorer reconstructs the contingency table directly from the input labels, group IDs and returned test folds. It never uses Splitproof's reported metrics.

- Leakage counts groups represented in more than one test fold.
- Size error is total variation distance between the fold shares and a uniform distribution. With N rows, k folds and fold sizes nᵢ, this is Σᵢ |nᵢ/N − 1/k| / 2.
- Class drift is the row-weighted mean total variation distance between each fold's class proportions and the global proportions. With class counts nᵢⱼ and global counts nⱼ, it is Σᵢⱼ |nᵢⱼ/N − nᵢ nⱼ/N²| / 2.
- Each generated suite has 20 small binary cases with 6–8 groups and 2 or 3 folds, then 20 mixed and 20 strongly skewed three-class cases with 18–45 groups and 3 or 5 folds. Seeds are 1000–1059, 9000–9059 and 17000–17059. The small-case oracle enumerates every nonempty partition up to the first group's fold symmetry and minimizes size error alone. Both Splitproof versions reached that minimum on 59 of 60 small cases.

### UCI counts

The [UCI Human Activity Recognition Using Smartphones dataset](https://doi.org/10.24432/C54S4K) is by J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto and X. Parra (2013), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We combined both original partitions and aggregated 10,299 windows into counts for 30 people and six activities. Each person stays together. The benchmark reconstructs group and label rows only, without sensor readings. It evaluates new folds, not the original train/test partition. To reproduce the counts and archive digest, run `python benchmarks/har.py` and compare the JSON with [har.json](har.json).

## Similarity discovery

We used [DeepChem’s MoleculeNet files](https://deepchem.readthedocs.io/en/latest/api_reference/moleculenet.html) for [ESOL](../docs/benchmarks/esol.json) (1,128 molecules, development) and [FreeSolv/SAMPL](../docs/benchmarks/freesolv.json) (642, evaluation). Each row stays in its source file. These public collections can contain overlapping compounds. This tests transfer between files, without claiming independent chemical populations.

The reference enumerates every unordered pair. It collects the distinct identifiers in RDKit’s radius-2 sparse Morgan **count** fingerprints, ignores multiplicity and computes intersection size divided by union size with Python sets. Splitproof uses RDKit’s **bit** fingerprints, bulk Tanimoto and a population-count bound. Both share structure standardisation and RDKit feature generation. This measures agreement with an explicit representation. It cannot establish chemical equivalence, biological activity or the absence of identifier collisions.

Each cell shows missed / extra pairs at the inclusive threshold. A missed pair can still land in the same fold through a third molecule or by chance.

| Dataset | Threshold | Reference pairs | 2,048 bits | 8,192 bits | 65,536 bits | Sparse | Random crossings | Sparse crossings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ESOL | 0.5 | 1774 | 18 / 22 | 1 / 1 | 0 / 0 | 0 / 0 | 1443 | 0 |
| ESOL | 0.65 | 470 | 5 / 8 | 0 / 2 | 0 / 0 | 0 / 0 | 384 | 0 |
| ESOL | 0.8 | 224 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 187 | 0 |
| FreeSolv | 0.5 | 796 | 2 / 20 | 0 / 3 | 0 / 0 | 0 / 0 | 653 | 0 |
| FreeSolv | 0.65 | 183 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 153 | 0 |
| FreeSolv | 0.8 | 95 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 78 | 0 |

### Downstream regression

For each partition we fit a fresh ExtraTrees regressor (64 trees, seed 7) in each of five folds and pool all out-of-fold predictions. The model uses molecular weight, logP, polar surface area, donor and acceptor counts, rotatable bonds, ring count and fraction of sp³ carbons computed from the structure. Neither the split nor the model features receive measured or precomputed target predictions. Targets are measured log solubility for ESOL and experimental hydration free energy for FreeSolv. The random comparator is shuffled KFold with seed 7.

| Dataset | Random RMSE | Sparse ≥ 0.50 | Sparse ≥ 0.65 | Sparse ≥ 0.80 |
| --- | ---: | ---: | ---: | ---: |
| ESOL | 0.663 | 0.764 | 0.691 | 0.678 |
| FreeSolv | 1.245 | 1.602 | 1.328 | 1.300 |

The random splits had lower error while sharing many more neighbours. Each split tests a different generalisation task. These are CV scores only. The raw reports also include mean absolute errors.

## Prediction on new people

Use the original [UCI smartphone activity dataset](https://doi.org/10.24432/C54S4K) with its 561 supplied features. Only the 7,352 training windows from 21 people enter five-fold cross-validation. Each fold fits a fresh classifier. We pool correct predictions over all training windows and select the highest CV score for each splitter. The three fixed candidates are Euclidean 1-nearest-neighbour, linear SVC (C=1) and RBF SVC (C=10, gamma=scale). No participant IDs enter model features.

After selection, each model trains on all 7,352 rows and predicts the original 2,947 test windows from nine other people. The last column averages the three absolute differences from the corresponding test accuracies, in percentage points. Windows from the same person are correlated. This is a single subject partition with no significance claim.

| Splitter | 1-NN | Linear SVC | RBF SVC | Shared people | Mean absolute gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Splitproof | 87.73% | 93.73% | 94.07% | 0 | 1.64 |
| GroupKFold | 87.13% | 93.54% | 93.96% | 0 | 1.94 |
| StratifiedGroupKFold | 87.01% | 94.23% | 94.56% | 0 | 1.55 |
| StratifiedKFold | 96.86% | 98.76% | 98.74% | 21 | 4.63 |
| **External test** | **87.85%** | **96.40%** | **96.20%** | **0** | — |

The three grouped methods selected RBF SVC. Row-wise stratification selected linear SVC, which got six more test windows right despite the optimism of its CV estimate. StratifiedGroupKFold had the smallest average estimation gap. [Download the counts](../docs/benchmarks/activity.json).
