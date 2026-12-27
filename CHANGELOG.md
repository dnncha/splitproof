# Changelog

All notable changes to `splitproof` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Policy schema (`splitproof: 1`) and certificate schema (`schema: 1`) are versioned
and may evolve before `1.0.0`.

## [0.4.0] - 2026-12-27

- Added `sparse_tanimoto` as an opt-in RDKit backend. The default 2,048-bit representation stays unchanged.
- Refined class balance with a second choice for each exchange size and a final search of up to four groups per side. Labelled assignments may change. Replay older certificates with the version that created them.
- Added independent molecular pair checks, downstream regression and classification, 60 new grouped cases and a README comparison generated from published scores.

## [0.3.0] - 2026-12-27

- Added a reproducible grouped cross-validation benchmark with three scikit-learn comparisons, an exhaustive small-case size oracle, UCI activity counts and per-case regression checks.
- Improved class balance by exchanging whole groups with equal combined row counts after size repair. Assignments may change for labelled inputs. Verify older certificates with their original release.
- Refreshed the bundled example certificate and reports and added a replay test.

## [0.2.1] - 2026-12-27

### Fixed

- Bipartite audits and verification reject unknown quadrants, absent training rows and missing holdouts on either axis. Sparse splits can still use just train and double_cold.
- SplitproofCV keeps held-out quadrants out of training, requires a train fold for holdouts and counts leave-unit-out splits from the supplied data.
- Audit and verification share assignment validation. Both enforce mandatory temporal exclusions and the declared budget for additional drops.

### Added

- Audit accepts the original drop budget through CLI `--max-drop` and MCP `max_drop`. Summaries quantify violations and dropped rows.
- The Morgan Tanimoto backend skips pairs outside the popcount bound and reuses computed state.

Use the original release to verify older certificates. To issue a 0.2.1 certificate for an existing assignment, run `splitproof audit policy.yaml --split split.csv --cert audit.json`.

## [0.2.0] - 2026-12-06

### Added

- Opt-in bridge-entity dropping (`max_drop` in policy, `--max-drop` on `splitproof split`,
  and `max_drop` in `splitproof_split` MCP) using iterative Tarjan articulation-point
  detection with deterministic highest-degree fallback to break `GIANT_UNIT` components
  while preserving zero-crossing guarantees and drop-budget verification.
- In-memory Python DataFrame API (`splitproof.from_table`, `splitproof.split`, `data=` and
  `folds=` on `make_split`/`audit`/`verify`, `Outcome` helpers) supporting pandas, Polars,
  PyArrow, AnnData `.obs`, HuggingFace Datasets, columnar dicts, and record lists with zero
  new required dependencies, plus scikit-learn compatible `splitproof.SplitproofCV`.
- 2D / bipartite interaction splits (`scheme.kind: bipartite`) partitioning two independent
  axes into `train`, `cold_<axis0>`, `cold_<axis1>`, and `double_cold` with per-axis
  zero-leakage verification and cold-axis nearest-neighbour diagnostics.
- `balanced_accuracy` and exact Mann-Whitney U `roc_auc` (for binary labels) in
  `nearest_neighbour_baseline` diagnostics and reports.
- Reusable composite GitHub Action (`action.yml`) for `splitproof verify` and `splitproof audit`
  in CI with Markdown step summaries.

## [0.1.0] - 2026-11-24

Initial public release.

### Added

- Declarative YAML/JSON split policies (`splitproof: 1`) supporting similarity constraints,
  disjoint group constraints, and one-directional temporal cutoffs across `holdout`,
  `kfold`, and `leave-unit-out` schemes.
- Similarity backends with explicit exactness reporting (`exact`, `heuristic`, or
  `lower_bound`):
  - `identity` via MMseqs2 (`mmseqs` on `PATH`, `heuristic`)
  - `kmer_jaccard` via exact sparse Jaccard (`exact`) and deterministic blake2b-keyed
    MinHash LSH above `--exact-max-n` (`lower_bound`)
  - `tanimoto`, `ring_systems`, and `canonical_smiles` via RDKit (`splitproof[chem]`,
    `exact`), sharing salt stripping, largest-fragment selection, and charge neutralisation
  - `exact_duplicate` (`exact`, case-folded for sequences and case-preserved for SMILES)
- Single-linkage union-find into independent units with deterministic, row-order-invariant,
  quantile-stratified fold allocation that prioritises requested fold fractions and refuses
  infeasible `GIANT_UNIT` splits instead of hiding homology blobs.
- Full-certificate generation (`splitproof.cert.json`) and scratch recomputation
  (`splitproof verify`) covering policy, data, and assignment digests, unit structure,
  per-constraint measurements, and leakage diagnostics (nearest-neighbour similarity
  percentiles and 1-NN similarity baseline).
- CLI commands (`init`, `units`, `split`, `audit`, `verify`, `explain`, `mcp`) with
  `--json` output, structured errors, and `--require-exact` enforcement.
- Zero-dependency stdio MCP server (`splitproof mcp`) with working-directory write
  confinement and typed argument validation, plus `agent/SKILL.md`, `llms.txt`, and
  `server.json`.
- Real-data benchmark audit (`docs/real-data.md` and `scripts/realdata.py`) across six
  MoleculeNet datasets (BACE, BBBP, ClinTox, ESOL, Lipophilicity, HIV) and 20,429
  reviewed human proteins in UniProt.
- Dataset loaders for CSV, TSV, FASTA, and Parquet (`splitproof[parquet]`) with strict
  ragged-row, duplicate-header, NUL-byte, and ISO date validation, preserving literal
  `NA`, `None`, and `Null` group names.
- Memory budgets (`PairCollector` and `guard_candidate_budget`, `--max-pairs`) and
  untrusted-certificate hardening (`policy_params` allowlist and working-tree path
  containment).
