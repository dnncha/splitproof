from __future__ import annotations

import bisect
import functools
import math
from types import ModuleType
from typing import TYPE_CHECKING, Callable, ClassVar, cast, Dict, Mapping, List, Optional, Sequence, Tuple

from ..errors import BackendFailed, BackendUnavailable
from . import (
    DEFAULT_MAX_PAIRS,
    BackendParameter,
    EXACT,
    Neighbour,
    SimilarityBackend,
    SimilarityResult,
    PairCollector,
    register,
)

if TYPE_CHECKING:
    from rdkit.Chem import Mol
    from rdkit.Chem.MolStandardize.rdMolStandardize import LargestFragmentChooser, Uncharger
    from rdkit.Chem.SaltRemover import SaltRemover as SaltStripper
    from rdkit.DataStructs import ExplicitBitVect, SparseBitVect

    Fingerprint = ExplicitBitVect | SparseBitVect

RADIUS_DEFAULT = 2
BITS_DEFAULT = 2048

_HINT = (
    "Molecule similarity needs RDKit: pip install 'splitproof[chem]', or "
    "conda install -c conda-forge rdkit."
)


@functools.lru_cache(maxsize=1)
def _standardisers() -> Tuple[SaltStripper, LargestFragmentChooser, Uncharger]:
    from rdkit.Chem import SaltRemover
    from rdkit.Chem.MolStandardize import rdMolStandardize

    new_remover = cast("Callable[[], SaltStripper]", SaltRemover.SaltRemover)
    return (
        new_remover(),
        rdMolStandardize.LargestFragmentChooser(),
        rdMolStandardize.Uncharger(),
    )


def standardise(chemistry: ModuleType, molecule: Mol) -> Mol:
    """One molecule, comparable across salt form, charge state and fragment order.

    Counterions in RDKit's salt dictionary are stripped first, which handles the
    common pharmaceutical salts. If fragments still remain the largest is chosen,
    which is deterministic but picks the counterion when an unusual one outweighs the
    drug: embonate, for instance, is heavier than metformin and is not in the
    dictionary. That case errs toward separating a duplicate rather than merging two
    different compounds, so it misses leakage rather than inventing it, and the notes
    say so.

    Charges are then neutralised, so sodium aspirinate and aspirin, and amphetamine
    hydrochloride and amphetamine, are one compound.

    A molecule with no carbon is left whole. Stripping sodium chloride and sodium
    bromide leaves the same bare sodium ion, which would merge two different salts.
    """
    if not any(atom.GetAtomicNum() == 6 for atom in molecule.GetAtoms()):
        return molecule
    remover, largest, uncharger = _standardisers()
    strip_salts = cast("Callable[[Mol, bool], Optional[Mol]]", remover.StripMol)
    stripped = strip_salts(molecule, True)
    if stripped is not None and stripped.GetNumHeavyAtoms():
        molecule = stripped
    if len(chemistry.GetMolFrags(molecule)) > 1:
        molecule = largest.choose(molecule)
    try:
        return uncharger.uncharge(molecule)
    except Exception:
        return molecule


def _rdkit() -> Tuple[ModuleType, ModuleType]:
    try:
        from rdkit import Chem, rdBase
        from rdkit.Chem import rdFingerprintGenerator
    except ModuleNotFoundError as exc:
        raise BackendUnavailable("RDKit is required for molecule similarity", remedy=_HINT) from exc
    rdBase.DisableLog("rdApp.*")
    return Chem, rdFingerprintGenerator


def ring_systems(chemistry: ModuleType, molecule: Mol) -> Optional[str]:
    """A canonical key for the molecule's ring skeleton, or None if it has no rings.

    Salts and solvates are reduced to the largest covalent fragment. Fused rings are
    merged into one system, and each system is written as a canonical SMILES fragment
    of the parent molecule using element and aromaticity only, so the key ignores
    stereochemistry, formal charge, isotope and hydrogen count. Nothing is edited, so
    there is no re-sanitising and no kekulisation to break.

    That makes the key deliberately coarse. Indole and N-methylindole share it, so do
    caffeine and theophylline, adenine and 9-methyladenine, pyridine and pyridinium,
    a pair of enantiomers, and a drug and its tosylate salt. Grouping those together
    is the safe direction for a split: it never lets a near-duplicate cross folds.
    Benzene and pyridine stay apart, because their elements differ.

    It is not the Bemis-Murcko scaffold, which keeps inter-ring linkers and
    distinguishes all of the above, and it is not computed with RDKit's
    MurckoScaffoldSmiles, whose MurckoDecompose raises on every input in RDKit
    2026.09.
    """
    molecule = standardise(chemistry, molecule)
    chemistry.FastFindRings(molecule)
    chemistry.RemoveStereochemistry(molecule)
    info = molecule.GetRingInfo()
    if info.NumRings() == 0:
        return None
    systems: List[set[int]] = []
    for ring in info.AtomRings():
        current = set(ring)
        overlapping = [existing for existing in systems if existing & current]
        systems = [existing for existing in systems if not (existing & current)]
        for existing in overlapping:
            current |= existing
        systems.append(current)
    symbols = [
        f"[{atom.GetSymbol().lower() if atom.GetIsAromatic() else atom.GetSymbol()}]"
        for atom in molecule.GetAtoms()
    ]
    return "|".join(
        sorted(
            chemistry.MolFragmentToSmiles(
                molecule,
                atomsToUse=sorted(system),
                atomSymbols=symbols,
                canonical=True,
                isomericSmiles=False,
            )
            for system in systems
        )
    )


class _ChemBackend(SimilarityBackend):
    def available(self) -> bool:
        try:
            _rdkit()
        except BackendUnavailable:
            return False
        return True

    def install_hint(self) -> str:
        return _HINT

    def version(self) -> str:
        try:
            import rdkit

            return f"rdkit-{rdkit.__version__}"
        except ModuleNotFoundError:
            return "unavailable"


@register("tanimoto")
class MorganTanimoto(_ChemBackend):
    name = "tanimoto"
    metric = "tanimoto"
    exactness = EXACT
    policy_params: ClassVar[Mapping[str, BackendParameter]] = {"radius": (int, 0, 8), "bits": (int, 32, 65536)}

    sparse = False

    def __init__(self, radius: int = RADIUS_DEFAULT, bits: int = BITS_DEFAULT):
        self.radius = radius
        self.bits = bits
        self._cache: Optional[
            Tuple[
                Tuple[Optional[str], ...],
                Tuple[
                    Dict[int, Fingerprint],
                    List[int],
                    List[int],
                    List[int],
                    List[int],
                    List[Fingerprint],
                ],
            ]
        ] = None

    def _prepared(
        self, values: Sequence[Optional[str]]
    ) -> Tuple[
        Dict[int, Fingerprint],
        List[int],
        List[int],
        List[int],
        List[int],
        List[Fingerprint],
    ]:
        cache_key = tuple(values)
        if self._cache is not None and self._cache[0] == cache_key:
            return self._cache[1]
        Chem, generators = _rdkit()
        generator = generators.GetMorganGenerator(radius=self.radius, fpSize=self.bits)
        fingerprint = generator.GetSparseFingerprint if self.sparse else generator.GetFingerprint
        prints: Dict[int, Fingerprint] = {}
        missing: List[int] = []
        unparsable: List[int] = []
        ordered: List[Tuple[int, int, Fingerprint]] = []
        for i, value in enumerate(values):
            molecule = Chem.MolFromSmiles(value) if value else None
            if molecule is None:
                missing.append(i)
                if value:
                    unparsable.append(i)
                continue
            fp = fingerprint(standardise(Chem, molecule))
            prints[i] = fp
            ordered.append((fp.GetNumOnBits(), i, fp))
        ordered.sort(key=lambda item: (item[0], item[1]))
        counts = [item[0] for item in ordered]
        indices = [item[1] for item in ordered]
        fps = [item[2] for item in ordered]
        cached = (prints, missing, unparsable, counts, indices, fps)
        self._cache = (cache_key, cached)
        return cached

    def _fingerprints(
        self, values: Sequence[Optional[str]]
    ) -> Tuple[Dict[int, Fingerprint], List[int], List[int]]:
        prints, missing, unparsable, _counts, _indices, _fps = self._prepared(values)
        return prints, missing, unparsable

    def pairs_above(
        self,
        values: Sequence[Optional[str]],
        kind: str,
        threshold: float,
        *,
        max_pairs: int = DEFAULT_MAX_PAIRS,
    ) -> SimilarityResult:
        from rdkit import DataStructs

        _prints, missing, unparsable, counts, indices, fps = self._prepared(values)
        collector = PairCollector(self.name, threshold, max_pairs)
        total = len(fps)
        bulk = DataStructs.BulkTanimotoSimilarity
        use_bound = threshold > 0.0
        for position in range(total - 1):
            c_i = counts[position]
            start = position + 1
            if use_bound:
                if c_i == 0:
                    continue
                max_count = c_i / threshold
                if max_count >= counts[-1]:
                    stop = total
                else:
                    stop = bisect.bisect_right(counts, math.floor(max_count), lo=start)
                    while stop < total and c_i / counts[stop] >= threshold:
                        stop += 1
                if stop <= start:
                    continue
            else:
                stop = total
            i = indices[position]
            sims = bulk(fps[position], fps[start:stop])
            for offset, sim in enumerate(sims):
                if sim >= threshold:
                    j = indices[start + offset]
                    if i < j:
                        collector.add(i, j, sim)
                    else:
                        collector.add(j, i, sim)
        notes = [
            "Morgan/ECFP fingerprints of the desalted, neutral molecule, compared by Tanimoto; "
            "exact, pruned by the Swamidass-Baldi popcount bound"
        ]
        params: Dict[str, object] = {"radius": self.radius}
        if self.sparse:
            params["representation"] = "sparse Morgan bits"
            notes.append("uses sparse Morgan bit identifiers without folding into a fixed-width fingerprint")
        else:
            params["bits"] = self.bits
        if unparsable:
            notes.append(f"{len(unparsable)} entities hold SMILES that RDKit could not parse")
        absent = len(missing) - len(unparsable)
        if absent:
            notes.append(f"{absent} entities have no SMILES at all and are treated as unrelated")
        return SimilarityResult(
            backend=self.name,
            backend_version=self.version(),
            metric=self.metric,
            exactness=EXACT,
            threshold=threshold,
            pairs=collector.finish(),
            missing=list(missing),
            unparsable=list(unparsable),
            notes=notes,
            params=params,
        )

    def nearest(
        self,
        values: Sequence[Optional[str]],
        kind: str,
        queries: Sequence[int],
        targets: Sequence[int],
        order: Optional[Sequence[str]] = None,
    ) -> Dict[int, Optional[Neighbour]]:
        from rdkit import DataStructs

        prints, _missing, _unparsable, _counts, _indices, _fps = self._prepared(values)
        key = (lambda index: str(order[index])) if order is not None else (lambda index: index)
        target_list = [
            i for i in sorted(set(int(t) for t in targets), key=key) if i in prints
        ]
        target_fps = [prints[i] for i in target_list]
        target_pos = {i: position for position, i in enumerate(target_list)}
        bulk = DataStructs.BulkTanimotoSimilarity
        out: Dict[int, Optional[Neighbour]] = {}
        for raw in queries:
            query = int(raw)
            out[query] = None
            query_fp = prints.get(query)
            if query_fp is None or not target_list:
                continue
            self_pos = target_pos.get(query)
            if len(target_list) == 1 and self_pos is not None:
                continue
            sims = bulk(query_fp, target_fps)
            best_pos = -1
            best_sim = -1.0
            for position, sim in enumerate(sims):
                if position == self_pos:
                    continue
                if sim > best_sim:
                    best_sim = sim
                    best_pos = position
            if best_pos >= 0:
                out[query] = Neighbour(index=target_list[best_pos], similarity=float(best_sim))
        return out


@register("sparse_tanimoto")
class SparseMorganTanimoto(MorganTanimoto):
    name = "sparse_tanimoto"
    policy_params: ClassVar[Mapping[str, BackendParameter]] = {"radius": (int, 0, 8)}
    sparse = True

    def __init__(self, radius: int = RADIUS_DEFAULT):
        super().__init__(radius=radius)


@register("canonical_smiles")
class CanonicalSmiles(_ChemBackend):
    name = "canonical_smiles"
    metric = "canonical_smiles"
    exactness = EXACT
    emits = "classes"

    def __init__(self) -> None:
        self._cache: Optional[
            Tuple[Tuple[Optional[str], ...], Tuple[List[Optional[str]], List[int], List[int]]]
        ] = None

    def _canonical(
        self, values: Sequence[Optional[str]]
    ) -> Tuple[List[Optional[str]], List[int], List[int]]:
        cache_key = tuple(values)
        if self._cache is not None and self._cache[0] == cache_key:
            return self._cache[1]
        Chem, _generators = _rdkit()
        out: List[Optional[str]] = []
        missing: List[int] = []
        unparsable: List[int] = []
        for i, value in enumerate(values):
            molecule = Chem.MolFromSmiles(value) if value else None
            if molecule is None:
                out.append(None)
                missing.append(i)
                if value:
                    unparsable.append(i)
                continue
            out.append(Chem.MolToSmiles(standardise(Chem, molecule), canonical=True))
        cached = (out, missing, unparsable)
        self._cache = (cache_key, cached)
        return cached

    def pairs_above(
        self,
        values: Sequence[Optional[str]],
        kind: str,
        threshold: float,
        *,
        max_pairs: int = DEFAULT_MAX_PAIRS,
    ) -> SimilarityResult:
        canonical, missing, unparsable = self._canonical(values)
        groups: List[Optional[str]] = list(canonical)
        distinct = len({value for value in canonical if value})
        notes = [
            "compares RDKit canonical SMILES of the desalted, neutral molecule, so a salt and "
            "its parent and two spellings of one molecule are the same compound, while "
            "enantiomers are not. A counterion outside RDKit's salt dictionary that outweighs "
            "the drug is kept instead, which separates that pair rather than merging a wrong one"
        ]
        if unparsable:
            notes.append(f"{len(unparsable)} entities hold SMILES that RDKit could not parse")
        return SimilarityResult(
            backend=self.name,
            backend_version=self.version(),
            metric=self.metric,
            exactness=EXACT,
            threshold=threshold,
            groups=groups,
            missing=list(missing),
            unparsable=list(unparsable),
            notes=notes,
            params={"distinct_compounds": distinct},
        )

    def nearest(
        self,
        values: Sequence[Optional[str]],
        kind: str,
        queries: Sequence[int],
        targets: Sequence[int],
        order: Optional[Sequence[str]] = None,
    ) -> Dict[int, Optional[Neighbour]]:
        canonical, _missing, _unparsable = self._canonical(values)
        key = (lambda index: str(order[index])) if order is not None else (lambda index: index)
        lookup: Dict[str, int] = {}
        for i in sorted(set(int(t) for t in targets), key=key):
            label = canonical[i]
            if label:
                lookup.setdefault(label, i)
        out: Dict[int, Optional[Neighbour]] = {}
        for raw in queries:
            query = int(raw)
            label = canonical[query]
            match = lookup.get(label) if label else None
            out[query] = Neighbour(index=match, similarity=1.0) if match is not None and match != query else None
        return out


@register("ring_systems")
class RingSystems(_ChemBackend):
    name = "ring_systems"
    metric = "ring_systems"
    exactness = EXACT
    emits = "classes"

    def __init__(self) -> None:
        self._cache: Optional[
            Tuple[Tuple[Optional[str], ...], Tuple[List[Optional[str]], List[int], List[int]]]
        ] = None

    def _scaffolds(
        self, values: Sequence[Optional[str]]
    ) -> Tuple[List[Optional[str]], List[int], List[int]]:
        cache_key = tuple(values)
        if self._cache is not None and self._cache[0] == cache_key:
            return self._cache[1]
        Chem, _generators = _rdkit()
        out: List[Optional[str]] = []
        missing: List[int] = []
        unparsable: List[int] = []
        for i, value in enumerate(values):
            molecule = Chem.MolFromSmiles(value) if value else None
            if molecule is None:
                out.append(None)
                missing.append(i)
                if value:
                    unparsable.append(i)
                continue
            try:
                framework = ring_systems(Chem, molecule)
            except Exception as exc:
                raise BackendFailed(
                    f"could not extract ring systems from {value!r}",
                    remedy=(
                        "This is a bug in splitproof's framework reduction, not in your data. "
                        "Please report the SMILES."
                    ),
                    details={"backend": self.name, "smiles": value, "reason": str(exc)},
                ) from exc
            out.append(framework)
            if framework is None:
                missing.append(i)
        cached = (out, missing, unparsable)
        self._cache = (cache_key, cached)
        return cached

    def pairs_above(
        self,
        values: Sequence[Optional[str]],
        kind: str,
        threshold: float,
        *,
        max_pairs: int = DEFAULT_MAX_PAIRS,
    ) -> SimilarityResult:
        scaffolds, missing, unparsable = self._scaffolds(values)
        buckets: Dict[str, List[int]] = {}
        for i, scaffold in enumerate(scaffolds):
            if scaffold:
                buckets.setdefault(scaffold, []).append(i)
        groups: List[Optional[str]] = [None] * len(values)
        for label, members in buckets.items():
            for member in members:
                groups[member] = label
        notes = [
            "molecules sharing the same set of ring systems form an equivalence class, so no "
            "pairwise edge list is ever built; linkers between ring systems are not part of the "
            "key, so this groups more widely than a Bemis-Murcko scaffold"
        ]
        if unparsable:
            notes.append(f"{len(unparsable)} entities hold SMILES that RDKit could not parse")
        acyclic = len(missing) - len(unparsable)
        if acyclic:
            notes.append(
                f"{acyclic} entities have no ring system, so no framework, and are treated "
                "as unrelated"
            )
        return SimilarityResult(
            backend=self.name,
            backend_version=self.version(),
            metric=self.metric,
            exactness=EXACT,
            threshold=threshold,
            groups=groups,
            missing=list(missing),
            unparsable=list(unparsable),
            notes=notes,
            params={"distinct_ring_system_sets": len(buckets)},
        )

    def nearest(
        self,
        values: Sequence[Optional[str]],
        kind: str,
        queries: Sequence[int],
        targets: Sequence[int],
        order: Optional[Sequence[str]] = None,
    ) -> Dict[int, Optional[Neighbour]]:
        scaffolds, _missing, _unparsable = self._scaffolds(values)
        key = (lambda index: str(order[index])) if order is not None else (lambda index: index)
        lookup: Dict[str, int] = {}
        for i in sorted(set(int(t) for t in targets), key=key):
            scaffold = scaffolds[i]
            if scaffold:
                lookup.setdefault(scaffold, i)
        out: Dict[int, Optional[Neighbour]] = {}
        for raw in queries:
            query = int(raw)
            scaffold = scaffolds[query]
            match = lookup.get(scaffold) if scaffold else None
            out[query] = Neighbour(index=match, similarity=1.0) if match is not None and match != query else None
        return out
