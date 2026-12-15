"""Dock the best molecules that are not near-copies of each other, plus a sample of weaker ones.

Greedy selection spends the budget on the most repetitive part of the pool and never labels a
molecule the surrogate scores low, so it cannot find out where the surrogate is wrong. This
selector splits the round in two:

1. Diverse greedy (``diverse_fraction`` of the docks). Walk down the ranking and take each
   molecule unless its similarity to one already taken is at or above ``similarity_limit``.
2. Stratified (the rest). Below the lowest predicted value taken in step 1, cut the pool into
   bands of predicted value and draw the same number at random from each.

Because the draws within a band are uniform, the hit rate of a band's docked molecules estimates
the hit rate of the whole band, including the hits the surrogate missed.

The banding value is whatever the acquisition's ``predicted_value()`` returns, so its scale, and
with it the band edges, differ by surrogate: pProp for the MiniMol UCB, the GP posterior mean for
the BoTorch acquisitions.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from activelearning.selector.selector import Selector
from activelearning.utils.types import Candidate, Observation

_logger = logging.getLogger(__name__)

_FINGERPRINT_RADIUS, _FINGERPRINT_BITS = 2, 2048

#: Values of the ``selection_part`` column, besides the bands' own names.
DIVERSE, FILL, ALREADY_QUERIED = "diverse", "fill", "already_queried"


class DiverseStratifiedSelector(Selector):
    """Diverse greedy picks plus a random sample from bands of lower predicted value.

    Needs an acquisition with ``predicted_value(candidates)`` and candidates whose ``x`` is a
    SMILES string. Every candidate must cost the same.

    If a band holds fewer molecules than its share, the other bands take up the difference. Docks
    that neither part can place go to the best remaining molecules, whatever their similarity, so
    the round's budget is always used if the pool is large enough.

    Parameters
    ----------
    diverse_fraction : float
        Share of the round's docks given to diverse greedy, in ``(0, 1]``.
    similarity_limit : float
        Tanimoto similarity (Morgan radius 2, 2,048 bits) at which a molecule counts as a
        near-copy of one already picked this round, in ``(0, 1]``. Earlier rounds are not compared.
    band_edges : Sequence[float]
        Increasing lower edges of the bands, on the acquisition's predicted-value scale. Each
        band ends at the next edge and the last at the diverse part's lowest pick, which also
        cuts short any band it falls in. Molecules below the first edge are not sampled.
    seed : int
        Seed of the band draws. Each round draws differently, and a continued run draws the same.
    skip_observed : bool
        Leave out candidates already observed or already sent to the oracle.
    """

    def __init__(
        self,
        diverse_fraction: float = 0.7,
        similarity_limit: float = 0.7,
        band_edges: Sequence[float] = (1.0, 2.0, 3.0),
        seed: int = 42,
        skip_observed: bool = True,
    ) -> None:
        if not 0.0 < diverse_fraction <= 1.0:
            raise ValueError(f"diverse_fraction must be in (0, 1], got {diverse_fraction!r}.")
        if not 0.0 < similarity_limit <= 1.0:
            raise ValueError(f"similarity_limit must be in (0, 1], got {similarity_limit!r}.")
        edges = tuple(float(edge) for edge in band_edges)
        if not edges or not np.isfinite(edges).all() or any(np.diff(edges) <= 0):
            raise ValueError(f"band_edges must be finite and increasing, got {band_edges!r}.")
        self.diverse_fraction = float(diverse_fraction)
        self.similarity_limit = float(similarity_limit)
        self.band_edges = edges
        self.seed = int(seed)
        self.skip_observed = skip_observed

    def __call__(
        self,
        candidates: Sequence[Candidate],
        acquisition: Any | None = None,
        cost_fn: Callable[[Sequence[Candidate]], list[float]] | None = None,
        round_budget: float | None = None,
        observations: Sequence[Observation] | None = None,
        attempted: Sequence[Candidate] | None = None,
    ) -> list[Candidate]:
        """Return the diverse picks, best first, followed by each band's draws.

        Raises
        ------
        ValueError
            If the acquisition, costs or budget are missing, or the costs are not all equal.
        TypeError
            If the acquisition cannot predict a value to band by.
        """
        self._clear_selection_scores()
        if acquisition is None or cost_fn is None or round_budget is None:
            raise ValueError(
                "DiverseStratifiedSelector needs an acquisition, a cost function and a budget."
            )
        if not callable(getattr(acquisition, "predicted_value", None)):
            raise TypeError(
                "DiverseStratifiedSelector needs an acquisition with predicted_value(); got "
                f"{type(acquisition).__name__}."
            )
        if not candidates:
            return []
        docks = _affordable(list(cost_fn(candidates)), round_budget)
        scores = np.asarray(acquisition.score(candidates), dtype=float)
        values = np.asarray(acquisition.predicted_value(candidates), dtype=float)
        if not len(scores) == len(values) == len(candidates):
            raise ValueError("Scores and predicted values must match the candidate pool.")

        excluded = (
            self._excluded_pool_indices(candidates, observations, attempted)
            if self.skip_observed
            else set()
        )
        part = np.full(len(candidates), "", dtype=object)
        part[list(excluded)] = ALREADY_QUERIED
        # A molecule the surrogate could not featurize has no prediction to act on.
        free = np.isfinite(values) & np.isfinite(scores) & (part == "")
        ranked = np.argsort(-scores, kind="stable")
        ranked = ranked[free[ranked]]
        docks = min(docks, len(ranked))

        picks = self._diverse(candidates, ranked, round(docks * self.diverse_fraction))
        part[picks] = DIVERSE
        selected = list(picks)
        if len(picks):
            # A fresh stream per round that a continued run reproduces.
            rng = np.random.default_rng([self.seed, len(attempted or ())])
            bands = self._bands(values, free & (part == ""), float(values[picks].min()))
            counts = _share_out(docks - len(picks), [len(members) for _, members in bands])
            for (name, members), count in zip(bands, counts):
                drawn = rng.choice(members, count, replace=False)
                part[drawn] = name
                selected.extend(drawn)
                _logger.info("Band %s: drew %d of %d molecules.", name, count, len(members))
        missing = docks - len(selected)
        if missing:
            rest = ranked[part[ranked] == ""][:missing]
            part[rest] = FILL
            selected.extend(rest)
            _logger.warning(
                "%d dock(s) could not be placed by the similarity limit and the bands; they went "
                "to the best remaining molecules.",
                missing,
            )
        if len(picks):
            _logger.info(
                "Selected %d molecule(s): %d diverse down to predicted value %.3f, %d from bands, "
                "%d to fill.",
                len(selected), len(picks), values[picks].min(),
                len(selected) - len(picks) - missing, missing,
            )
        selected = [int(index) for index in selected]
        if selected:
            self._record_selection_scores(
                scores,
                scores,
                selected,
                pool_columns={
                    "predicted_value": tuple(float(value) for value in values),
                    "selection_part": tuple(part.tolist()),
                },
            )
        return [candidates[index] for index in selected]

    def _diverse(
        self, candidates: Sequence[Candidate], ranked: np.ndarray, count: int
    ) -> np.ndarray:
        """Return up to ``count`` pool positions, best first, none a near-copy of another."""
        if not count:
            return np.empty(0, dtype=int)
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator
        from rdkit.SimDivFilters.rdSimDivPickers import LeaderPicker

        generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=_FINGERPRINT_RADIUS, fpSize=_FINGERPRINT_BITS
        )
        fingerprints = []
        for index in ranked:
            molecule = Chem.MolFromSmiles(str(candidates[index].x))
            if molecule is None:
                raise ValueError(f"Cannot parse the candidate {candidates[index].x!r}.")
            fingerprints.append(generator.GetFingerprint(molecule))
        # Takes the first molecule not yet ruled out, then rules out everything within the
        # distance of it. The list is best first, so that is the walk down the ranking.
        picks = LeaderPicker().LazyBitVectorPick(
            fingerprints,
            len(fingerprints),
            1.0 - self.similarity_limit,
            count,
            numThreads=len(os.sched_getaffinity(0)),
        )
        return ranked[np.asarray(list(picks), dtype=int)]

    def _bands(
        self, values: np.ndarray, available: np.ndarray, cutoff: float
    ) -> list[tuple[str, np.ndarray]]:
        """Return each band's name and the available pool positions in it."""
        bands = []
        for low, high in zip(self.band_edges, (*self.band_edges[1:], np.inf)):
            top = min(high, cutoff)
            if top > low:
                name = f"band_{low:g}_to_{'cutoff' if cutoff < high else f'{high:g}'}"
                bands.append(
                    (name, np.flatnonzero(available & (values >= low) & (values < top)))
                )
        return bands


def _affordable(costs: list[float], budget: float) -> int:
    """Return how many candidates the budget buys at their one common cost."""
    if min(costs) != max(costs) or not costs[0] > 0:
        raise ValueError("DiverseStratifiedSelector needs one positive cost for all candidates.")
    return int(budget / costs[0] + 1e-9)


def _share_out(total: int, sizes: list[int]) -> list[int]:
    """Split ``total`` as evenly as the sizes allow; the highest band takes a remainder first."""
    counts = [0] * len(sizes)
    while total > 0 and (open_bands := [i for i, n in enumerate(sizes) if counts[i] < n]):
        share, extra = divmod(total, len(open_bands))
        for position, i in enumerate(reversed(open_bands)):
            added = min(share + (position < extra), sizes[i] - counts[i])
            counts[i] += added
            total -= added
    return counts
