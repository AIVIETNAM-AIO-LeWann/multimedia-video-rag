"""Bayesian relevance feedback in the style of SOMHunter (experimental).

The user is shown a list, marks some items as relevant ("liked") and the rest of the list counts
as the alternatives that were passed over. If keyframe i were the target, the chance that the
user picks p among the displayed items D is

    P(p | i, D) = exp(-d(i, p) / sigma) / sum over o in D of exp(-d(i, o) / sigma)

with d the distance between keyframes. Keyframes that look like the picked item and unlike the
others it was chosen from keep their score; the others lose it. The scores multiply over liked
items and over rounds, so in the log domain used here the terms add up:

    evidence'(i) = evidence(i) + sum over rounds, liked p of log P(p | i, D)

d(i, x) = sum over encoders of w_m * (1 - cosine), so both encoders vote, weighted like the
search. The distances are computed for the ``pool`` best keyframes only (the corpus has ~3e5, a
round with 100 displayed items would need 100 matrix-vector products over all of it); the others
cannot enter the new list.

The state is the list of rounds, which the caller keeps (the server is stateless).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

MODULES = ("siglip", "beit3")
MAX_ROUNDS = 10
MAX_ROWS = 500  # per round


def check_rounds(rounds: Sequence[Mapping], n_frames: int) -> list[tuple[list[int], list[int]]]:
    """Validated (liked rows, displayed rows) of every round; liked rows are also displayed."""
    if len(rounds) > MAX_ROUNDS:
        raise ValueError(f"at most {MAX_ROUNDS} rounds")
    checked = []
    for number, entry in enumerate(rounds, start=1):
        try:
            liked = sorted({int(r) for r in entry.get("liked", [])})
            shown = sorted({int(r) for r in entry.get("shown", [])} | set(liked))
        except (TypeError, ValueError, AttributeError) as error:
            raise ValueError(f"round {number}: liked and shown must be lists of rows") from error
        if len(shown) > MAX_ROWS:
            raise ValueError(f"round {number}: at most {MAX_ROWS} displayed rows")
        if shown and not 0 <= shown[0] <= shown[-1] < n_frames:
            raise ValueError(f"round {number}: rows must be in 0..{n_frames - 1}")
        checked.append((liked, shown))
    return checked


def bayes_feedback(
    matrices: Mapping[str, np.ndarray],
    evidence: np.ndarray,
    rounds: Sequence[Mapping],
    *,
    weight_siglip: float = 0.5,
    pool: int = 5000,
    sigma: float = 0.15,
) -> np.ndarray:
    """``evidence`` updated by the feedback of ``rounds``.

    Keyframes outside the pool score below every pool keyframe.

    ``rounds``: dicts with ``liked`` (rows the user marked) and ``shown`` (rows displayed).
    """
    if not 0.0 <= weight_siglip <= 1.0:
        raise ValueError("weight_siglip must be in [0, 1]")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    evidence = np.asarray(evidence, dtype=np.float32)
    n = len(evidence)
    checked = [(liked, shown) for liked, shown in check_rounds(rounds, n) if liked]
    top = np.argpartition(-evidence, min(pool, n) - 1)[: min(pool, n)]
    weights = {"siglip": weight_siglip, "beit3": 1.0 - weight_siglip}
    candidates = {m: np.asarray(matrices[m][top], dtype=np.float32) for m in MODULES}
    log_prior = np.zeros(len(top))
    for liked, shown in checked:
        # distance of every candidate to every displayed item, both encoders voting
        dist = np.zeros((len(top), len(shown)))
        for module in MODULES:
            vectors = np.asarray(matrices[module][shown], dtype=np.float32)
            dist += weights[module] * (1.0 - candidates[module] @ vectors.T)
        logits = -dist / sigma
        peak = logits.max(axis=1, keepdims=True)
        log_den = peak[:, 0] + np.log(np.exp(logits - peak).sum(axis=1))
        for p in liked:
            log_prior += logits[:, shown.index(p)] - log_den
    pooled = evidence[top] + log_prior.astype(np.float32)
    # The log prior can push pool keyframes below the old minimum; keyframes outside the pool
    # must still rank last, or the whole corpus ties and the first video wins.
    updated = np.full(n, float(pooled.min()) - 1.0, dtype=np.float32)
    updated[top] = pooled
    return updated
