"""Architecture v2: moment search on calibrated evidence (experimental).

Plan: docs/plans/architecture-v2.md.

Blocks (numbers as in the plan; the math is in docs/research/foundations.md, section 4):

[1] Calibrated evidence. For a text u and each encoder, the cosine scores of the whole corpus become
    z = (s - mean) / sd (exact at N = 335k; ``robust`` uses median / 1.4826 MAD). Optionally the
    per-keyframe hub offset is subtracted. The two encoders are fused, E = w z_S + (1 - w) z_B, and
    E is standardised again over the corpus, so every threshold below is in units of the noise sd.
[2] Shot evidence and moment proposals. A shot scores the max of its keyframes (one relevant
    keyframe among ~3 at high SNR, foundations 4.7). Consecutive shots of one video whose score
    exceeds the expected noise maximum of that video, tau(n) for n shots, merge into one moment
    (watershed); every other shot is a moment on its own. With ``contrast`` (lambda_c) a moment
    also earns lambda_c x (mean shot score inside - mean of the ``contrast_shots`` shots on each
    side outside), the static score of TFVTG: a moment must stand out from its surroundings.
[3] Ordered parts. A query split into parts q_1..q_m (``structure``: "rules" = the rule-based split,
    "llm" = Gemini's whole caption and parts from ``llm_structure``, falling back to the rules for a
    query that is not cached and cannot be sent) is aligned per video
    over shots with ``alignment.align``: part j at shot s earns S_j(s) - tau(n), so pure noise has a
    negative mean and long videos gain nothing from having more shots (length correction,
    foundations 4.6); a part with no positive evidence is skipped (earns 0); gaps cost ``lam`` per
    second. The moment spans the assigned shots; its score adds the whole query's best shot inside.
    ``window`` (W_max, seconds) forbids more than that time between two consecutive parts;
    ``forward`` ranks the videos by the log-sum-exp (forward algorithm) of all their ordered
    paths instead of their best path (the span still comes from the best path).
[4] Moment ranking. Moments are disjoint, so listing each once in score order is the greedy (and
    here exact) coverage-optimal list (foundations 4.1, 4.8); a moment is shown by its keyframe of
    highest whole-query evidence. Multi-part moments and the whole-query moments that do not
    overlap them share one list, in score order.
[5] Score-space pseudo-relevance feedback, only when the top moment clears the corpus noise
    maximum sqrt(2 ln N) (about 5 sd): the image vectors of the top ``prf_top`` representatives are
    averaged with alpha-QE weights (evidence^3) per encoder, the corpus is scored image-to-image,
    standardised and fused like [1], and E' = E + prf_beta * z_prf (foundations 4.5: expand in score
    space, not in embedding space, because of the modality gap).
[6] Boundaries. A moment runs from the first keyframe of its first shot to the last keyframe of its
    last shot. With ``refine`` the start moves to the keyframe of the first shot where the
    whole-query evidence rises most (and the end to the one of the last shot where it falls most),
    never past the representative keyframe: the dynamic score of TFVTG.
[7] Interaction. ``search_anchored``: the user picks a keyframe as anchor and the parts are aligned
    inside that video only, with the part that matches the anchor best pinned to its shot (the
    search from a chosen frame of the two seed papers). ``search_feedback``: Bayesian relevance
    feedback (``feedback.py``) from the keyframes the user marked in the displayed list.

Methods (``V2_METHODS``) add one block at a time, for blind A/B comparison:
``v2-z`` ([1], keyframes, one per shot), ``v2-moment`` ([1][2][4][6]), ``v2-parts`` (+[3]),
``v2-prf`` (+[5]), ``v2-llm`` (``v2-parts`` with Gemini's structure), ``v2-full`` (``v2-parts`` with
contrast, window and boundary refinement; the Demo default), ``v2-full-prf`` (+[5]) and
``v2-forward`` (``v2-full`` ranking videos by the forward score). Defaults are reasoned, not tuned
(no labels): w = 0.5, lam = 0.01 / s, prf_top = 5, prf_beta = 0.5, lambda_c = 0.5, W_max = 300 s
(the longest gap between two parts that MERVIN keeps).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from statistics import NormalDist

import numpy as np

from multimedia_video_rag.retrieval.alignment import align, forward_scores
from multimedia_video_rag.retrieval.calibration import robust_z, shot_starts
from multimedia_video_rag.retrieval.feedback import bayes_feedback
from multimedia_video_rag.retrieval.llm_structure import GeminiStructurer
from multimedia_video_rag.retrieval.query_structure import ParsedQuery, parse_query, structure
from multimedia_video_rag.retrieval.query_vectors import VectorSource, normalize_text
from multimedia_video_rag.retrieval.search import RetrievalIndex
from multimedia_video_rag.retrieval.system import MODULES, DenseScorer

PIN = 1e6  # bonus that forces the pinned part of an anchored search onto the anchor's shot


@dataclass(frozen=True)
class V2Config:
    weight_siglip: float = 0.5
    normalisation: str = "z"  # "z" (mean / sd) or "robust" (median / MAD)
    hub: bool = False
    unit: str = "moment"  # "keyframe" (one per shot) or "moment"
    parts: bool = False  # [3] align the query's ordered parts
    structure: str = "rules"  # "rules" or "llm" (Gemini; needs a structurer)
    lam: float = 0.01  # gap cost per second between consecutive parts, in noise sd
    window: float | None = None  # [3] W_max: most seconds between two consecutive parts
    forward: bool = False  # [3] rank videos by the forward (log-sum-exp) score of their paths
    contrast: float = 0.0  # [2] lambda_c, weight of the inside-minus-outside score of a moment
    contrast_shots: int = 3  # [2] shots on each side that make up "outside"
    refine: bool = False  # [6] move start and end inside the first and last shot
    feedback_pool: int = 5000  # [7] keyframes the Bayesian feedback can re-rank
    feedback_sigma: float = 0.15  # [7] temperature of the feedback distances (1 - cosine)
    prf: bool = False  # [5]
    prf_top: int = 5
    prf_beta: float = 0.5
    limit: int = 100
    collapse_shots: bool = True  # only for unit == "keyframe"


V2_METHODS: dict[str, V2Config] = {
    "v2-z": V2Config(unit="keyframe"),
    "v2-moment": V2Config(),
    "v2-parts": V2Config(parts=True),
    "v2-prf": V2Config(parts=True, prf=True),
    "v2-llm": V2Config(parts=True, structure="llm"),
    "v2-full": V2Config(parts=True, contrast=0.5, window=300.0, refine=True),
    "v2-full-prf": V2Config(parts=True, contrast=0.5, window=300.0, refine=True, prf=True),
    "v2-forward": V2Config(parts=True, contrast=0.5, window=300.0, refine=True, forward=True),
}


def expected_noise_max(n: int) -> float:
    """E[max of n iid N(0,1)], Blom's approximation Phi^-1((n - 0.375) / (n + 0.25)); 0 if n < 2."""
    if n < 2:
        return 0.0
    return max(0.0, NormalDist().inv_cdf((n - 0.375) / (n + 0.25)))


def standardise(values: np.ndarray, normalisation: str = "z") -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if normalisation == "robust":
        return robust_z(values)
    return (values - values.mean()) / max(float(values.std()), 1e-6)


@dataclass(frozen=True)
class Moment:
    video: int  # video code
    first_shot: int  # shot numbers (positions in the shot arrays)
    last_shot: int
    score: float
    representative: int  # frame row
    parts: tuple[int, ...] = ()  # part indices assigned inside, for multi-part moments


@dataclass
class V2Result:
    frame_rows: list[int]
    moments: list[Moment]
    parts: tuple[str, ...]
    prf_applied: bool
    spans: list[tuple[float, float]]  # [6] start/end seconds of each listed moment
    whole: str = ""  # the whole-query text that was encoded


class MomentSearcher:
    def __init__(
        self,
        index: RetrievalIndex,
        scorer: DenseScorer,
        vectors: VectorSource,
        config: V2Config | None = None,
        hub: Mapping[str, np.ndarray] | None = None,
        structurer: GeminiStructurer | None = None,
    ) -> None:
        self.config = config or V2Config()
        self.structurer = structurer
        if self.config.hub and hub is None:
            raise ValueError("hub correction needs hub statistics (scripts/build_hub_stats.py)")
        self.index, self.scorer, self.vectors = index, scorer, vectors
        self.hub = hub if self.config.hub else None
        codes = index.video_codes
        self.times = index.frames["timestamp_sec"].to_numpy()
        self.starts = shot_starts(codes, index.shot_ids)  # first row of each shot
        self.ends = np.append(self.starts[1:], len(codes))
        self.shot_video = codes[self.starts]
        self.video_codes = codes
        self.shot_of_row = np.repeat(np.arange(len(self.starts)), self.ends - self.starts)
        video_first = np.flatnonzero(np.diff(self.shot_video, prepend=-1))
        shots_per_video = np.diff(np.append(video_first, len(self.starts)))
        self.tau = np.repeat([expected_noise_max(int(n)) for n in shots_per_video], shots_per_video)
        self.n_frames = len(codes)

    # ---- query texts ----------------------------------------------------------------------

    def structure(self, query: ParsedQuery) -> tuple[str, tuple[str, ...]]:
        """(whole query, ordered parts); parts are empty unless the config aligns parts."""
        whole = normalize_text(query.description)
        parts: tuple[str, ...] = ()
        if self.config.structure == "llm" and self.structurer is not None:
            try:
                found = self.structurer.structure(query.description)
                whole, parts = found.whole, found.parts
            except (ValueError, RuntimeError):
                parts = ()  # not cached and not sendable: fall back to the rules
        if not self.config.parts:
            return whole, ()
        if not parts:
            parts = tuple(normalize_text(p) for p in structure(query).events)
        return whole, parts if len(parts) >= 2 else ()

    def texts_for(self, query: ParsedQuery) -> list[str]:
        whole, parts = self.structure(query)
        return list(dict.fromkeys([whole, *parts]))

    # ---- [1] evidence ---------------------------------------------------------------------

    def _fuse(self, per_encoder: Mapping[str, np.ndarray]) -> np.ndarray:
        w = self.config.weight_siglip
        fused = w * per_encoder["siglip"] + (1.0 - w) * per_encoder["beit3"]
        return standardise(fused)

    def evidence(self, vectors: Mapping[str, np.ndarray]) -> np.ndarray:
        zs = {}
        for m in MODULES:
            z = standardise(self.scorer.scores(m, vectors[m]), self.config.normalisation)
            if self.hub is not None:
                z = z - self.hub[m]
            zs[m] = z
        return self._fuse(zs)

    # ---- [2] shots and moments ------------------------------------------------------------

    def shot_scores(self, evidence: np.ndarray) -> np.ndarray:
        return np.maximum.reduceat(evidence, self.starts)

    def _best_row(self, evidence: np.ndarray, first_shot: int, last_shot: int) -> int:
        rows = np.arange(self.starts[first_shot], self.ends[last_shot])
        return int(rows[np.argmax(evidence[rows])])

    def _contrast(self, shots: np.ndarray, first: int, last: int) -> float:
        """TFVTG static score: mean shot score inside the moment minus just outside it."""
        k = self.config.contrast_shots
        video = self.shot_video[first]
        around = [
            s
            for s in (
                *range(max(0, first - k), first),
                *range(last + 1, min(len(shots), last + 1 + k)),
            )
            if self.shot_video[s] == video
        ]
        if not around:
            return 0.0
        return float(shots[first : last + 1].mean() - shots[around].mean())

    def _moment_score(self, shots: np.ndarray, first: int, last: int) -> float:
        score = float(shots[first : last + 1].max())
        if self.config.contrast:
            score += self.config.contrast * self._contrast(shots, first, last)
        return score

    def moments(self, evidence: np.ndarray, count: int | None = None) -> list[Moment]:
        """Watershed moments over shots: consecutive above-noise shots of one video merge.

        Every merged run is returned; of the remaining single shots only the ``count`` best
        (default 5 x limit) are, since a list never needs more.
        """
        count = 5 * self.config.limit if count is None else count
        shots = self.shot_scores(evidence)
        above = shots > self.tau
        same_video = np.concatenate([[False], self.shot_video[1:] == self.shot_video[:-1]])
        starts_run = above & ~(np.concatenate([[False], above[:-1]]) & same_video)
        moments = []
        in_run = np.zeros(len(shots), dtype=bool)
        for s in np.flatnonzero(starts_run):
            e = s
            while e + 1 < len(shots) and above[e + 1] and same_video[e + 1]:
                e += 1
            in_run[s : e + 1] = True
            moments.append(
                Moment(
                    int(self.shot_video[s]),
                    int(s),
                    int(e),
                    self._moment_score(shots, int(s), int(e)),
                    self._best_row(evidence, s, e),
                )
            )
        rest = np.flatnonzero(~in_run)
        if len(rest) > count:
            rest = rest[np.argpartition(-shots[rest], count - 1)[:count]]
        for s in rest:
            moments.append(
                Moment(
                    int(self.shot_video[s]),
                    int(s),
                    int(s),
                    self._moment_score(shots, int(s), int(s)),
                    self._best_row(evidence, s, s),
                )
            )
        return moments

    # ---- [3] ordered parts ----------------------------------------------------------------

    def part_moments(self, whole: np.ndarray, parts: Sequence[np.ndarray]) -> list[Moment]:
        """One moment per video from its best ordered path of parts (videos that assign a part)."""
        whole_shots = self.shot_scores(whole)
        part_shots = [self.shot_scores(p) for p in parts]
        gains = np.vstack([s - self.tau for s in part_shots])
        shot_times = self.times[self.starts]
        options = {"skip": 0.0, "lam": self.config.lam, "window": self.config.window}
        result = align(gains, shot_times, self.shot_video, **options)
        totals = result.video_scores
        if self.config.forward:
            totals = forward_scores(gains, shot_times, self.shot_video, **options)
        moments = []
        for video in np.flatnonzero(result.video_scores > 1e-9):
            path = result.path(int(video))
            total = float(totals[video])
            moment = self._path_moment(int(video), path, part_shots, whole, whole_shots, total)
            if moment is not None:
                moments.append(moment)
        return moments

    def _path_moment(
        self,
        video: int,
        path: Sequence[int],
        part_shots: Sequence[np.ndarray],
        whole: np.ndarray,
        whole_shots: np.ndarray,
        total: float,
    ) -> Moment | None:
        """The moment of a video's path (a shot per part, -1 if skipped); None if all skipped."""
        assigned = [i for i, s in enumerate(path) if s >= 0]
        if not assigned:
            return None
        # A part's scene extends over the neighbouring shots where that part stays above noise.
        first = min(self._extend(part_shots[i], path[i], -1) for i in assigned)
        last = max(self._extend(part_shots[i], path[i], +1) for i in assigned)
        score = total + float(whole_shots[first : last + 1].max())
        row = self._best_row(whole, first, last)
        return Moment(video, first, last, score, row, tuple(assigned))

    def _extend(self, shots: np.ndarray, s: int, step: int) -> int:
        """Farthest shot from ``s`` along ``step`` that stays above noise in the same video."""
        while (
            0 <= s + step < len(shots)
            and self.shot_video[s + step] == self.shot_video[s]
            and shots[s + step] > self.tau[s + step]
        ):
            s += step
        return s

    # ---- [5] feedback ---------------------------------------------------------------------

    def feedback(self, evidence: np.ndarray, top: Sequence[Moment]) -> np.ndarray | None:
        """E + beta * z_prf when the top moment clears the corpus noise maximum, else None."""
        if not top or top[0].score < math.sqrt(2.0 * math.log(self.n_frames)):
            return None
        rows = np.array([m.representative for m in top[: self.config.prf_top]])
        weights = np.clip(evidence[rows], 0.0, None) ** 3
        if weights.sum() <= 0:
            return None
        weights = weights / weights.sum()
        per_encoder = {}
        for m in MODULES:
            matrix = self.scorer.matrices[m]
            centroid = (weights[:, None] * matrix[rows].astype(np.float32)).sum(axis=0)
            centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
            per_encoder[m] = standardise(self.scorer.scores(m, centroid))
        return standardise(evidence + self.config.prf_beta * self._fuse(per_encoder))

    # ---- search ---------------------------------------------------------------------------

    def search(self, text: str, task: str = "kis") -> V2Result:
        return self.search_query(parse_query(text, task))

    def search_query(self, query: ParsedQuery) -> V2Result:
        config = self.config
        whole_text, part_texts = self.structure(query)
        encoded = self.vectors.vectors([whole_text, *part_texts])
        whole = self.evidence(encoded[whole_text])

        if config.unit == "keyframe":
            order = np.argsort(-whole, kind="stable")
            rows, seen = [], set()
            for row in order[: 50 * config.limit]:
                key = int(self.shot_of_row[row])
                if config.collapse_shots and key in seen:
                    continue
                seen.add(key)
                rows.append(int(row))
                if len(rows) == config.limit:
                    break
            return V2Result(rows, [], (), False, [], whole_text)

        listed = self._rank(whole, part_texts, encoded)
        prf_applied = False
        if config.prf:
            refined = self.feedback(whole, listed)
            if refined is not None:
                whole = refined
                listed = self._rank(refined, part_texts, encoded)
                prf_applied = True
        return self._result(listed, part_texts, prf_applied, whole_text, whole)

    # ---- [7] interaction ------------------------------------------------------------------

    def search_anchored(self, text: str, anchor_row: int, task: str = "kis") -> V2Result:
        """The moment of the query around keyframe ``anchor_row``, inside that video only.

        With parts, they are aligned over the video's shots and the part that matches the anchor's
        shot best is pinned to it, so the moment always contains the anchor. Without parts the
        moment is the run of above-noise shots around the anchor. One moment is returned.
        """
        if not 0 <= anchor_row < self.n_frames:
            raise ValueError(f"row {anchor_row} is outside 0..{self.n_frames - 1}")
        whole_text, part_texts = self.structure(parse_query(text, task))
        encoded = self.vectors.vectors([whole_text, *part_texts])
        whole = self.evidence(encoded[whole_text])
        whole_shots = self.shot_scores(whole)
        shot = int(self.shot_of_row[anchor_row])
        video = int(self.shot_video[shot])
        if not part_texts:
            first, last = self._extend(whole_shots, shot, -1), self._extend(whole_shots, shot, +1)
            score = float(whole_shots[first : last + 1].max())
            row = self._best_row(whole, first, last)
            moment = Moment(video, first, last, score, row)
        else:
            part_shots = [self.shot_scores(self.evidence(encoded[t])) for t in part_texts]
            in_video = np.flatnonzero(self.shot_video == video)
            lo, hi = int(in_video[0]), int(in_video[-1])
            gains = np.vstack([s[lo : hi + 1] - self.tau[lo : hi + 1] for s in part_shots])
            pin = int(np.argmax(gains[:, shot - lo]))
            gains[pin, shot - lo] += PIN
            times = self.times[self.starts[lo : hi + 1]]
            result = align(
                gains,
                times,
                np.zeros(hi - lo + 1, dtype=np.int64),
                skip=0.0,
                lam=self.config.lam,
                window=self.config.window,
            )
            path = [s + lo if s >= 0 else -1 for s in result.path(0)]
            total = float(result.video_scores[0]) - PIN
            moment = self._path_moment(video, path, part_shots, whole, whole_shots, total)
        return self._result([moment], part_texts, False, whole_text, whole)

    def search_feedback(self, text: str, rounds: Sequence[Mapping], task: str = "kis") -> V2Result:
        """Moments of the whole query re-ranked by the feedback of ``rounds`` (see feedback.py).

        Each round holds the rows the user marked (``liked``) and the rows that were displayed
        (``shown``). Query parts are not used: the feedback acts on the whole-query evidence.
        """
        whole_text = self.structure(parse_query(text, task))[0]
        whole = self.evidence(self.vectors.vectors([whole_text])[whole_text])
        refined = bayes_feedback(
            self.scorer.matrices,
            whole,
            rounds,
            weight_siglip=self.config.weight_siglip,
            pool=self.config.feedback_pool,
            sigma=self.config.feedback_sigma,
        )
        return self._result(self._rank(refined, (), {}), (), False, whole_text, refined)

    def search_frame(self, row: int, exclude_shot: bool = True) -> V2Result:
        """Moments that look like keyframe ``row`` (image-to-image; needs no query encoder).

        The stored image vectors of both encoders are the query, scored, standardised and fused
        like a text query. The source's own shot would fill the first place, so by default its
        keyframes are pushed to the bottom (``exclude_shot``). Query-side blocks (parts, PRF)
        do not apply.
        """
        if not 0 <= row < self.n_frames:
            raise ValueError(f"row {row} is outside 0..{self.n_frames - 1}")
        vectors = {m: self.scorer.matrices[m][row].astype(np.float32) for m in MODULES}
        shot = int(self.shot_of_row[row]) if exclude_shot else None
        return self._image_result(vectors, f"keyframe {row}", shot)

    def search_image(self, vectors: Mapping[str, np.ndarray]) -> V2Result:
        """Moments that look like an image outside the corpus, given its two encoder vectors."""
        return self._image_result(vectors, "image", None)

    def _image_result(
        self, vectors: Mapping[str, np.ndarray], label: str, skip_shot: int | None
    ) -> V2Result:
        evidence = self.evidence(vectors)
        if skip_shot is not None:
            evidence[self.starts[skip_shot] : self.ends[skip_shot]] = evidence.min()
        listed = self._rank(evidence, (), {})
        if skip_shot is not None:  # also drop the source shot itself, which would still trail
            video = int(self.shot_video[skip_shot])
            listed = [
                m
                for m in listed
                if m.video != video or not m.first_shot <= skip_shot <= m.last_shot
            ]
        return self._result(listed, (), False, label, evidence)

    def _result(
        self,
        listed: list[Moment],
        parts: Sequence[str],
        prf_applied: bool,
        whole_text: str,
        evidence: np.ndarray | None = None,
    ) -> V2Result:
        """The first ``limit`` moments with their [6] boundaries in seconds.

        ``evidence`` (whole-query, per keyframe) is only needed to refine boundaries.
        """
        listed = listed[: self.config.limit]
        spans = [self._span(m, evidence) for m in listed]
        rows = [m.representative for m in listed]
        return V2Result(rows, listed, tuple(parts), prf_applied, spans, whole_text)

    def _span(self, m: Moment, evidence: np.ndarray | None) -> tuple[float, float]:
        """Start and end (seconds) of a moment: its first and last keyframe, or refined."""
        start, end = int(self.starts[m.first_shot]), int(self.ends[m.last_shot]) - 1
        if self.config.refine and evidence is not None:
            start = self._sharpest(
                evidence, start, min(int(self.ends[m.first_shot]) - 1, m.representative), True
            )
            end = self._sharpest(
                evidence, max(int(self.starts[m.last_shot]), m.representative), end, False
            )
        return float(self.times[start]), float(self.times[end])

    def _sharpest(self, evidence: np.ndarray, lo: int, hi: int, rising: bool) -> int:
        """Keyframe in [lo, hi] where the evidence rises most from the one before it (rising)
        or falls most to the one after it, a neighbour in another video counting as 0.

        Ties go to the outermost keyframe (the first when rising, the last when falling), so a
        flat curve keeps the plain shot boundary.
        """
        rows = np.arange(lo, hi + 1)
        codes, last = self.video_codes, self.n_frames - 1
        if rising:
            near = np.maximum(rows - 1, 0)
            outside = np.where((rows > 0) & (codes[near] == codes[rows]), evidence[near], 0.0)
            return int(rows[np.argmax(evidence[rows] - outside)])
        near = np.minimum(rows + 1, last)
        outside = np.where((rows < last) & (codes[near] == codes[rows]), evidence[near], 0.0)
        change = (evidence[rows] - outside)[::-1]
        return int(rows[len(rows) - 1 - np.argmax(change)])

    def _rank(self, whole: np.ndarray, part_texts: Sequence[str], encoded: Mapping) -> list[Moment]:
        single = sorted(self.moments(whole), key=lambda m: -m.score)
        if not part_texts:
            return single
        parts = [self.evidence(encoded[t]) for t in part_texts]
        multi = sorted(self.part_moments(whole, parts), key=lambda m: -m.score)
        covered = {(m.video, s) for m in multi for s in range(m.first_shot, m.last_shot + 1)}
        rest = [
            m
            for m in single
            if not any((m.video, s) in covered for s in range(m.first_shot, m.last_shot + 1))
        ]
        # Same scale: a multi-part score is the whole-query peak inside the moment plus the parts'
        # gains over noise, a single moment is the same with every part skipped.
        return sorted(multi + rest, key=lambda m: -m.score)


def with_limit(
    config: V2Config, limit: int, collapse: bool, weight_siglip: float | None = None
) -> V2Config:
    """``config`` with the list size, shot collapsing and (when given) the SigLIP 2 weight set."""
    if weight_siglip is None:
        return replace(config, limit=limit, collapse_shots=collapse)
    if not 0.0 <= weight_siglip <= 1.0:
        raise ValueError("weight_siglip must be in [0, 1]")
    return replace(config, limit=limit, collapse_shots=collapse, weight_siglip=weight_siglip)
