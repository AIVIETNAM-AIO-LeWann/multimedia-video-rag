"""One entry point for every search method: seed-paper baselines and architecture v2.

``run_method(name, text, task)`` returns ranked frame rows. Baselines search the whole query text
as one vector; v2 methods (``pipeline.V2_METHODS``) also parse the query and may need vectors for
its parts. ``texts_for`` lists the texts a method needs, so many queries can be encoded in one
request ahead of time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from multimedia_video_rag.retrieval.baselines import BASELINES, BaselineConfig, run_baseline
from multimedia_video_rag.retrieval.llm_structure import GeminiStructurer
from multimedia_video_rag.retrieval.pipeline import (
    V2_METHODS,
    MomentSearcher,
    V2Result,
    with_limit,
)
from multimedia_video_rag.retrieval.query_structure import parse_query
from multimedia_video_rag.retrieval.query_vectors import VectorSource, normalize_text
from multimedia_video_rag.retrieval.search import RetrievalIndex
from multimedia_video_rag.retrieval.system import DenseScorer

METHODS = (*BASELINES, *V2_METHODS)


class MethodRunner:
    def __init__(
        self,
        index: RetrievalIndex,
        scorer: DenseScorer,
        vectors: VectorSource,
        hub: Mapping[str, np.ndarray] | None = None,
        structurer: GeminiStructurer | None = None,
    ) -> None:
        self.index, self.scorer, self.vectors, self.hub = index, scorer, vectors, hub
        self.structurer = structurer
        self._searchers: dict[tuple, MomentSearcher] = {}

    def searcher(
        self, name: str, limit: int, collapse: bool, weight_siglip: float | None = None
    ) -> MomentSearcher:
        key = (name, limit, collapse, weight_siglip)
        if key not in self._searchers:
            config = with_limit(V2_METHODS[name], limit, collapse, weight_siglip)
            self._searchers[key] = MomentSearcher(
                self.index, self.scorer, self.vectors, config, self.hub, self.structurer
            )
        return self._searchers[key]

    def texts_for(self, name: str, text: str, task: str = "kis") -> list[str]:
        if name in V2_METHODS:
            return self.searcher(name, 100, True).texts_for(parse_query(text, task))
        return [normalize_text(text)]

    def run_detail(
        self,
        name: str,
        text: str,
        task: str = "kis",
        limit: int = 100,
        collapse: bool = True,
        weight_siglip: float | None = None,
    ) -> V2Result:
        """A v2 method's full result: moments, spans, parts and whether PRF ran."""
        if name not in V2_METHODS:
            raise ValueError(f"{name!r} is not a v2 method; choose from {tuple(V2_METHODS)}")
        return self.searcher(name, limit, collapse, weight_siglip).search(text, task)

    def anchored(
        self,
        text: str,
        row: int,
        task: str = "kis",
        weight_siglip: float | None = None,
        method: str = "v2-full",
    ) -> V2Result:
        """The moment of the query around keyframe ``row``, inside that keyframe's video only."""
        if method not in V2_METHODS:
            raise ValueError(f"{method!r} is not a v2 method; choose from {tuple(V2_METHODS)}")
        return self.searcher(method, 1, True, weight_siglip).search_anchored(text, row, task)

    def feedback(
        self,
        text: str,
        rounds: Sequence[Mapping],
        task: str = "kis",
        limit: int = 100,
        weight_siglip: float | None = None,
        method: str = "v2-moment",
    ) -> V2Result:
        """Moments of the query re-ranked by Bayesian feedback (``liked`` / ``shown`` rounds)."""
        if method not in V2_METHODS:
            raise ValueError(f"{method!r} is not a v2 method; choose from {tuple(V2_METHODS)}")
        searcher = self.searcher(method, limit, True, weight_siglip)
        return searcher.search_feedback(text, rounds, task)

    def similar(
        self,
        row: int,
        limit: int = 100,
        weight_siglip: float | None = None,
        exclude_shot: bool = True,
    ) -> V2Result:
        """Moments similar to keyframe ``row``, as ``v2-moment`` ranks them."""
        searcher = self.searcher("v2-moment", limit, True, weight_siglip)
        return searcher.search_frame(row, exclude_shot)

    def search_image(
        self,
        vectors: Mapping[str, np.ndarray],
        limit: int = 100,
        weight_siglip: float | None = None,
    ) -> V2Result:
        """Moments similar to an uploaded image, from its encoder vectors."""
        return self.searcher("v2-moment", limit, True, weight_siglip).search_image(vectors)

    def run(
        self,
        name: str,
        text: str,
        task: str = "kis",
        limit: int = 100,
        collapse: bool = True,
        weight_siglip: float | None = None,
    ) -> list[int]:
        """Ranked frame rows; ``weight_siglip`` None keeps the method's own default (0.5)."""
        if name in V2_METHODS:
            return self.run_detail(name, text, task, limit, collapse, weight_siglip).frame_rows
        if name not in BASELINES:
            raise ValueError(f"Unknown method {name!r}; choose from {METHODS}")
        vectors = self.vectors.vectors([text])[normalize_text(text)]
        weight = 0.5 if weight_siglip is None else weight_siglip
        config = BaselineConfig(weight_siglip=weight, collapse_shots=collapse, limit=limit)
        return run_baseline(name, self.index, self.scorer, vectors, config)
