"""Query parsing and ordered event structure for text-to-moment search (experimental).

``parse_query`` reads a raw query of one of the three tasks:

- ``kis``: the whole text is the description;
- ``qa``: trailing question sentences become ``question`` and the rest the description (the
  question is not searched: it rarely says what the frame looks like);
- ``trake``: events written as ``E1: ...``, ``Event 2 ...``, ``Scene 3: ...``, ``Cảnh 4: ...`` or
  separated by ``||`` are the events; text before the first marker is the ``context``, matched
  anywhere in the video without order.

Events passed in by hand (UI, API) always win over the rule-based split.

``structure`` turns a parsed query into the ordered events to align. Events that came from the
task or from the user are never split, merged or dropped: TRAKE needs exactly one keyframe per
event. Rule-derived events are split into sentences and at ", then"; discourse phrases that
carry order but no visual content ("The clip starts with", "Then,", "It then cuts to") are
removed; fragments shorter than ``MIN_WORDS`` words join the previous event; a sentence opening
with "Just before" / "Before that" is moved in front of the previous event; adjacent duplicates
merge; more than ``max_events`` events are reduced by merging the shortest neighbors; an event
longer than ``max_words`` words is split again at ";" and ", and"/", while". Anything that may
hurt retrieval becomes a warning (Vietnamese, shown in the UI).

No LLM is involved, so the split is deterministic. A better splitter (an LLM, a person) plugs in
as the ``splitter`` argument, a function from description to events.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

MIN_WORDS = 4
MAX_WORDS = 45  # about 60 tokens; both text encoders keep 64
MAX_EVENTS = 8
TASKS = ("kis", "qa", "trake")

_SENTENCE = re.compile(r"(?<=[.!?;])\s+")
_THEN = re.compile(r",\s+(?:and\s+)?then\s+", re.IGNORECASE)
_BEFORE = re.compile(r"^(?:just before|before that|earlier)\s*,?\s+", re.IGNORECASE)
# A sentence starts a new scene only when it opens with a time or shot cue; other sentences (e.g.
# "In the group, three people wear red hats.") add details to the scene before them.
_SCENE_CUE = re.compile(
    r"^(?:then|next(?!\s+to\b)|finally|later|afterwards?|after|right after|(?:just )?before|"
    r"earlier|meanwhile|first|second|third|at the (?:end|start|beginning)|"
    r"in the (?:end|last|next|following|final)|"
    r"the (?:next|following|first|second|third|last|final) (?:shot|scene|frame|clip|step)|"
    r"(?:it|the (?:clip|video|shot|scene|camera)) "
    r"(?:then|ends|starts|begins|cuts|closes|moves|switches)|"
    r"\S+(?:\s+\S+)?\s+then)\b",
    re.IGNORECASE,
)
_LONG_SPLIT = (re.compile(r";\s*"), re.compile(r",\s+(?:and|while)\s+", re.IGNORECASE))
_QUESTION_WORD = re.compile(r"^(?:what|which|who|whom|whose|where|when|why|how)\b", re.IGNORECASE)
_MARKER = re.compile(
    r"(?:^|(?<=\s))(?:E|Event\s*|Scene\s*|Cảnh\s*|Sự kiện\s*)(\d+)\b\s*[:.)\-]?\s*",
    re.IGNORECASE,
)
_LEADING = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"^(?:the\s+)?(?:video|clip|footage|scene|segment|shot|report|film)\s+"
        r"(?:starts|begins|opens|ends|finishes|closes)\s+(?:with|by|on)\s+",
        r"^it\s+(?:then\s+)?(?:starts|begins|ends|cuts|switches|moves|changes)\s+(?:with|to)\s+",
        r"^(?:next|then)\s+(?:comes|is)\s+",
        r"^(?:then|next|after that|afterwards|finally|later|first|right after|at the end)\s*,?\s+",
        r"^in the (?:first|second|third|next|last|final) shot\s*,?\s+",
    )
]


@dataclass(frozen=True)
class ParsedQuery:
    task: str
    description: str
    question: str = ""
    events: tuple[str, ...] = ()  # given events (TRAKE, manual); empty: split the description
    context: str = ""
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class QueryEvents:
    events: tuple[str, ...]
    context: str = ""
    warnings: tuple[str, ...] = ()


def _clean(text: str) -> str:
    return " ".join(text.split())


def _is_question(sentence: str) -> bool:
    """Ends with "?", or opens with a question word and has no closing full stop."""
    sentence = sentence.strip()
    if sentence.endswith("?"):
        return True
    return bool(_QUESTION_WORD.match(sentence)) and not sentence.endswith((".", "!", ";"))


def _split_question(text: str) -> tuple[str, str]:
    sentences = _SENTENCE.split(text)
    cut = len(sentences)
    while cut > 0 and _is_question(sentences[cut - 1]):
        cut -= 1
    return " ".join(sentences[:cut]), " ".join(sentences[cut:])


def _trake_events(text: str) -> tuple[str, tuple[str, ...]]:
    """(context, events) of a TRAKE text; raises ValueError when the events are not 1..N."""
    if "||" in text:
        return "", tuple(p.strip() for p in text.split("||") if p.strip())
    marks = list(_MARKER.finditer(text))
    numbers = [int(m.group(1)) for m in marks]
    if numbers != list(range(1, len(numbers) + 1)):
        raise ValueError(
            "TRAKE cần các sự kiện đánh số 1..N liên tiếp (E1:, E2:, ...) hoặc ngăn cách bằng '||'"
        )
    events = [
        text[m.end() : (marks[i + 1].start() if i + 1 < len(marks) else len(text))].strip()
        for i, m in enumerate(marks)
    ]
    return text[: marks[0].start()].strip() if marks else text.strip(), tuple(
        e for e in events if e
    )


def parse_query(text: str, task: str, events: Sequence[str] | None = None) -> ParsedQuery:
    """Parse a raw query of ``task``; ``events`` given by hand win over any rule."""
    task = task.strip().lower()
    if task not in TASKS:
        raise ValueError(f"task phải là một trong {TASKS}")
    text = "\n".join(line.strip() for line in text.strip().splitlines())
    if not text.strip():
        raise ValueError("Câu truy vấn trống")
    given = tuple(_clean(e) for e in (events or ()) if _clean(e))
    flat = _clean(text)

    if task == "trake":
        if given:
            context, found = flat, given
        else:
            context, found = _trake_events(text)
            context = _clean(context)
        if len(found) < 2:
            raise ValueError("TRAKE cần ít nhất hai sự kiện")
        return ParsedQuery(task, context, events=found, context=context)

    question, warnings = "", ()
    description = flat
    if task == "qa":
        rest, question = _split_question(flat)
        if question:
            description = _clean(rest)
            if not description:
                description, warnings = question, ("Không có phần mô tả cảnh, tìm bằng câu hỏi",)
        else:
            warnings = ("Câu QA không có câu hỏi, xử lý như KIS",)
    return ParsedQuery(task, description, question, events=given, warnings=warnings)


def _strip(fragment: str) -> str:
    fragment = fragment.strip().rstrip(".;").strip()
    changed = True
    while changed:
        changed = False
        for pattern in _LEADING:
            stripped = pattern.sub("", fragment, count=1)
            if stripped != fragment:
                fragment, changed = stripped, True
    return fragment[:1].upper() + fragment[1:] if fragment else fragment


def split_events(text: str) -> tuple[str, ...]:
    """Rule-based ordered events of a description."""
    events: list[str] = []
    for sentence in _SENTENCE.split(" ".join(text.split())):
        if events and not _SCENE_CUE.match(sentence):
            events[-1] = f"{events[-1].rstrip('.;')}. {sentence.rstrip('.!?; ')}"
            continue
        earlier = bool(_BEFORE.match(sentence))
        sentence = _BEFORE.sub("", sentence, count=1)
        parts = [_strip(p) for p in _THEN.split(sentence)]
        for i, part in enumerate(p for p in parts if p):
            if events and len(part.split()) < MIN_WORDS:
                events[-1] = f"{events[-1]}, {part[:1].lower()}{part[1:]}"
            elif earlier and i == 0 and events:
                events.insert(len(events) - 1, part)
            else:
                events.append(part)
    return tuple(events) or (" ".join(text.split()),)


def _words(text: str) -> int:
    return len(text.split())


def _shorten(event: str, max_words: int) -> list[str]:
    """Split a long event at ';' then ', and'/', while' while every piece stays a real event."""
    pieces = [event]
    for pattern in _LONG_SPLIT:
        refined: list[str] = []
        for piece in pieces:
            parts = [p.strip() for p in pattern.split(piece) if p.strip()]
            long = _words(piece) > max_words
            ok = len(parts) > 1 and all(_words(p) >= MIN_WORDS for p in parts)
            refined.extend(parts if long and ok else [piece])
        pieces = refined
    return [p[:1].upper() + p[1:] for p in pieces]


def _merge_to(events: list[str], limit: int) -> list[str]:
    while len(events) > limit:
        sizes = [_words(a) + _words(b) for a, b in pairwise(events)]
        i = sizes.index(min(sizes))
        events[i : i + 2] = [f"{events[i]}, {events[i + 1][:1].lower()}{events[i + 1][1:]}"]
    return events


def structure(
    query: ParsedQuery,
    *,
    splitter: Callable[[str], Sequence[str]] = split_events,
    max_words: int = MAX_WORDS,
    max_events: int = MAX_EVENTS,
) -> QueryEvents:
    """Ordered events to align (and the TRAKE context) with warnings for risky ones."""
    warnings = list(query.warnings)
    if query.events:  # given events keep their count and text
        events = list(query.events)
        if len(events) > max_events:
            warnings.append(f"{len(events)} sự kiện: nhiều hơn {max_events} sẽ chậm")
    else:
        events = []
        for event in splitter(query.description):
            events.extend(_shorten(event, max_words))
        events = [e for i, e in enumerate(events) if i == 0 or e.lower() != events[i - 1].lower()]
        if len(events) > max_events:
            warnings.append(f"Gộp {len(events)} sự kiện còn {max_events}")
            events = _merge_to(events, max_events)
    for i, event in enumerate(events, start=1):
        if _words(event) > max_words:
            warnings.append(f"Sự kiện {i} dài {_words(event)} từ, có thể bị cắt ở 64 token")
    return QueryEvents(tuple(events), query.context, tuple(warnings))


def labeled_query(task: str, query_en: str, events_en: str = "") -> ParsedQuery:
    """Parsed form of a labeled query: TRAKE events come from the task (``events_en``, ``||``)."""
    given = [e for e in events_en.split("||") if e.strip()] if task == "trake" else None
    return parse_query(query_en, task, events=given)


def structure_query(task: str, query_en: str, events_en: str = "") -> QueryEvents:
    return structure(labeled_query(task, query_en, events_en))
