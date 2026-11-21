"""Query parsing (KIS, QA, TRAKE) and event structure."""

from __future__ import annotations

import pytest

from multimedia_video_rag.retrieval.query_structure import (
    parse_query,
    structure,
    structure_query,
)

# ---- parse_query -----------------------------------------------------------------------


def test_kis_keeps_the_whole_text():
    query = parse_query("A red car crosses a bridge.\nThen it stops.", "KIS")
    assert query.task == "kis"
    assert query.description == "A red car crosses a bridge. Then it stops."
    assert query.question == ""
    assert query.events == ()


@pytest.mark.parametrize(
    "text",
    [
        "A man speaks at a podium. What colour is his tie?",
        "A man speaks at a podium. What colour is his tie",
    ],
)
def test_qa_splits_off_the_trailing_question(text: str):
    query = parse_query(text, "qa")
    assert query.description == "A man speaks at a podium."
    assert query.question.startswith("What colour is his tie")
    assert query.warnings == ()


def test_qa_description_starting_with_a_question_word_is_not_a_question():
    query = parse_query("A car stops. When the light turns green, it leaves.", "qa")
    assert query.question == ""
    assert query.description == "A car stops. When the light turns green, it leaves."
    assert query.warnings  # no question: treated as KIS


def test_qa_with_only_a_question_searches_it_and_warns():
    query = parse_query("What is the name of the pass?", "qa")
    assert query.description == "What is the name of the pass?"
    assert query.question == query.description
    assert query.warnings


def test_qa_keeps_several_trailing_questions():
    query = parse_query("Fish are weighed. Which fish? How heavy is it?", "qa")
    assert query.description == "Fish are weighed."
    assert query.question == "Which fish? How heavy is it?"


@pytest.mark.parametrize(
    "text",
    [
        "A lion dance.\nE1: Lion jumps\nE2: Lion bows\nE3. Gong is struck",
        "A lion dance. E1 Lion jumps E2 Lion bows E3 Gong is struck",
        "A lion dance.\nEvent 1: Lion jumps\nScene 2: Lion bows\nCảnh 3: Gong is struck",
    ],
)
def test_trake_numbered_events(text: str):
    query = parse_query(text, "trake")
    assert query.events == ("Lion jumps", "Lion bows", "Gong is struck")
    assert query.context == "A lion dance."


def test_trake_double_bar_separator_has_no_context():
    query = parse_query("Lion jumps || Lion bows", "trake")
    assert query.events == ("Lion jumps", "Lion bows")
    assert query.context == ""


@pytest.mark.parametrize(
    "text",
    ["A lion dance. E1: Lion jumps", "No events here at all", "E2: a\nE1: b", "E1: a\nE3: b"],
)
def test_trake_needs_at_least_two_numbered_events(text: str):
    with pytest.raises(ValueError, match="TRAKE"):
        parse_query(text, "trake")


def test_manual_events_win_over_the_rules():
    query = parse_query("A cook chops onions. Then fries them.", "kis", events=[" one ", "two", ""])
    assert query.events == ("one", "two")
    assert structure(query).events == ("one", "two")
    trake = parse_query("Race. E1: a start\nE2: a finish", "trake", events=["x", "y", "z"])
    assert trake.events == ("x", "y", "z")
    assert trake.context == "Race. E1: a start E2: a finish"


def test_parse_query_rejects_bad_input():
    with pytest.raises(ValueError, match="task"):
        parse_query("a car", "avs")
    with pytest.raises(ValueError, match="trống"):
        parse_query("  \n ", "kis")


# ---- structure -------------------------------------------------------------------------


def test_structure_splits_a_description():
    result = structure(
        parse_query(
            "The clip starts with a person photographing a rhinoceros mural. "
            "It ends with a person photographing graffiti of three monkeys.",
            "kis",
        )
    )
    assert result.events == (
        "A person photographing a rhinoceros mural",
        "A person photographing graffiti of three monkeys",
    )
    assert result.warnings == ()


def test_given_events_are_never_split_merged_or_deduplicated():
    given = ["Lion jumps; lion bows", "Lion jumps; lion bows", "x"]
    result = structure(parse_query("Dance", "trake", events=given))
    assert result.events == tuple(given)
    assert result.context == "Dance"


def test_long_event_is_split_at_semicolons_and_conjunctions():
    long = (
        "A woman in a red coat walks across a snowy street carrying a bag of groceries "
        "and a small umbrella; then a man behind her follows slowly with a big brown dog on a "
        "leash, and a child runs ahead pointing at the shop windows"
    )
    result = structure(parse_query(long, "kis"), max_words=20)
    assert len(result.events) == 3
    assert all(len(e.split()) <= 20 for e in result.events)
    assert result.warnings == ()


def test_long_event_that_cannot_be_split_warns():
    result = structure(parse_query(" ".join(["word"] * 60), "kis"), max_words=45)
    assert len(result.events) == 1
    assert "Sự kiện 1" in result.warnings[0]


def test_adjacent_duplicate_events_merge():
    result = structure(
        parse_query(
            "A dog runs across a field. Then a dog runs across a field. "
            "Then a cat sleeps on a sofa.",
            "kis",
        )
    )
    assert result.events == ("A dog runs across a field", "A cat sleeps on a sofa")


def test_too_many_events_merge_the_shortest_neighbors():
    text = ". Then ".join(f"person number {n} walks into the room" for n in range(10)) + "."
    result = structure(parse_query(text, "kis"), max_events=8)
    assert len(result.events) == 8
    assert any("Gộp" in w for w in result.warnings)
    assert result.events[0].startswith("Person number 0")
    assert result.events[-1].startswith("Person number 9")


def test_sentences_without_a_time_cue_describe_the_same_scene():
    text = (
        "A group of people exercising, all touching their toes with both hands. "
        "In the group, only one person wears glasses. Next to them is a red banner."
    )
    assert structure(parse_query(text, "kis")).events == (
        "A group of people exercising, all touching their toes with both hands. "
        "In the group, only one person wears glasses. Next to them is a red banner",
    )


def test_too_many_given_events_only_warn():
    result = structure(parse_query("x", "kis", events=[f"event {n}" for n in range(10)]))
    assert len(result.events) == 10
    assert result.warnings


def test_custom_splitter_plugs_in():
    result = structure(parse_query("anything at all", "kis"), splitter=lambda _: ("a b c d", "e f"))
    assert result.events == ("A b c d", "E f")


def test_structure_query_for_labeled_queries():
    trake = structure_query("trake", "A lion dance.", "Lion jumps || Lion bows")
    assert trake.events == ("Lion jumps", "Lion bows")
    assert trake.context == "A lion dance."
    assert structure_query("kis", "A red car.", "ignored || here").events == ("A red car",)
    qa = structure_query("qa", "A man at a podium. What colour is his tie?")
    assert qa.events == ("A man at a podium",)
