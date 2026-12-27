#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automated test-suite for EVERYTHING V1.

Run with:  python -m pytest tests/ -v

These tests prove the system genuinely LEARNS (it is not a set of hardcoded
answers): facts are extracted, stored, retrieved, and reasoned over, and the
behaviour is verified against the model's internal state -- not against canned
response strings that were written by hand for each question.
"""
import os
import sys

import pytest

# Make the project root importable regardless of where pytest is invoked.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from everything import (  # noqa: E402
    EverythingModel, IntentClassifier, PatternMiner, EXCLUSIVE_PREDICATES,
)


@pytest.fixture
def model():
    return EverythingModel()


# ---------------------------------------------------------------------------
# 1. Learning from new information
# ---------------------------------------------------------------------------
def test_learning_from_new_information(model):
    before = len(model.relations)
    summary = model.train("France is a country.")
    assert summary["new_facts"] == 1
    assert len(model.relations) == before + 1
    assert "France" in model.entities
    assert "country" in model.entities
    # the learned fact exists and is retrievable
    rels = model.find_relations(entity="France", predicate="is_a")
    assert any(r.object == "country" for r in rels)


# ---------------------------------------------------------------------------
# 2. Recall of previously learned information
# ---------------------------------------------------------------------------
def test_recall_of_learned_information(model):
    model.train("Einstein developed the theory of relativity.")
    recalled = model.recall("relativity")
    assert len(recalled["relations"]) >= 1
    assert any("relativity" in r.object.lower() for r in recalled["relations"])
    assert "Einstein" in recalled["entities"]


# ---------------------------------------------------------------------------
# 3. Pattern recognition (and evidence-withholding)
# ---------------------------------------------------------------------------
def test_pattern_recognition_and_evidence_withholding(model):
    # Repeated co-occurrence of two entities -> an established pattern.
    for _ in range(4):
        model.train("Alice and Bob published a paper.")
        model.train("Alice and Bob won an award.")
    assert model.patterns.is_established("alice", "bob") is True
    assert model.patterns.pair_support("alice", "bob") >= 3

    # A single co-occurrence must NOT be declared an established pattern.
    model.train("Carol met Dave at the conference.")
    assert model.patterns.is_established("carol", "dave") is False
    assert model.patterns.pair_support("carol", "dave") == 1

    # Predicate frequency also forms a pattern only after enough support.
    # Use real 'X is a Y' sentences; each adds one is_a observation.
    model.train("Vega is a star.")
    model.train("Rigel is a star.")
    model.train("Sirius is a star.")
    pat = model.patterns.predicate_pattern("is_a")
    assert pat["support"] >= 3
    assert pat["established"] is True


# ---------------------------------------------------------------------------
# 4. Relationship recognition
# ---------------------------------------------------------------------------
def test_relationship_recognition(model):
    model.train("Alice married Bob.")
    # retrievable from the subject side
    fwd = model.find_relations(entity="Alice", predicate="married")
    assert any(r.object == "Bob" for r in fwd)
    # and from the object side (graph is traversable in both directions)
    rev = model.find_relations(entity="Bob", predicate="married")
    assert any(r.subject == "Alice" for r in rev)
    # and by predicate alone
    by_pred = model.find_relations(predicate="married")
    assert len(by_pred) >= 1


# ---------------------------------------------------------------------------
# 5. Unknown question detection
# ---------------------------------------------------------------------------
def test_unknown_question_detection(model):
    model.train("Paris is the capital of France.")
    ans = model.ask("What is the price of tea in China?")
    assert ans["known"] is False
    # an entity we have never heard of -> unknown
    ans2 = model.ask("Who is the president of Wakanda?")
    assert ans2["known"] is False


# ---------------------------------------------------------------------------
# 6. Incremental learning (new data does not destroy old)
# ---------------------------------------------------------------------------
def test_incremental_learning(model):
    model.train("France is a country.")
    count_after_first = len(model.relations)
    model.train("Paris is the capital of France.")
    model.train("The Eiffel Tower is in Paris.")
    count_after_more = len(model.relations)
    assert count_after_more > count_after_first
    # the first fact is still present
    assert any(r.subject == "France" and r.object == "country"
               for r in model.relations.values())


# ---------------------------------------------------------------------------
# 7. Duplicate information detection
# ---------------------------------------------------------------------------
def test_duplicate_detection(model):
    s1 = model.train("France is a country.")
    assert s1["new_facts"] == 1
    s2 = model.train("France is a country.")
    assert s2["new_facts"] == 0
    assert s2["duplicates"] == 1
    # unique relation count is unchanged
    rels = [r for r in model.relations.values()
            if r.subject == "France" and r.object == "country"]
    assert len(rels) == 1
    # but evidence accumulated
    assert rels[0].evidence == 2
    assert "user" in rels[0].sources


# ---------------------------------------------------------------------------
# 8. Contradictory information handling
# ---------------------------------------------------------------------------
def test_contradiction_handling(model):
    model.train("Pluto is a planet.")
    model.train("Pluto is a dwarf planet.")
    rels = [r for r in model.relations.values()
            if r.subject == "Pluto" and r.predicate == "is_a"]
    assert len(rels) == 2  # both kept, not overwritten
    # at least one of them records a conflict
    assert any(len(r.conflicts) > 0 for r in rels)
    # asking shows the conflicting knowledge
    ans = model.ask("What is Pluto?")
    assert ans["known"] is True
    assert "conflicting" in ans["answer"].lower()


# ---------------------------------------------------------------------------
# 9. Persistence after restart
# ---------------------------------------------------------------------------
def test_persistence_after_restart(tmp_path, model):
    model.train("France is a country. Paris is the capital of France.")
    model.train("Einstein developed the theory of relativity.")
    path = str(tmp_path / "knowledge.json")
    model.save(path)

    # Simulate a fresh process: a brand new model instance loads from disk.
    fresh = EverythingModel()
    assert fresh.load(path) is True
    assert len(fresh.relations) == len(model.relations)
    assert set(fresh.entities.keys()) == set(model.entities.keys())
    # knowledge remains answerable after the "restart"
    ans = fresh.ask("What is the capital of France?")
    assert ans["known"] is True
    assert "paris" in ans["answer"].lower()


# ---------------------------------------------------------------------------
# 10. Regression test (end-to-end pipeline)
# ---------------------------------------------------------------------------
def test_regression_end_to_end(model):
    corpus = (
        "France is a country. Paris is the capital of France. "
        "The Eiffel Tower is in Paris. Einstein developed the theory of relativity. "
        "Newton was born in England. Newton developed the laws of motion."
    )
    model.train(corpus)

    expectations = [
        ("What is the capital of France?", "paris"),
        ("Where is the Eiffel Tower?", "paris"),
        ("Who developed the theory of relativity?", "einstein"),
        ("What did Einstein develop?", "relativity"),
        ("Where was Newton born?", "england"),
    ]
    for question, needle in expectations:
        ans = model.ask(question)
        assert ans["known"] is True, f"failed to answer: {question}"
        assert needle in ans["answer"].lower(), f"bad answer for {question}: {ans}"

    status = model.status()
    assert status["relations"] >= 5
    assert status["questions_answered"] == len(expectations)
    assert status["questions_unknown"] == 0


# ---------------------------------------------------------------------------
# 11. Incremental naive-Bayes intent classifier (genuine online learning)
# ---------------------------------------------------------------------------
def test_intent_classifier_incremental_learning():
    clf = IntentClassifier()
    # Train progressively, one example at a time.
    clf.train("what is the capital of France", "location")
    clf.train("where is the Eiffel Tower", "location")
    clf.train("who created Python", "creator")
    clf.train("who developed relativity", "creator")
    clf.train("what did Einstein create", "creation")
    best, _ = clf.predict("where is Paris")
    assert best == "location"
    best2, _ = clf.predict("who invented the lightbulb")
    assert best2 == "creator"


# ---------------------------------------------------------------------------
# 12. Answers are derived, not hardcoded
# ---------------------------------------------------------------------------
def test_answers_are_not_hardcoded(model):
    # A completely novel entity the author never anticipated.
    model.train("Zog is a moon of the planet Blarpi.")
    ans = model.ask("What is Zog?")
    assert ans["known"] is True
    assert "zog" in ans["answer"].lower()
    assert "moon" in ans["answer"].lower()
    # If we never trained it, it is unknown -- proving no hidden lookup table.
    ans2 = model.ask("What is a Quxzle?")
    assert ans2["known"] is False


# ---------------------------------------------------------------------------
# 13. Exclusive-predicate configuration sanity
# ---------------------------------------------------------------------------
def test_exclusive_predicate_configuration():
    # Documents the contradiction policy used by the engine.
    assert "is_a" in EXCLUSIVE_PREDICATES
    assert "has" not in EXCLUSIVE_PREDICATES  # non-exclusive: many children/parts
