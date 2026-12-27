#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EVERYTHING V1 -- a self-contained, locally trainable learning model.

This single file contains the COMPLETE core model implementation:
    * Information Processing   (text -> normalized facts / entities)
    * Learning                 (incremental, evidence-weighted knowledge)
    * Pattern Recognition      (co-occurrence & predicate support, min-support)
    * Knowledge Representation (entity / relation graph)
    * Relationship Handling    (directed relations, inverses, conflicts)
    * Knowledge Retrieval      (search, recall, paths)
    * Question Answering       (retrieval-based, evidence-backed, no hardcoding)
    * Persistent Learning      (JSON save / load surviving restarts)

Design notes / dependency decision
----------------------------------
* The core engine depends ONLY on the Python standard library.  This guarantees
  offline, CPU-only, low-memory operation with no external AI API and no heavy
  install step.  (River and NetworkX were studied as technical references for
  online/incremental learning and graph representation; their algorithms are
  re-implemented here in a lightweight, dependency-free way.)
* ``pytest`` is the only third-party dependency, and only for the test-suite.

Run interactively:
    python everything.py                 # start the terminal interface
    python everything.py --demo         # built-in self-demonstration
    python everything.py --train-file sample_data/training_corpus.txt
    python everything.py --ask "What is the capital of France?"
    python everything.py --status

The module is also importable for the automated tests:
    from everything import EverythingModel
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Dict, List, Optional, Set, Tuple

MODEL_VERSION = 1
DEFAULT_KNOWLEDGE_PATH = "data/knowledge.json"

# Predicates that may only have ONE true value for a given subject.  When a new
# fact arrives with the same subject + predicate but a different object, we treat
# it as a CONTRADICTION rather than adding a second unrelated fact.
EXCLUSIVE_PREDICATES: Set[str] = {
    "is_a", "is", "located_in", "capital", "born_in", "part_of",
    "created_by", "parent_of",
}

# Verbs that, in the generic fallback extractor, indicate a directed relation.
RELATION_VERBS: Set[str] = {
    "owns", "contains", "controls", "leads", "heads", "produces",
    "manufactures", "develops", "uses", "needs", "requires", "supports",
    "won", "lost", "defeated", "beat", "married", "employed", "works",
    "studied", "taught", "wrote", "directed", "starred", "ruled", "discovered",
}

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "in", "on", "at", "to", "for",
    "with", "by", "from", "as", "is", "are", "was", "were", "be", "been",
    "this", "that", "these", "those", "it", "its", "they", "their", "he", "she",
    "we", "you", "i", "my", "your", "our", "his", "her", "who", "what", "where",
    "when", "which", "why", "how",
}


# ---------------------------------------------------------------------------
# Small data structures
# ---------------------------------------------------------------------------
@dataclass
class Relation:
    """A single directed fact: subject --predicate--> object."""
    key: str                      # canonical lookup key
    subject: str                  # canonical entity name
    predicate: str               # relation name (snake_case)
    object: str                  # canonical entity / value
    confidence: float = 0.6
    evidence: int = 1
    sources: Set[str] = field(default_factory=set)
    first_seen: str = ""
    last_seen: str = ""
    conflicts: List[str] = field(default_factory=list)  # keys of contradictory facts

    def to_dict(self) -> dict:
        d = asdict(self)
        d["sources"] = sorted(self.sources)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Relation":
        d = dict(d)
        d["sources"] = set(d.get("sources", []))
        return cls(**d)


@dataclass
class EntityStat:
    name: str
    count: int = 0
    first_seen: str = ""
    last_seen: str = ""
    relations: int = 0


@dataclass
class IncrementalStats:
    """Running (Welford) statistics -- a genuine incremental learner."""
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, x: float) -> None:
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.m2 += delta * delta2

    def variance(self) -> float:
        return self.m2 / self.n if self.n > 0 else 0.0

    def std(self) -> float:
        return math.sqrt(self.variance())

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "IncrementalStats":
        return cls(**d)


# ---------------------------------------------------------------------------
# Text processing / information extraction
# ---------------------------------------------------------------------------
class TextProcessor:
    """Turns free text into normalized candidate facts (subject, predicate, object)."""

    ENTITY_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b")
    SENT_RE = re.compile(r"[.!?\n]+")

    # Ordered extraction rules (most specific first).
    RULES: List[Tuple[re.Pattern, str]] = [
        # A's <rel> is <B>      -> (A, rel, B)
        (re.compile(r"^([A-Z][\w\s]+?)['’]s\s+([A-Za-z_]+)\s+(?:is|are|was|were)\s+(.+)$"), "possessive"),
        # A is the <role> of B  -> (A, role, B)   (president, capital, ...)
        (re.compile(r"^([A-Z][\w\s]+?)\s+is\s+(?:the\s+)?([A-Za-z][a-z]*)\s+of\s+(.+)$"), "role_of"),
        # A is a/an/the B       -> (A, is_a, B)
        (re.compile(r"^([A-Z][\w\s]+?)\s+(is|are|was|were)\s+(?:a|an|the)\s+([A-Za-z][\w\s\-]*?)$"), "is_a"),
        # A is in / located / situated / based in B -> (A, located_in, B)
        (re.compile(r"^([A-Z][\w\s]+?)\s+(?:is|lies|sits|stands|located|situated|based|headquartered)\s+(?:located\s+)?in\s+(.+)$"), "located_in"),
        # A belongs to / is (a) part of B -> (A, part_of, B)
        (re.compile(r"^([A-Z][\w\s]+?)\s+(?:is\s+(?:a\s+)?)?(?:part\s+of|belongs\s+to)\s+(.+)$"), "part_of"),
        # A lives / resides / was born in B -> (A, located_in, B)
        (re.compile(r"^([A-Z][\w\s]+?)\s+(?:lives|resides|was\s+born|is\s+from)\s+(?:in|at|on)\s+(.+)$"), "located_in"),
        # A created / founded / built / invented / discovered / made / developed / produced / wrote / directed B
        (re.compile(r"^([A-Z][\w\s]+?)\s+(created|founded|built|invented|discovered|made|developed|produced|wrote|directed)\s+(.+)$"), "created"),
        # A was created / founded / built / invented / discovered by B -> (A, created_by, B)
        (re.compile(r"^([A-Z][\w\s]+?)\s+(?:was|is)\s+(created|founded|built|invented|discovered)\s+by\s+(.+)$"), "created_by"),
        # A has / have B        -> (A, has, B)
        (re.compile(r"^([A-Z][\w\s]+?)\s+(has|have|had)\s+(.+)$"), "has"),
        # A is / are B (relational if B proper-noun, else attribute)
        (re.compile(r"^([A-Z][\w\s]+?)\s+(is|are|was|were)\s+([A-Za-z][\w\s\-]*?)$"), "is"),
        # A <verb> B  (generic relation verb)
        (re.compile(r"^([A-Z][\w\s]+?)\s+([a-z]+)\s+(.+)$"), "verb"),
    ]

    def normalize(self, text: str) -> str:
        text = text.strip()
        text = re.sub(r"\s+", " ", text)
        return text.lower()

    def split_sentences(self, text: str) -> List[str]:
        return [s.strip() for s in self.SENT_RE.split(text) if s.strip()]

    def extract_entities(self, text: str) -> List[str]:
        return [m.group(1).strip() for m in self.ENTITY_RE.finditer(text)]

    @staticmethod
    def _clean(token: str) -> str:
        token = token.strip()
        token = re.sub(r"[.,;:!?\"'\)]+$", "", token)
        token = re.sub(r"^[\"'(]+", "", token)
        token = re.sub(r"^(the|a|an)\s+", "", token, flags=re.I)
        return token.strip()

    @staticmethod
    def _expand(triples: List[Tuple[str, str, str]]) -> List[Tuple[str, str, str]]:
        """Split compound subjects/objects joined by 'and' into separate facts."""
        out: List[Tuple[str, str, str]] = []
        for a, p, b in triples:
            a_parts = [x.strip() for x in a.split(" and ") if x.strip()]
            b_parts = [x.strip() for x in b.split(" and ") if x.strip()]
            for sa in a_parts:
                for sb in b_parts:
                    out.append((sa, p, sb))
        return out

    def extract_triples(self, sentence: str) -> List[Tuple[str, str, str]]:
        s = sentence.strip()
        if not s:
            return []
        out: List[Tuple[str, str, str]] = []
        for pattern, kind in self.RULES:
            m = pattern.match(s)
            if not m:
                continue
            groups = m.groups()
            if kind == "possessive":
                a, rel, b = groups
                out.append((self._clean(a), rel.lower(), self._clean(b)))
            elif kind == "role_of":
                a, role, b = groups
                out.append((self._clean(a), role.lower(), self._clean(b)))
            elif kind == "is_a":
                a, _verb, b = groups
                out.append((self._clean(a), "is_a", self._clean(b)))
            elif kind == "located_in":
                a, b = groups
                out.append((self._clean(a), "located_in", self._clean(b)))
            elif kind == "part_of":
                a, b = groups
                out.append((self._clean(a), "part_of", self._clean(b)))
            elif kind == "created":
                a, _v, b = groups
                out.append((self._clean(a), "created", self._clean(b)))
            elif kind == "created_by":
                a, _v, b = groups
                out.append((self._clean(a), "created_by", self._clean(b)))
            elif kind == "has":
                a, _v, b = groups
                out.append((self._clean(a), "has", self._clean(b)))
            elif kind == "is":
                a, _verb, b = groups
                b = self._clean(b)
                if re.match(r"^[A-Z]", b):
                    out.append((self._clean(a), "is", b))
                else:
                    out.append((self._clean(a), "attribute", b))
            elif kind == "verb":
                a, verb, b = groups
                verb = verb.lower()
                if verb in RELATION_VERBS:
                    out.append((self._clean(a), verb, self._clean(b)))
            return self._expand(out)
        return []


# ---------------------------------------------------------------------------
# Pattern recognition (min-support)
# ---------------------------------------------------------------------------
class PatternMiner:
    """
    Learns repeated patterns from training data.

    A pattern is only declared *established* once its support reaches
    ``min_support`` -- otherwise it remains *emerging / insufficient evidence*.
    This implements the requirement: "do not declare a pattern true without
    sufficient evidence".
    """

    def __init__(self, min_support: int = 3):
        self.min_support = min_support
        self.predicate_counts: Dict[str, int] = {}
        self.cooccurrence: Dict[frozenset, int] = {}

    def record(self, subj: Optional[str], pred: Optional[str], obj: Optional[str],
               sentence_entities: List[str]) -> None:
        if pred is not None:
            self.predicate_counts[pred] = self.predicate_counts.get(pred, 0) + 1
        ents = sorted(set(e.lower() for e in sentence_entities if e))
        for i in range(len(ents)):
            for j in range(i + 1, len(ents)):
                key = frozenset({ents[i], ents[j]})
                self.cooccurrence[key] = self.cooccurrence.get(key, 0) + 1

    def is_established(self, a: str, b: str) -> bool:
        return self.cooccurrence.get(frozenset({a.lower(), b.lower()}), 0) >= self.min_support

    def pair_support(self, a: str, b: str) -> int:
        return self.cooccurrence.get(frozenset({a.lower(), b.lower()}), 0)

    def established_pairs(self) -> Dict[Tuple[str, str], int]:
        return {tuple(sorted(k)): v for k, v in self.cooccurrence.items() if v >= self.min_support}

    def predicate_pattern(self, pred: str) -> Dict[str, object]:
        c = self.predicate_counts.get(pred, 0)
        return {"predicate": pred, "support": c, "established": c >= self.min_support}

    def to_dict(self) -> dict:
        return {
            "min_support": self.min_support,
            "predicate_counts": self.predicate_counts,
            "cooccurrence": {",".join(sorted(k)): v for k, v in self.cooccurrence.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PatternMiner":
        pm = cls(min_support=d.get("min_support", 3))
        pm.predicate_counts = d.get("predicate_counts", {})
        pm.cooccurrence = {frozenset(k.split(",")): v for k, v in d.get("cooccurrence", {}).items()}
        return pm


# ---------------------------------------------------------------------------
# Incremental naive-Bayes intent classifier (genuine online learning)
# ---------------------------------------------------------------------------
WH_WORDS = {"who", "what", "where", "when", "which", "why", "how"}


class IntentClassifier:
    """A multinomial naive Bayes that learns one example at a time."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.classes: List[str] = []
        self.class_word_counts: Dict[str, Dict[str, int]] = {}
        self.class_total: Dict[str, int] = {}
        self.class_prior: Dict[str, int] = {}
        self.vocab: Set[str] = set()

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        toks = re.findall(r"[a-z0-9]+", text.lower())
        return [t for t in toks if t in WH_WORDS or t not in STOPWORDS]

    def train(self, text: str, intent: str) -> None:
        if intent not in self.classes:
            self.classes.append(intent)
            self.class_word_counts[intent] = {}
            self.class_total[intent] = 0
            self.class_prior[intent] = 0
        words = self._tokenize(text)
        for w in words:
            self.class_word_counts[intent][w] = self.class_word_counts[intent].get(w, 0) + 1
            self.class_total[intent] += 1
            self.vocab.add(w)
        self.class_prior[intent] += 1

    def predict(self, text: str) -> Tuple[Optional[str], Dict[str, float]]:
        if not self.classes:
            return None, {}
        words = self._tokenize(text)
        V = len(self.vocab)
        total_prior = sum(self.class_prior.values())
        scores: Dict[str, float] = {}
        for c in self.classes:
            prior = math.log((self.class_prior[c] + 1) / (total_prior + len(self.classes)))
            s = prior
            denom = self.class_total[c] + self.alpha * V
            for w in words:
                cnt = self.class_word_counts[c].get(w, 0)
                s += math.log((cnt + self.alpha) / denom)
            scores[c] = s
        best = max(scores, key=scores.get)
        return best, scores

    def to_dict(self) -> dict:
        return {
            "alpha": self.alpha,
            "classes": self.classes,
            "class_word_counts": self.class_word_counts,
            "class_total": self.class_total,
            "class_prior": self.class_prior,
            "vocab": sorted(self.vocab),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "IntentClassifier":
        ic = cls(alpha=d.get("alpha", 1.0))
        ic.classes = d.get("classes", [])
        ic.class_word_counts = d.get("class_word_counts", {})
        ic.class_total = d.get("class_total", {})
        ic.class_prior = d.get("class_prior", {})
        ic.vocab = set(d.get("vocab", []))
        return ic


# ---------------------------------------------------------------------------
# Core learning engine
# ---------------------------------------------------------------------------
class EverythingModel:
    """The complete, self-contained learning model."""

    def __init__(self) -> None:
        self.processor = TextProcessor()
        self.entity_index: Dict[str, str] = {}          # lower -> canonical
        self.entities: Dict[str, EntityStat] = {}
        self.relations: Dict[str, Relation] = {}         # key -> Relation
        self.patterns = PatternMiner(min_support=3)
        self.classifier = IntentClassifier()
        self.rel_stats: Dict[str, IncrementalStats] = {}  # predicate -> stats
        self.stats: Dict[str, int] = {
            "train_calls": 0,
            "sentences_processed": 0,
            "facts_trained": 0,
            "duplicates_seen": 0,
            "conflicts_detected": 0,
            "questions_asked": 0,
            "questions_answered": 0,
            "questions_unknown": 0,
        }
        self.created_at = self._now()
        self.dirty = False

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    @staticmethod
    def _rel_key(subj: str, pred: str, obj: str) -> str:
        return f"{subj.lower()}||{pred.lower()}||{obj.lower()}"

    def _register_entity(self, name: str) -> str:
        key = name.strip().lower()
        if key in self.entity_index:
            canon = self.entity_index[key]
            self.entities[canon].count += 1
            self.entities[canon].last_seen = self._now()
            return canon
        canon = name.strip()
        self.entity_index[key] = canon
        self.entities[canon] = EntityStat(name=canon, count=1,
                                           first_seen=self._now(), last_seen=self._now())
        return canon

    @staticmethod
    def _confidence(evidence: int) -> float:
        return round(min(0.98, 0.55 + 0.09 * evidence), 3)

    # -- TRAIN (learning + information processing) -------------------------
    def train(self, text: str, source: str = "user") -> dict:
        """Process text, extract facts, and learn from them incrementally."""
        summary = {
            "new_facts": 0,
            "duplicates": 0,
            "conflicts": 0,
            "sentences": 0,
            "entities": set(),
        }
        sentences = self.processor.split_sentences(text)
        now = self._now()
        for sent in sentences:
            triples = self.processor.extract_triples(sent)
            if not triples:
                ents = self.processor.extract_entities(sent)
                if len(ents) >= 2:
                    self.patterns.record(None, None, None, [self._register_entity(e) for e in ents])
                continue
            summary["sentences"] += 1
            sent_entities: List[str] = []
            for subj, pred, obj in triples:
                subj_c = self._register_entity(subj)
                obj_c = self._register_entity(obj)
                sent_entities.append(subj_c)
                sent_entities.append(obj_c)
                status, rel = self._add_relation(subj_c, pred, obj_c, source, now)
                # Predicate observations feed the predicate-frequency pattern.
                self.patterns.record(subj_c, pred, obj_c, [])
                summary["entities"].add(subj_c)
                summary["entities"].add(obj_c)
                if status == "new":
                    summary["new_facts"] += 1
                elif status == "duplicate":
                    summary["duplicates"] += 1
                if rel.conflicts:
                    summary["conflicts"] = max(summary["conflicts"], len(rel.conflicts))
            self.patterns.record(None, None, None, sent_entities)
            self.stats["sentences_processed"] += 1

        self.stats["train_calls"] += 1
        self.stats["facts_trained"] += summary["new_facts"]
        self.stats["duplicates_seen"] += summary["duplicates"]
        self.stats["conflicts_detected"] += summary["conflicts"]
        self.dirty = True
        summary["entities"] = sorted(summary["entities"])
        return summary

    def train_file(self, path: str, source: Optional[str] = None) -> dict:
        src = source or os.path.basename(path)
        with open(path, "r", encoding="utf-8") as fh:
            return self.train(fh.read(), source=src)

    def _add_relation(self, subj: str, pred: str, obj: str, source: str, now: str):
        key = self._rel_key(subj, pred, obj)
        if key in self.relations:
            r = self.relations[key]
            r.evidence += 1
            r.sources.add(source)
            r.last_seen = now
            r.confidence = self._confidence(r.evidence)
            return "duplicate", r
        rel = Relation(
            key=key, subject=subj, predicate=pred, object=obj,
            confidence=self._confidence(1), evidence=1, sources={source},
            first_seen=now, last_seen=now, conflicts=[],
        )
        # Contradiction detection for single-valued predicates.
        if pred in EXCLUSIVE_PREDICATES:
            for other in self.relations.values():
                if (other.subject == subj and other.predicate == pred
                        and other.object != obj):
                    rel.conflicts.append(other.key)
                    other.conflicts.append(key)
        self.relations[key] = rel
        self.entities[subj].relations += 1
        self.entities[obj].relations += 1
        # Incremental relationship-strength statistics.
        self.rel_stats.setdefault(pred, IncrementalStats()).update(rel.confidence)
        return "new", rel

    # -- retrieval --------------------------------------------------------
    def find_relations(self, entity: Optional[str] = None, predicate: Optional[str] = None,
                       other: Optional[str] = None) -> List[Relation]:
        out: List[Relation] = []
        for r in self.relations.values():
            if entity is not None and r.subject != entity and r.object != entity:
                continue
            if predicate is not None and r.predicate != predicate:
                continue
            if other is not None and r.object != other and r.subject != other:
                continue
            out.append(r)
        return out

    def _facts_about(self, entity: str, preds: Optional[Tuple[str, ...]] = None) -> List[Relation]:
        out = []
        for r in self.relations.values():
            if r.subject == entity and (preds is None or r.predicate in preds):
                out.append(r)
        return out

    def _relations_between(self, a: str, b: str) -> List[Relation]:
        out = []
        for r in self.relations.values():
            if (r.subject == a and r.object == b) or (r.subject == b and r.object == a):
                out.append(r)
        return out

    def recall(self, query: str) -> dict:
        """Retrieve stored facts / entities matching a free-text query."""
        q = query.lower().strip()
        matched_relations = []
        for key, r in self.relations.items():
            hay = f"{r.subject} {r.predicate} {r.object}".lower()
            if q in hay or q in r.subject.lower() or q in r.object.lower() or q in r.predicate.lower():
                matched_relations.append(r)
        matched_entities = {e for e in self.entities if q in e.lower()}
        for r in matched_relations:
            matched_entities.add(r.subject)
            matched_entities.add(r.object)
        return {"relations": matched_relations, "entities": sorted(matched_entities)}

    # -- ASK (question answering) ----------------------------------------
    def _wh_word(self, norm: str) -> Optional[str]:
        for w in ("who", "what", "where", "when", "which", "why", "how"):
            if re.search(r"\b" + w + r"\b", norm):
                return w
        return None

    def _link_entities(self, text: str) -> List[str]:
        found: List[str] = []
        low = text.lower()
        for canon in self.entities:
            if re.search(r"\b" + re.escape(canon.lower()) + r"\b", low):
                found.append(canon)
        for phrase in self.processor.ENTITY_RE.findall(text):
            c = self.entity_index.get(phrase.lower())
            if c and c not in found:
                found.append(c)
        return found

    def ask(self, question: str) -> dict:
        """Answer a question from stored knowledge, with evidence. No hardcoding."""
        self.stats["questions_asked"] += 1
        q = (question or "").strip()
        if not q:
            return self._unknown("Please ask a question.")
        norm = re.sub(r"[?!.\s]+$", "", self.processor.normalize(q))
        wh = self._wh_word(norm)
        entities = self._link_entities(q)
        intent = None
        results: List[Relation] = []

        # Capital: what is the capital of X?
        if wh == "what" and "capital" in norm and "of" in norm:
            m = re.search(r"of\s+([A-Za-z][\w\s]+?)$", norm) or re.search(r"of\s+(\w+)", norm)
            if m:
                e = self.entity_index.get(m.group(1).strip().lower())
                if e:
                    results = self.find_relations(predicate="capital", other=e)
                    intent = "capital"

        # Definition:  what/who is X?  (try each linked entity)
        if not results and wh in ("what", "who") and re.search(r"\b(is|are|was|were)\b", norm):
            for e in entities:
                res = self._facts_about(e, ("is_a", "is", "attribute"))
                if res:
                    results = res
                    intent = "definition"
                    break

        # Location: where ... ?  (try each linked entity)
        if not results and wh == "where":
            for e in entities:
                res = self.find_relations(entity=e, predicate="located_in")
                res += self.find_relations(entity=e, predicate="born_in")
                res += self.find_relations(entity=e, predicate="part_of")
                if res:
                    results = res
                    intent = "location"
                    break

        # Creator: who/what created X?  (try each linked entity)
        if not results and wh in ("who", "what") and re.search(
                r"(creat|found|invent|discover|build|made|develop)\w*", norm):
            for e in entities:
                res = self.find_relations(entity=e, predicate="created_by")
                res += self.find_relations(predicate="created", other=e)
                if res:
                    results = res
                    intent = "creator"
                    break

        # Creation: what did X create?  (try each linked entity)
        if (not results and wh == "what"
                and re.search(r"(creat|found|invent|discover|build|made|develop)\w*", norm)
                and re.search(r"\b(did|does|do)\b", norm)):
            for e in entities:
                res = self.find_relations(entity=e, predicate="created")
                if res:
                    results = res
                    intent = "creation"
                    break

        # Possession: what has X? / X has what?
        if not results and wh == "what" and re.search(r"\b(has|have)\b", norm):
            for e in entities:
                res = self.find_relations(entity=e, predicate="has")
                if res:
                    results = res
                    intent = "possession"
                    break

        # Relationship between two named entities.
        if not results and len(entities) >= 2:
            results = self._relations_between(entities[0], entities[1])
            intent = "relationship"

        # Fallback: any facts known about the entity.
        if not results and entities:
            for e in entities:
                res = self._facts_about(e)
                if res:
                    results = res
                    intent = "entity_facts"
                    break

        if not results:
            self.stats["questions_unknown"] += 1
            if entities:
                return self._unknown(
                    f"I know about {', '.join(entities)}, but I have no facts that "
                    f"directly answer that question. Use RECALL or TRAIN me more.",
                    entities=entities)
            return self._unknown(
                "I don't have information to answer that. My knowledge base does "
                "not contain relevant facts. Use TRAIN to teach me.")

        self.stats["questions_answered"] += 1
        return self._compose_answer(results, intent, entities)

    def _unknown(self, message: str, entities: Optional[List[str]] = None) -> dict:
        return {"known": False, "answer": message,
                "evidence": [], "confidence": 0.0,
                "intent": None, "entities": entities or []}

    def _compose_answer(self, results: List[Relation], intent: str,
                        entities: List[str]) -> dict:
        results = sorted(results, key=lambda r: (r.confidence * r.evidence), reverse=True)
        top = results[:3]
        lines = []
        for r in top:
            lines.append(f"{r.subject} {r.predicate.replace('_', ' ')} {r.object}.")
        confidence = round(sum(r.confidence for r in top) / len(top), 3)
        evidence = [{
            "fact": f"{r.subject} {r.predicate} {r.object}",
            "confidence": r.confidence,
            "evidence": r.evidence,
            "sources": sorted(r.sources),
        } for r in top]
        conflicting = any(bool(r.conflicts) for r in top)
        answer = " ".join(lines)
        if conflicting:
            answer += (" Note: I hold conflicting information about this in my "
                       "knowledge base; the answer reflects the best-supported fact(s).")
        return {"known": True, "answer": answer, "evidence": evidence,
                "confidence": confidence, "intent": intent, "entities": entities}

    # -- STATUS -----------------------------------------------------------
    def status(self) -> dict:
        conflicts = sum(1 for r in self.relations.values() if r.conflicts)
        established = self.patterns.established_pairs()
        return {
            "model_version": MODEL_VERSION,
            "entities": len(self.entities),
            "relations": len(self.relations),
            "unique_predicates": len({r.predicate for r in self.relations.values()}),
            "conflicts": conflicts,
            "established_patterns": len(established),
            "min_support": self.patterns.min_support,
            "questions_asked": self.stats["questions_asked"],
            "questions_answered": self.stats["questions_answered"],
            "questions_unknown": self.stats["questions_unknown"],
            "train_calls": self.stats["train_calls"],
            "facts_trained": self.stats["facts_trained"],
            "duplicates_seen": self.stats["duplicates_seen"],
            "top_entities": sorted(self.entities.items(),
                                    key=lambda kv: kv[1].count, reverse=True)[:10],
            "established_pattern_list": [list(k) for k in established.keys()],
        }

    # -- persistence ------------------------------------------------------
    def save(self, path: str) -> str:
        directory = os.path.dirname(path)
        if directory and not os.path.isdir(directory):
            os.makedirs(directory, exist_ok=True)
        payload = {
            "version": MODEL_VERSION,
            "created_at": self.created_at,
            "saved_at": self._now(),
            "entity_index": self.entity_index,
            "entities": {k: asdict(v) for k, v in self.entities.items()},
            "relations": [r.to_dict() for r in self.relations.values()],
            "patterns": self.patterns.to_dict(),
            "classifier": self.classifier.to_dict(),
            "rel_stats": {k: v.to_dict() for k, v in self.rel_stats.items()},
            "stats": self.stats,
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        self.dirty = False
        return path

    def load(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if payload.get("version") != MODEL_VERSION:
            # Strict version check: only the current on-disk format is accepted.
            raise ValueError(f"Unsupported model version: {payload.get('version')}")
        self.created_at = payload.get("created_at", self._now())
        self.entity_index = payload.get("entity_index", {})
        self.entities = {k: EntityStat(**v) for k, v in payload.get("entities", {}).items()}
        self.relations = {r["key"]: Relation.from_dict(r) for r in payload.get("relations", [])}
        self.patterns = PatternMiner.from_dict(payload.get("patterns", {}))
        self.classifier = IntentClassifier.from_dict(payload.get("classifier", {}))
        self.rel_stats = {k: IncrementalStats.from_dict(v) for k, v in payload.get("rel_stats", {}).items()}
        self.stats = payload.get("stats", self.stats)
        self.dirty = False
        return True

    def reset(self) -> None:
        self.__init__()

    # -- convenience for the demo / tests ---------------------------------
    def train_intent(self, text: str, intent: str) -> None:
        self.classifier.train(text, intent)


# ---------------------------------------------------------------------------
# Terminal interface
# ---------------------------------------------------------------------------
class Terminal:
    BANNER = (
        "\n"
        "  ╔══════════════════════════════════════════════════════════╗\n"
        "  ║   EVERYTHING V1  -- local, self-contained learning model   ║\n"
        "  ╚══════════════════════════════════════════════════════════╝\n"
        "  Commands:  TRAIN <text> | ASK <question> | RECALL <query>\n"
        "             STATUS | SAVE | LOAD <file> | HELP | EXIT\n"
        "  Tips:  TRAIN --file <path>   trains from a text file.\n"
        "         Multi-sentence text is allowed in TRAIN.\n"
    )

    def __init__(self, model: EverythingModel, knowledge_path: str):
        self.model = model
        self.knowledge_path = knowledge_path

    def run(self) -> None:
        print(self.BANNER)
        if os.path.exists(self.knowledge_path):
            self.model.load(self.knowledge_path)
            print(f"  Loaded existing knowledge from {self.knowledge_path}\n")
        while True:
            try:
                line = input("EVERYTHING> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n  (interrupted) saving and exiting.")
                self._safe_save()
                break
            if not line:
                continue
            cmd = line.split()[0].upper()
            rest = line[len(line.split()[0]):].strip()
            try:
                if cmd == "TRAIN":
                    self._cmd_train(rest)
                elif cmd == "ASK":
                    self._cmd_ask(rest)
                elif cmd == "RECALL":
                    self._cmd_recall(rest)
                elif cmd == "STATUS":
                    self._cmd_status()
                elif cmd == "SAVE":
                    self._cmd_save(rest)
                elif cmd == "LOAD":
                    self._cmd_load(rest)
                elif cmd == "HELP":
                    print(self.BANNER)
                elif cmd in ("EXIT", "QUIT"):
                    self._safe_save()
                    print("  Goodbye. Knowledge preserved.")
                    break
                else:
                    print(f"  Unknown command: {cmd}. Type HELP.")
            except Exception as exc:  # noqa: BLE001 -- keep the REPL alive
                print(f"  Error: {exc}")

    # -- command handlers ------------------------------------------------
    def _cmd_train(self, rest: str) -> None:
        if rest.lower().startswith("--file"):
            path = rest[len("--file"):].strip()
            if not path:
                print("  Usage: TRAIN --file <path>")
                return
            if not os.path.exists(path):
                print(f"  File not found: {path}")
                return
            summary = self.model.train_file(path)
            print(f"  Trained from {path}: +{summary['new_facts']} new facts, "
                  f"{summary['duplicates']} duplicates, {summary['conflicts']} conflicts.")
            return
        if not rest:
            print("  Usage: TRAIN <text>   or   TRAIN --file <path>")
            return
        summary = self.model.train(rest)
        print(f"  Learned: +{summary['new_facts']} new facts, "
              f"{summary['duplicates']} duplicate(s), {summary['conflicts']} conflict(s) "
              f"from {summary['sentences']} sentence(s).")

    def _cmd_ask(self, rest: str) -> None:
        if not rest:
            print("  Usage: ASK <question>")
            return
        ans = self.model.ask(rest)
        if ans["known"]:
            print(f"  A: {ans['answer']}")
            print(f"  (confidence={ans['confidence']}, intent={ans['intent']})")
            for ev in ans["evidence"]:
                print(f"     - {ev['fact']}  [conf={ev['confidence']}, "
                      f"evidence={ev['evidence']}, sources={ev['sources']}]")
        else:
            print(f"  A: {ans['answer']}")

    def _cmd_recall(self, rest: str) -> None:
        if not rest:
            print("  Usage: RECALL <query>")
            return
        res = self.model.recall(rest)
        if not res["relations"] and not res["entities"]:
            print(f"  No stored knowledge matches '{rest}'.")
            return
        if res["entities"]:
            print(f"  Entities: {', '.join(res['entities'])}")
        print(f"  Facts ({len(res['relations'])}):")
        for r in res["relations"][:25]:
            print(f"     - {r.subject} {r.predicate} {r.object} "
                  f"(conf={r.confidence}, evidence={r.evidence})")

    def _cmd_status(self) -> None:
        s = self.model.status()
        print("  ── Model status ─────────────────────────────")
        print(f"  Entities           : {s['entities']}")
        print(f"  Relations (facts)  : {s['relations']}")
        print(f"  Unique predicates  : {s['unique_predicates']}")
        print(f"  Conflicts          : {s['conflicts']}")
        print(f"  Established patterns: {s['established_patterns']} "
              f"(min_support={s['min_support']})")
        print(f"  Questions asked    : {s['questions_asked']}")
        print(f"  Questions answered : {s['questions_answered']}")
        print(f"  Questions unknown  : {s['questions_unknown']}")
        print(f"  Train calls        : {s['train_calls']}")
        if s["established_pattern_list"]:
            print("  Patterns: " + "; ".join(" & ".join(p) for p in s["established_pattern_list"]))
        print("  ────────────────────────────────────────────")

    def _cmd_save(self, rest: str) -> None:
        path = rest.strip() or self.knowledge_path
        saved = self.model.save(path)
        print(f"  Knowledge saved to {saved}")

    def _cmd_load(self, rest: str) -> None:
        path = rest.strip() or self.knowledge_path
        if self.model.load(path):
            print(f"  Loaded knowledge from {path}")
        else:
            print(f"  Could not load {path}")

    def _safe_save(self) -> None:
        try:
            if self.model.dirty:
                self.model.save(self.knowledge_path)
                print(f"  Auto-saved knowledge to {self.knowledge_path}")
        except Exception as exc:  # noqa: BLE001
            print(f"  Warning: could not auto-save: {exc}")


# ---------------------------------------------------------------------------
# Built-in self-demonstration
# ---------------------------------------------------------------------------
def run_demo(model: EverythingModel) -> None:
    print("\n=== EVERYTHING V1 -- SELF DEMONSTRATION ===\n")
    corpus = (
        "France is a country. Paris is the capital of France. "
        "The Eiffel Tower is in Paris. Paris is in France. "
        "Einstein developed the theory of relativity. "
        "The theory of relativity was developed by Einstein. "
        "Newton was born in England. Newton developed the laws of motion. "
        "The Sun is a star. The Sun is in the solar system. "
        "Alice and Bob are researchers. Alice works with Bob. "
        "Alice and Bob published a paper. Alice and Bob won an award. "
        "Alice and Bob teach a class."
    )
    summary = model.train(corpus, source="demo")
    print(f"[TRAIN] new facts={summary['new_facts']}, "
          f"duplicates={summary['duplicates']}, conflicts={summary['conflicts']}")

    checks = [
        ("What is the capital of France?", "Paris"),
        ("Where is the Eiffel Tower?", "Paris"),
        ("Who developed the theory of relativity?", "Einstein"),
        ("What did Einstein develop?", "theory of relativity"),
        ("What is the Sun?", "star"),
        ("Where was Newton born?", "England"),
    ]
    passed = 0
    for question, expect in checks:
        ans = model.ask(question)
        ok = ans["known"] and expect.lower() in ans["answer"].lower()
        passed += int(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] Q: {question}")
        print(f"        A: {ans['answer']}")

    # Unknown detection
    unk = model.ask("What is the price of tea in China?")
    print(f"[{'PASS' if not unk['known'] else 'FAIL'}] Unknown question handled.")
    passed += int(not unk["known"])

    # Pattern recognition (Alice & Bob repeated)
    est = model.patterns.is_established("alice", "bob")
    print(f"[{'PASS' if est else 'FAIL'}] Repeated Alice/Bob co-occurrence established "
          f"(support={model.patterns.pair_support('alice','bob')}).")
    passed += int(est)

    print(f"\n=== Demo checks passed: {passed}/{len(checks) + 2} ===\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EVERYTHING V1 -- local learning model")
    p.add_argument("--knowledge", default=DEFAULT_KNOWLEDGE_PATH,
                   help="Path to the knowledge JSON file.")
    p.add_argument("--train-file", help="Train from a text file at startup and exit.")
    p.add_argument("--ask", help="Ask a single question and exit.")
    p.add_argument("--status", action="store_true", help="Print status and exit.")
    p.add_argument("--demo", action="store_true", help="Run the built-in demonstration.")
    p.add_argument("--reset", action="store_true", help="Start with an empty model.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    model = EverythingModel()
    if not args.reset and os.path.exists(args.knowledge):
        model.load(args.knowledge)

    if args.demo:
        run_demo(model)
        return 0

    if args.train_file:
        summary = model.train_file(args.train_file)
        print(f"Trained +{summary['new_facts']} new facts from {args.train_file}.")
        model.save(args.knowledge)
        return 0

    if args.ask:
        ans = model.ask(args.ask)
        if ans["known"]:
            print(ans["answer"])
            for ev in ans["evidence"]:
                print(f"  evidence: {ev['fact']} (conf={ev['confidence']}, n={ev['evidence']})")
        else:
            print(ans["answer"])
        return 0

    if args.status:
        for k, v in model.status().items():
            print(f"{k}: {v}")
        return 0

    Terminal(model, args.knowledge).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
