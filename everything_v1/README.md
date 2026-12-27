# EVERYTHING V1

A self-contained, locally trainable learning model. It learns facts from text you give it,
keeps them with their sources and evidence counts, recognises repeated patterns and
relationships, answers questions from what it has learned (and says "I don't know" when it
has no evidence), and persists everything to disk.

- **No LLM and no external AI API.** Nothing is sent over the network.
- **Core engine in one file:** `everything.py` (Python standard library only).
- **CPU only, offline, low memory.** Knowledge is a JSON file in `data/`.

## Requirements

- Python 3.12 is the target. The code was verified on Python 3.11.2 (see Limitations).
- `pytest` (only for the test suite).

## Installation

```bash
cd everything_v1
python3 -m venv .venv            # optional
. .venv/bin/activate
pip install -r requirements.txt  # installs pytest only
```

No other packages are needed to run the system.

## Running

```bash
./launch.sh                      # interactive terminal
./launch.sh demo                 # built-in self-check on a small corpus
./launch.sh train               # learn sample_data/training_corpus.txt
./launch.sh ask "What is the capital of India?"
./launch.sh status
./launch.sh test                 # run the automated test suite
```

Or directly: `python3 everything.py --help`.

### Terminal commands

| Command | Action |
|---|---|
| `TRAIN <text>` | Learn from one or more sentences typed on the line. |
| `TRAIN --file <path>` | Learn from a text file. |
| `ASK <question>` | Answer from stored knowledge, showing the supporting facts, evidence counts and sources. Says "unknown" when there is no evidence. |
| `RECALL <query>` | List stored facts and entities matching the query. |
| `STATUS` | Entities, facts, conflicts, established patterns, question counters. |
| `SAVE [path]` | Save knowledge to `data/knowledge.json` (or the given path). |
| `LOAD [path]` | Load knowledge from a file. |
| `HELP` | Show commands. |
| `EXIT` | Save (if there are unsaved changes) and quit. |

Knowledge is loaded automatically at start-up from `data/knowledge.json` (override with
`--knowledge <path>`). Use `--reset` to start empty.

## How it works

1. **Information processing** — sentences are split; rule-based patterns extract
   `(subject, predicate, object)` facts such as `X is the capital of Y`, `X is in Y`,
   `X developed Y`, `X was born in Y`, `X is a Y`. Compound subjects like
   `Alice and Bob ...` are split into separate facts. Entities are normalised
   (case-insensitive lookup).
2. **Learning** — each fact is stored once. Re-seeing a fact is counted as a duplicate
   and increases its evidence count and confidence (`0.55 + 0.09 × evidence`, capped at 0.98).
   Running (Welford) statistics track confidence per predicate, updated one fact at a time.
3. **Contradictions** — for single-valued predicates (e.g. `is_a`, `capital`,
   `located_in`), a new object for the same subject is stored alongside the old one and both
   are linked as conflicting. Answers that rely on conflicting facts say so.
4. **Pattern recognition** — entity co-occurrence within sentences and predicate frequency
   are counted incrementally. A pattern is reported as *established* only when its support
   reaches `min_support` (default 3); below that it is treated as unproven.
5. **Knowledge graph** — facts are directed edges between entity nodes; they can be
   queried by subject, object or predicate in either direction.
6. **Question answering** — the question is parsed for its wh-word, linked entities and
   key verbs, and the matching facts are retrieved and ranked by confidence × evidence.
   There are no stored answers: every answer is assembled from current stored facts.
7. **Intent classifier** — an incremental multinomial naive-Bayes classifier
   (`IntentClassifier`) learns one labelled example at a time. It is implemented and
   unit-tested, but it is **not** used by `ASK`. Reason: `ASK` already falls back to
   "all facts about any linked entity", so a classifier would only run in cases where no
   entity is linked and there is nothing to retrieve. Wiring it in would add no answers.
   Routing stays rule-based in V1.
8. **Persistence** — the full model state (facts, sources, evidence, patterns, classifier,
   counters) is written as JSON. Restarting the program and loading the file restores it.

## Tests

`pytest` runs 20 tests: 13 in `tests/test_everything.py` (the required checks below) and 7 in `tests/test_terminal.py` (the REPL and CLI commands, run for real through stdin and subprocess).

| # | Requirement | Test |
|---|---|---|
| 1 | Learn new information | `test_learning_from_new_information` |
| 2 | Recall | `test_recall_of_learned_information` |
| 3 | Pattern recognition (and withholding unproven patterns) | `test_pattern_recognition_and_evidence_withholding` |
| 4 | Relationship recognition | `test_relationship_recognition` |
| 5 | Unknown question detection | `test_unknown_question_detection` |
| 6 | Incremental learning | `test_incremental_learning` |
| 7 | Duplicate detection | `test_duplicate_detection` |
| 8 | Contradiction handling | `test_contradiction_handling` |
| 9 | Persistence after restart | `test_persistence_after_restart` |
| 10 | Regression (end-to-end QA) | `test_regression_end_to_end` |
| — | Online intent classifier learns | `test_intent_classifier_incremental_learning` |
| — | Answers are not hard-coded | `test_answers_are_not_hardcoded` |
| — | Contradiction policy configuration | `test_exclusive_predicate_configuration` |

```bash
python3 -m pytest          # or: ./launch.sh test
```

## Dependencies and references

| Project | Use in EVERYTHING V1 |
|---|---|
| **pytest** | Real dependency — test runner only. Not needed to run the system. |
| **River** (online-ml) | Technical reference for incremental learning (learn one example at a time). Its algorithms are not used; the incremental naive-Bayes and running statistics are re-implemented with the standard library. |
| **NetworkX** | Technical reference for graph representation (nodes, directed edges, attribute dicts). Re-implemented as dict-of-records; NetworkX is not a dependency. |

## Limitations (V1, stated honestly)

- **Extraction is rule-based, not a full NLP parser.** It understands the sentence shapes
  listed above. Novel phrasings outside those patterns are not learned as facts. Coverage
  grows only by adding rules to `TextProcessor.RULES` in `everything.py`.
- **Learning means storing and weighting evidence.** Facts are stored with counts,
  confidence and sources. The system does not generalise to new facts from patterns alone
  (no neural model, no inference beyond the stored facts).
- **Contradictions are detected only for predicates listed in `EXCLUSIVE_PREDICATES`.**
  Conflicting facts for other predicates are both kept and not flagged.
- **Question understanding is rule-based.** The `ASK` router uses hand-written wh-word and
  verb rules. The naive-Bayes intent classifier is implemented and tested but is not used
  by `ASK` (see point 7 above). Learning to route paraphrases needs a proper, labelled
  question set, which V1 does not have.
- **Entity linking is string-based.** Pronouns, coreference ("it", "he") and synonyms are
  not resolved.
- **Confidence is a heuristic** (evidence count), not a calibrated probability.
- **Single-user, single-process.** No concurrency control on the JSON file; the last
  writer wins.
- **Memory** is held in Python dicts and grows with the knowledge base; it is suitable for
  thousands to low hundreds of thousands of facts on a laptop, not for web-scale corpora.
- **Python version:** all tests were run on Python 3.11.2. Python 3.12 could not be
  installed in the development sandbox (the interpreter download was blocked by a TLS
  error), so 3.12 compatibility is expected but not verified. The code uses only
  standard-library features available in 3.11+.

## Files

```
everything_v1/
├── everything.py            core engine + terminal interface (single source file)
├── README.md
├── requirements.txt         pytest only
├── pytest.ini
├── .gitignore
├── launch.sh                launcher
├── sample_data/
│   └── training_corpus.txt  sample training text
├── tests/
│   ├── test_everything.py   engine tests (13)
│   └── test_terminal.py     REPL and CLI tests (7)
└── data/                    runtime knowledge file lives here (knowledge.json)
```
