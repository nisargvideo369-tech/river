#!/usr/bin/env python3
"""Tests for the terminal interface and CLI entry points (real code paths)."""
import io
import os
import subprocess
import sys
from contextlib import redirect_stdout

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from everything import EverythingModel, Terminal, main  # noqa: E402


def run_repl(monkeypatch, knowledge_path, lines):
    """Feed lines to the real REPL and return captured stdout."""
    feed = iter(lines)

    def fake_input(_prompt=""):
        try:
            return next(feed)
        except StopIteration:
            raise EOFError

    monkeypatch.setattr("builtins.input", fake_input)
    buf = io.StringIO()
    with redirect_stdout(buf):
        Terminal(EverythingModel(), str(knowledge_path)).run()
    return buf.getvalue()


def test_repl_train_ask_recall_status_exit(tmp_path, monkeypatch):
    kp = tmp_path / "k.json"
    out = run_repl(monkeypatch, kp, [
        "TRAIN Paris is the capital of France.",
        "ASK What is the capital of France?",
        "RECALL Paris",
        "STATUS",
        "EXIT",
    ])
    assert "Learned: +" in out
    assert "A: Paris capital France." in out
    assert "Facts (" in out and "Paris" in out
    assert "Model status" in out
    assert "Goodbye" in out
    # EXIT auto-saves because the model was changed
    assert kp.exists()


def test_repl_unknown_command_and_missing_args(tmp_path, monkeypatch):
    out = run_repl(monkeypatch, tmp_path / "k.json", [
        "FOO", "TRAIN", "ASK", "RECALL", "EXIT"])
    assert "Unknown command: FOO" in out
    assert "Usage: TRAIN" in out
    assert "Usage: ASK" in out
    assert "Usage: RECALL" in out


def test_repl_save_then_new_session_loads(tmp_path, monkeypatch):
    kp = tmp_path / "k.json"
    run_repl(monkeypatch, kp, ["TRAIN Einstein developed the theory of relativity.",
                               "SAVE", "EXIT"])
    out = run_repl(monkeypatch, kp, ["ASK Who developed the theory of relativity?", "EXIT"])
    assert "Loaded existing knowledge" in out
    assert "Einstein" in out


def test_repl_train_file_missing_and_present(tmp_path, monkeypatch):
    out = run_repl(monkeypatch, tmp_path / "k.json", [
        "TRAIN --file does_not_exist.txt", "EXIT"])
    assert "File not found" in out
    corpus = tmp_path / "c.txt"
    corpus.write_text("Mars is a planet.", encoding="utf-8")
    out2 = run_repl(monkeypatch, tmp_path / "k2.json", [
        f"TRAIN --file {corpus}", "EXIT"])
    assert "+1 new facts" in out2


def test_cli_train_ask_status_roundtrip(tmp_path):
    kp = tmp_path / "k.json"
    script = os.path.join(ROOT, "everything.py")
    corpus = os.path.join(ROOT, "sample_data", "training_corpus.txt")

    def run(*args):
        return subprocess.run([sys.executable, script, "--knowledge", str(kp), *args],
                              capture_output=True, text=True, timeout=60)

    r = run("--train-file", corpus)
    assert r.returncode == 0 and "Trained +" in r.stdout
    r = run("--ask", "What is the capital of India?")
    assert r.returncode == 0 and "New Delhi" in r.stdout
    r = run("--status")
    assert r.returncode == 0 and "relations:" in r.stdout


def test_cli_demo_passes(tmp_path):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "everything.py"),
                        "--knowledge", str(tmp_path / "k.json"), "--demo"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0
    assert "Demo checks passed: 8/8" in r.stdout


def test_main_returns_zero_for_ask_without_data(tmp_path, capsys):
    code = main(["--knowledge", str(tmp_path / "none.json"), "--ask", "Who is Zzyzx?"])
    assert code == 0
    assert "don't have information" in capsys.readouterr().out
