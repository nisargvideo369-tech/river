#!/usr/bin/env bash
# EVERYTHING V1 launcher
# Usage:
#   ./launch.sh                 # interactive terminal interface
#   ./launch.sh demo            # built-in self-demonstration
#   ./launch.sh train corpus    # train from sample_data/training_corpus.txt
#   ./launch.sh ask "question"  # ask a single question
#   ./launch.sh status          # print model status
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-python3}"

if [ ! -x "$(command -v "$PYTHON")" ]; then
  PYTHON=python
fi

case "${1:-interactive}" in
  interactive)
    "$PYTHON" everything.py
    ;;
  demo)
    "$PYTHON" everything.py --demo
    ;;
  train)
    DATA_FILE="${2:-sample_data/training_corpus.txt}"
    "$PYTHON" everything.py --train-file "$DATA_FILE"
    ;;
  ask)
    shift
    "$PYTHON" everything.py --ask "$*"
    ;;
  status)
    "$PYTHON" everything.py --status
    ;;
  test)
    "$PYTHON" -m pytest tests/ -v
    ;;
  *)
    echo "Usage: $0 [interactive|demo|train|ask|status|test]"
    exit 1
    ;;
esac
