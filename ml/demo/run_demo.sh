#!/usr/bin/env bash
# Improvement-loop demo against a real MLflow server (see ml/demo/README.md).
# Needs: MLFLOW_TRACKING_URI (a fresh server) and ML_STATE_DIR (an empty folder).
# Run from ml/:  bash demo/run_demo.sh
set -uo pipefail

: "${MLFLOW_TRACKING_URI:?set MLFLOW_TRACKING_URI, e.g. http://127.0.0.1:5000}"
: "${ML_STATE_DIR:?set ML_STATE_DIR to an empty folder (keeps the repo clean)}"
PY=${PYTHON:-python}

registry() { "$PY" demo/show_registry.py; }
step() { printf '\n=== %s\n' "$*"; }
expect() { # expect <wanted exit code> <command...>
  local want=$1 rc
  shift
  "$@"
  rc=$?
  if [ "$rc" -ne "$want" ]; then
    echo "!!! expected exit $want, got $rc: $*"
    exit 1
  fi
}

step "1. first retrain, no feedback -> v1 @challenger + @production"
expect 0 "$PY" retrain.py --no-feedback
registry

step "2. detect on demo/feedback_good.csv -> exit 10 (retrain needed)"
expect 10 "$PY" detect.py --feedback-csv demo/feedback_good.csv --days 3650 # demo CSVs have fixed dates

step "3. screen the agent corrections -> labels production would auto-route elsewhere are held"
expect 0 "$PY" retrain.py --feedback-csv demo/feedback_good.csv --screen-only

step "3a. a reviewer confirms the held (correct) labels; retrain on all of them -> v2 @challenger"
expect 0 "$PY" demo/review.py --decision confirm --out "$ML_STATE_DIR/reviewed_good.csv"
expect 0 "$PY" retrain.py --feedback-csv demo/feedback_good.csv \
  --confirmed-review "$ML_STATE_DIR/reviewed_good.csv"
registry

step "4. shadow comparison on demo/shadow.csv -> promote v2 (@previous = v1)"
expect 0 "$PY" promote.py --shadow-csv demo/shadow.csv --dry-run
expect 0 "$PY" promote.py --shadow-csv demo/shadow.csv
registry

step "5. rollback -> v1 back in production, v2 loses @challenger"
expect 0 "$PY" promote.py --rollback
expect 0 "$PY" promote.py --shadow-csv demo/shadow.csv # nothing to compare now
registry

step "6. wrong labels in demo/feedback_bad.csv: screening holds most, the reviewer rejects them"
expect 0 "$PY" retrain.py --feedback-csv demo/feedback_bad.csv --screen-only
expect 0 "$PY" demo/review.py --decision reject --out "$ML_STATE_DIR/reviewed_bad.csv"

step "6a. REJECT: retrain on the wrong labels screening let through -> gate fails, nothing registered"
# --min-new 1: only 17 labels are left, below the default 20, so a normal run would skip
# training; force it to show what the gate does with labels screening missed
expect 1 "$PY" retrain.py --feedback-csv demo/feedback_bad.csv \
  --confirmed-review "$ML_STATE_DIR/reviewed_bad.csv" --min-new 1
registry

step "done"
