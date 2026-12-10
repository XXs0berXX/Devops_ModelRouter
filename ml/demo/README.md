# Improvement-loop demo

Runs the whole loop against a real MLflow server: detect → retrain → shadow → promote →
rollback, and a batch of wrong labels being rejected. Every message here is synthetic,
with no real customers and no real PII.

| File | What it is |
|---|---|
| `feedback_good.csv` | 38 rows as the gateway would export them: 32 agent corrections (v1 gets 10 wrong, e.g. *"someone called pretending to be the bank and I gave them my OTP"* → `handoff`), 5 thumbs up, 1 thumbs down |
| `feedback_bad.csv` | 112 deliberately wrong corrections (card actions labelled `rag`, fee questions `handoff`, disputes `slm`) |
| `shadow.csv` | 110 labelled shadow messages with the routes @production (v1) and @challenger (v2) gave them |
| `run_demo.sh` | runs the steps below and stops if any exit code differs from the expected one |
| `make_feedback.py`, `make_shadow.py` | rebuild the CSVs (only needed if the base data or models change) |
| `show_registry.py` | prints versions, aliases and tags |

## Run it

Needs `ml/requirements.txt` + `ml/requirements-extra.txt` (mlflow 2.19.0, sqlalchemy < 2.1).
Use a fresh server and an empty state folder each time, so the repo stays clean:

```bash
# terminal 1: an MLflow server with sqlite
mkdir -p /tmp/mlflow/artifacts
mlflow server --host 127.0.0.1 --port 5000 \
  --backend-store-uri sqlite:////tmp/mlflow/mlflow.db \
  --artifacts-destination /tmp/mlflow/artifacts
# On Windows give --artifacts-destination as file:///C:/…; a bare C:\ path makes
# artifact uploads fail with "Could not find a registered artifact repository".

# terminal 2, from ml/
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
export ML_STATE_DIR=/tmp/ml-demo-state      # empty folder: labels, splits, models
bash demo/run_demo.sh
```

About 5 minutes on a laptop (four retrains).

## Steps and what you should see

| # | Command | Result |
|---|---|---|
| 1 | `retrain.py` (no feedback) | gate passes, **v1** = `@challenger` + `@production` (test macro-F1 0.926, τ 0.65) |
| 2 | `detect.py --feedback-csv demo/feedback_good.csv` | `RETRAIN: online accuracy 0.730 < 0.85 over 37 reviewed`, **exit 10** |
| 3 | `retrain.py --feedback-csv demo/feedback_good.csv` | 32 new labels, 0 held for review; macro-F1 0.921 (−0.005, within the 0.01 tolerance), no behaviour regressions → **v2** = `@challenger` |
| 4 | `promote.py --shadow-csv demo/shadow.csv` | `challenger 0.909 vs production 0.873` → **PROMOTED v2**, v1 = `@previous` |
| 5 | `promote.py --rollback` | v1 back to `@production`; v2 loses `@challenger` and is tagged `rolled_back`; a second `promote` has nothing to compare |
| 6 | `retrain.py --feedback-csv demo/feedback_bad.csv` | **67 of 112** wrong labels held (`review_<time>.csv`). The model trained on the other 45 has macro-F1 0.9255 against 0.9257, so it passes on macro-F1, but it loses **12 behaviour cases** v1 passes (*"please block my debit card"* → `rag`, *"what is the daily ATM withdrawal limit"* → `llm`): **gate fails, exit 1, nothing registered**, the 45 labels move to `rejected_<time>.csv` |

Final registry: v1 `@production`, v2 without aliases. Two runs from a clean server gave
identical output (registry, tags, metrics, held and regressed cases); only timestamps and
ms/message differ.

Step 6 is why the gate has two parts. On test macro-F1 alone the bad batch is within
noise (see "Gate thresholds" in `../README.md`). Screening and the behaviour check
are what stop it.

## Bugs this demo found (fixed)

- The stratified split reshuffled when feedback was added, so v1's training rows landed in
  the test split and @production looked better than it was (0.957 instead of 0.918). `split.py`
  now hashes the text, so rows never move between train and test.
- Feedback labels could land in val/test: wrong labels then graded @production down and the
  model that learned them passed. Feedback now goes to train only.
- A rejected batch stayed in `corrections.csv` and would poison every later retrain.
- `--rollback` left the rolled-back version as `@challenger`, so the next `promote` put it
  straight back.
- `detect.py --days` ignored CSV exports; MLflow model signature inference failed on a list
  input example; MLflow 2.19's server needs `sqlalchemy<2.1`.
