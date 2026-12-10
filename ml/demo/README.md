# Improvement-loop demo

Runs the whole loop against a real MLflow server: detect → retrain → shadow → promote →
rollback, and a batch of wrong labels being rejected. Every message here is synthetic,
with no real customers and no real PII.

| File | What it is |
|---|---|
| `feedback_good.csv` | 38 rows as the gateway would export them: 32 agent corrections (v1 gets 10 wrong, e.g. *"someone called pretending to be the bank and I gave them my OTP"* → `handoff`), 5 thumbs up, 1 thumbs down |
| `feedback_bad.csv` | 112 deliberately wrong corrections (card actions labelled `rag`, fee questions `handoff`, disputes `slm`) |
| `shadow.csv` | 100 labelled shadow messages with the routes @production (v1) and @challenger (v2) gave them: **new messages of the same kinds the agents corrected (40), plus unrelated traffic (60)**, labelled by the training data's conventions. None is in or near the training data: max similarity to anything the models train on (`labelled.csv` incl. seeds, original and augmented text, and `feedback_good.csv`) is **0.721** (median 0.448; character 3–5-gram TF-IDF cosine, `scripts/check_overlap.py`), below the 0.8 near-duplicate line and the team set's 0.777. `make_shadow.py` refuses to write a message at ≥ 0.8 |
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
| 1 | `retrain.py` (no feedback) | gate passes, **v1** = `@challenger` + `@production` (test macro-F1 0.928, τ 0.76) |
| 2 | `detect.py --feedback-csv demo/feedback_good.csv` | `RETRAIN: online accuracy 0.730 is 0.206 below the production baseline 0.936 (max drop 0.05) …; online accuracy 0.730 < 0.85 …`, **exit 10** (both the relative and the absolute check fire) |
| 3 | `retrain.py --feedback-csv demo/feedback_good.csv` | 31 new labels, 1 held for review (it disagrees with a confident v1); macro-F1 0.9294 vs 0.9285, no behaviour regressions → **v2** = `@challenger` (τ 0.79) |
| 4 | `promote.py --shadow-csv demo/shadow.csv` | `challenger 0.700 vs production 0.680 … paired bootstrap 95% CI [+0.000, +0.050], McNemar p 0.500, not significant` → **PROMOTED v2** (the demo rule only needs challenger ≥ production), v1 = `@previous`. On the corrected kinds v2 gets 0.825 vs 0.775; on unrelated traffic both get 0.617. The difference is 2 messages: **100 shadow messages cannot show a significant difference**; live, use 300–500 and require the CI's lower bound > 0 |
| 5 | `promote.py --rollback` | v1 back to `@production`; v2 loses `@challenger` and is tagged `rolled_back`; a second `promote` has nothing to compare |
| 6 | `retrain.py --feedback-csv demo/feedback_bad.csv` | **81 of 112** wrong labels held (`review_<time>.csv`). The model trained on the other 31 has macro-F1 0.9202 against 0.9285 (−0.008, inside the 0.01 tolerance) and auto-route precision 0.963, so the metric gate passes. The behaviour check fails it on rule (b): **7 of 32** cases v1 gets right or would clarify would now be auto-routed wrongly (*"please block my debit card"* and 6 variants → `rag` above the challenger's τ). Rule (a) finds 0 of 187. **Gate fails, exit 1, nothing registered**; the 31 labels move to `rejected_<time>.csv` |

Final registry: v1 `@production`, v2 without aliases. Two runs from a clean server gave
identical output (registry, tags, metrics, held and regressed cases); only timestamps and
ms/message differ.

Step 6 shows the layers (see "Defence in layers" in `../README.md`). Screening holds 81
of the 112 wrong labels; on test macro-F1 the model trained on the rest is within noise
(−0.008); the behaviour check is what stops it. If a batch ever got past the gate, the
shadow comparison (step 4) is the next layer before `@production` changes.

**Why shadow accuracy is only ~0.7.** The earlier `shadow.csv` reused 70 test-split
messages and close paraphrases of the agent corrections (50 of 110 were exact copies of
training-data text, median similarity 0.82), which flattered both models (0.873 / 0.909).
The new one is written from scratch and is as far from the training data as the team set
is. On it the models do as on the team set: unfamiliar phrasing such as *"order me a 25
leaf cheque book"* or *"set my IBFT limit to 200,000"* goes to handoff. That is the honest
number for new traffic, and the reason the loop exists.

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
