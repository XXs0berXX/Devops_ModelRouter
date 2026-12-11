# Improvement-loop demo

Runs the whole loop against a real MLflow server: detect → retrain → shadow → promote →
rollback, and a batch of wrong labels being rejected. Every message here is synthetic,
with no real customers and no real PII.

| File | What it is |
|---|---|
| `feedback_good.csv` | 38 rows as the gateway would export them: 32 agent corrections (v1 gets 10 wrong, e.g. *"someone called pretending to be the bank and I gave them my OTP"* → `handoff`), 5 thumbs up, 1 thumbs down |
| `feedback_bad.csv` | 112 deliberately wrong corrections (card actions labelled `rag`, fee questions `handoff`, disputes `slm`) |
| `shadow.csv` | 300 labelled shadow messages with the routes @production (v1) and @challenger (v2) gave them: **new messages of the same kinds the agents corrected (120), plus unrelated traffic (180, 45 per route)**, written and labelled by the training data's conventions before any model scored them. None is in or near the training data: max similarity to anything the models train on (`labelled.csv` incl. seeds, original and augmented text, and `feedback_good.csv`) is **0.774** (median 0.443; character 3–5-gram TF-IDF cosine, `scripts/check_overlap.py`), below the 0.8 near-duplicate line; the team set's is 0.777. `make_shadow.py` refuses to write a message at ≥ 0.8 |
| `run_demo.sh` | runs the steps below and stops if any exit code differs from the expected one |
| `review.py` | stands in for the agent's second check of held labels: confirms (good batch) or rejects (bad batch) every row of the newest `review_<time>.csv` |
| `make_feedback.py`, `make_shadow.py` | rebuild the CSVs (only needed if the base data or models change) |
| `show_registry.py` | prints versions, aliases and tags |

## Run it

Needs `ml/requirements.txt` + `ml/requirements-extra.txt` (mlflow 2.19.0, sqlalchemy < 2.1).
Use a fresh server and an empty state folder each time, so the repo stays clean:

```bash
# terminal 1: an MLflow server with sqlite (Linux / macOS)
mkdir -p /tmp/mlflow/artifacts
mlflow server --host 127.0.0.1 --port 5000 \
  --backend-store-uri sqlite:////tmp/mlflow/mlflow.db \
  --artifacts-destination /tmp/mlflow/artifacts

# terminal 2, from ml/
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
export ML_STATE_DIR=/tmp/ml-demo-state      # empty folder: labels, splits, models
bash demo/run_demo.sh
```

**On Windows** the server's `--artifacts-destination` must be a `file:///` URI with
forward slashes; a bare `C:\...` path makes every artifact upload fail with *"Could not
find a registered artifact repository"*. From PowerShell:

```powershell
# terminal 1
New-Item -ItemType Directory -Force C:\mlflow-demo\artifacts | Out-Null
mlflow server --host 127.0.0.1 --port 5000 `
  --backend-store-uri sqlite:///C:/mlflow-demo/mlflow.db `
  --artifacts-destination file:///C:/mlflow-demo/artifacts
```

```bash
# terminal 2 (Git Bash), from ml/
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
export ML_STATE_DIR='C:\mlflow-demo\state'     # empty folder
export PYTHONIOENCODING=utf-8                  # console output has non-ASCII characters
bash demo/run_demo.sh
```

Delete `C:\mlflow-demo` before the next run, so it starts clean. Every demo script
(`run_demo.sh`, `review.py`, `show_registry.py`, `make_feedback.py`, `make_shadow.py`)
runs without warnings; step 1 uses `--no-feedback`, so the first model does not warn about
the missing feedback database. With `python -W default` (deprecation warnings shown) the
only one left is inside MLflow 2.19 itself (`datetime.utcnow()` in
`mlflow/models/model.py`, logged when a model is saved), not in this repo.

About 6 minutes on a laptop (four retrains).

## Steps and what you should see

| # | Command | Result |
|---|---|---|
| 1 | `retrain.py --no-feedback` | gate passes, **v1** = `@challenger` + `@production` (test macro-F1 0.928, τ 0.76) |
| 2 | `detect.py --feedback-csv demo/feedback_good.csv` | `RETRAIN: online accuracy 0.730 is 0.206 below the production baseline 0.936 (max drop 0.05) …; online accuracy 0.730 < 0.85 …`, **exit 10** (both the relative and the absolute check fire) |
| 3 | `retrain.py --feedback-csv demo/feedback_good.csv --screen-only` | **3 of 32** correct corrections held: v1 would auto-route them elsewhere (≥ τ 0.76), e.g. *"my phone was stolen and the thief is sending money from my banking app"* (handoff; v1 said slm 0.96). Nothing trained |
| 3a | `review.py --decision confirm`, then `retrain.py … --confirmed-review reviewed_good.csv` | the reviewer confirms the 3; v2 trains on all **32** labels: macro-F1 0.9228 vs 0.9285 (−0.006, inside the tolerance), no behaviour regressions → **v2** = `@challenger` (τ 0.78). Without the review step the 29 left scored 0.9175 (−0.011) and failed the gate on noise |
| 4 | `promote.py --shadow-csv demo/shadow.csv` | `challenger 0.663 vs production 0.657 … paired bootstrap 95% CI [-0.010, +0.027], McNemar p 0.727, not significant` → **PROMOTED v2**, v1 = `@previous`. **v2 is non-inferior, not better:** on 300 new messages it gets 0.663 vs 0.657 (+0.007, paired bootstrap 95% CI [−0.010, +0.027], McNemar p = 0.73); the two models disagree on only 8 of 300 (5 for v2, 3 for v1). By kind: corrected kinds 0.750 vs 0.742 (CI [−0.025, +0.042]), unrelated traffic 0.606 vs 0.600 (CI [−0.011, +0.028]). The demo promotes it only because `min_gain` is 0.0; under the recommended live rule (CI lower bound > 0) it would **not** be promoted. That is expected: 32 corrections among ~4,250 training rows (train + val; ~5,000 labelled in all) barely move the model. |
| 5 | `promote.py --rollback` | v1 back to `@production`; v2 loses `@challenger` and is tagged `rolled_back`; a second `promote` has nothing to compare |
| 6 | `retrain.py --feedback-csv demo/feedback_bad.csv --screen-only`, `review.py --decision reject` | **95 of 112** wrong labels held (v1 would auto-route them elsewhere); the reviewer rejects all 95 |
| 6a | `retrain.py … --confirmed-review reviewed_bad.csv` | 17 wrong labels get through screening and review: below `--min-new` 20, so **training is skipped**, exit 0; the 17 stay in `corrections.csv`, counted as not yet trained on |
| 6b | `retrain.py --min-new 1 --no-feedback` | adds nothing new, but the 17 pending labels still count (`untrained_labels: 17`); `--min-new 1` forces training to test the gate. Macro-F1 0.9160 vs 0.9285 (**−0.0125**, outside the tolerance) **and** behaviour rule (b) **7 of 32** cases (*"please block my debit card"* and 6 variants → `rag`); rule (a) 0 of 187. **Gate fails, exit 1, nothing registered**; the 17 move to `rejected_<time>.csv`, the 32 trained labels stay |

Final registry: v1 `@production`, v2 without aliases. Everything is seeded: earlier
versions of the demo gave identical output on two clean runs (registry, tags, metrics,
held and regressed cases; only timestamps and ms/message differ).

Step 6 shows the layers (see "Defence in layers" in `../README.md`). Screening holds 95
of the 112 wrong labels and the reviewer rejects them; the 17 that get through are caught
by both the metric gate (just) and the behaviour check. If a batch ever got past the
gate, the shadow comparison (step 4) is the next layer before `@production` changes.

**Why shadow accuracy is only ~0.66.** An earlier `shadow.csv` reused 70 test-split
messages and close paraphrases of the agent corrections (50 of 110 were exact copies of
training-data text, median similarity 0.82), which flattered both models (0.873 / 0.909).
The current one is written from scratch and is as far from the training data as the team
set is. On it the models do as on the team set: unfamiliar phrasing such as *"order me a
25 leaf cheque book"* or *"set my IBFT limit to 200,000"* goes to handoff, and unrelated
everyday traffic is only 0.60 right. That is the honest number for new traffic, and the
reason the loop exists.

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
