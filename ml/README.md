# ml/ — data pipeline and router model (Rejaa)

The router reads a customer message (English) and scores four text routes:
`slm`, `rag`, `llm`, `handoff`. Photos never reach it: the gateway sends any image to the
vision backend by input type. The router only returns probabilities; the gateway applies
τ from `policies/policy.yaml`.

## Quick start (laptop)

```bash
pip install -r ml/requirements.txt -r ml/requirements-extra.txt
cd ml
python collect_banking77.py && python collect_cfpb.py && python collect_clinc.py \
  && python collect_bitext.py && python gen_rag_questions.py \
  && python gen_handoff.py && python label.py && python validate.py && python split.py
python train.py                 # deployable candidates; runs go to ./mlruns
python train.py --only embed_lr --out /tmp/embed   # one experiment at a time (see Model comparison)
python evaluate.py              # -> reports/metrics.json
mlflow ui                       # http://127.0.0.1:5000
pytest tests
```

DVC is initialised in `ml/` (`dvc init --subdir`, no remote yet): `dvc repro` runs all of the
above and `dvc.lock` records the data hashes. Every MLflow run and registered model version
is tagged with the git commit and the `data/processed` hash from `dvc.lock`.

After training, `reports/reference.csv` holds the test split's text length, true route,
predicted route and confidence. It is the reference for Evidently drift reports (Ammara,
who owns dashboards and monitoring: `docs/contracts.md` §5 and §7.6) and, via its mean
confidence and below-τ rate, for `detect.py`. `meta.json` and MLflow also record the model
size (MB) and ms/message.

| Stage | Script | Output |
|---|---|---|
| collect_banking77 | `collect_banking77.py`, intent → route in `route_map.py`, 40 per intent | `data/interim/banking77.csv` |
| collect_cfpb | `collect_cfpb.py`, off by default (see below) | `data/interim/cfpb.csv` |
| collect_clinc | `collect_clinc.py`, mapped CLINC150 banking intents + out-of-scope → handoff | `data/interim/clinc.csv` |
| collect_bitext | `collect_bitext.py`, mapped Bitext retail-banking intents, 40 per intent | `data/interim/bitext.csv` |
| gen_rag_questions | `gen_rag_questions.py` + `data/seeds/rag_topics.yaml` | `data/interim/rag_questions.csv` |
| gen_handoff | `gen_handoff.py` + `data/seeds/handoff_seeds.yaml` | `data/interim/handoff.csv` |
| label | `label.py` (+ `data/feedback/corrections.csv`) | `data/labelled.csv` |
| validate | `validate.py`, fails on bad data | `reports/data_validation.json` |
| split | `split.py`, stable hash split 70/15/15 + team test set | `data/processed/*.csv` |
| train | `train.py`, every candidate (plain + calibrated) is an MLflow run, choice and τ by 5-fold CV | `models/router/`, `reports/train_metrics.json` |
| evaluate | `evaluate.py --output …` | `reports/metrics.json` |

**Team test set (frozen):** `data/team/test_messages.csv` holds 100 hand-written messages,
25 per route, in six styles (`author` = `style:…`). Never edit it, never train on it, and
don't read it while writing training data: it is the fixed yardstick across experiments.
`split.py` removes any training row that matches one of its messages.

**CFPB (disabled, `data.cfpb_n: 0`):** the CFPB search API and live bulk file no longer
publish complaint narratives; they are only in the CFPB's
[narratives archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/).
`data/raw/cfpb_complaints.csv` (committed, 0.6 MB) holds 1,982 narratives from
`CCDB_Export_19_June_2026.zip` (checking/savings, credit and prepaid card, money transfer),
already shortened; `scripts/extract_cfpb.py` rebuilds it from the zip.

*Negative result:* adding 500 of them made the router worse on the team test set, so they
are off. The router learned "long or formal = complaint" and sent many `slm`, `rag` and
`handoff` messages to `llm`. The test split looked better only because it then contained
CFPB rows too, which are easy to recognise.

| | without CFPB (`reports/metrics_baseline.json`) | with 500 CFPB rows (`reports/metrics_cfpb.json`) |
|---|---|---|
| team test macro-F1 | 0.720 | 0.614 |
| team test llm F1 (precision / recall) | 0.772 (0.69 / 0.88) | 0.640 (0.48 / 0.96) |
| test split macro-F1 | 0.899 | 0.909 |

## Public data and licences

| Source | Licence | Rows used (params.yaml) | Mapping |
|---|---|---|---|
| [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) (PolyAI) | CC BY 4.0 | 40 per intent (`banking77_per_intent`) | `BANKING77_ROUTE_MAP` |
| [CLINC150](https://huggingface.co/datasets/clinc/clinc_oos), config `plus` (Larson et al., 2019) | CC BY 3.0 | 40 per mapped intent + 150 out-of-scope (`clinc_per_intent`, `clinc_oos_n`) | `CLINC150_ROUTE_MAP` |
| [Bitext retail banking](https://huggingface.co/datasets/bitext/Bitext-retail-banking-llm-chatbot-training-dataset) (Bitext Innovations) | CDLA-Sharing 1.0 | 40 per mapped intent (`bitext_per_intent`) | `BITEXT_ROUTE_MAP` |
| [CFPB complaint narratives archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/) | US government work (public domain) | off (`cfpb_n: 0`) | all → llm |

CLINC150 and Bitext are downloaded on first use and cached in `data/raw/` (not committed).
Only customer messages are used (Bitext's generated answers are ignored). Bitext marks some
inserted words as `<word>`; the brackets are removed. Setting a row-count param to 0 turns
a source off.

**Which sources to keep** is decided by `select_sources.py`: 5-fold cross-validation on
train + val only (never the test split or team set). Each variant trains on its own sources
and is scored on the same held-out rows from every source; each run is logged to MLflow.
Rule: best out-of-fold macro-F1 on all rows, unless macro-F1 on the base rows drops by
more than 0.01. Result (`reports/source_selection.json`, mean of both deployable candidates):

| variant | all rows | base rows | Bitext rows | CLINC150 rows |
|---|---|---|---|---|
| base | 0.801 | 0.912 | 0.627 | 0.477 |
| + Bitext | 0.835 | 0.910 | 0.979 | 0.477 |
| + CLINC150 | 0.877 | 0.907 | 0.687 | 0.876 |
| **+ both (kept)** | **0.905** | 0.904 | 0.979 | 0.882 |

Both are kept. The cost on base rows (−0.007) is close to the limit. CLINC150 also helps
on Bitext's phrasing (0.63 → 0.69), which it never saw.
**Model choice and τ (cross-validated):** `train.py` gets 5-fold out-of-fold probabilities
on train + val for every candidate, plain and sigmoid-calibrated (each its own MLflow run).
Best = highest OOF macro-F1. τ = the lowest threshold ≥ `train.min_tau` (0.50) where OOF
auto-routed precision ≥ `target_precision` + `tau_margin` (0.95 + 0.01). The margin is
headroom: a τ picked on one small val split met 0.95 there but only reached 0.926 on test.
The winner is then refit on all of train + val. `train.calibrate: false`, because
calibration gave the same OOF macro-F1 and coverage with a higher τ. τ is saved in
`models/router/meta.json` and as the MLflow model-version tag `tau`; Zarmeen copies it into
`policies/policy.yaml`.

## Model comparison (deployed: `tfidf_wordchar_lr`)

All four candidates on the same data (`train.py --only <candidate>`, MLflow runs in
`mlruns/`). The model is **chosen by 5-fold CV and the test split only**; the team set is
reported but not used to choose. Peak memory = a fresh Python process that loads the model
and routes 61 messages one at a time, as the gateway does.

| | `tfidf_wordchar_lr` | `tfidf_char_lr` | `tfidf_lgbm` | `embed_lr` |
|---|---|---|---|---|
| 5-fold CV macro-F1 (plain / calibrated) | **0.913** / 0.915 | 0.897 / 0.900 | 0.907 / 0.910 | 0.890 / – |
| test macro-F1 (822) | **0.926** | 0.898 | 0.917 ¹ | 0.900 |
| test auto-route precision | 0.963 | 0.969 | 0.968 | 0.965 |
| test coverage (≥ τ) | **88.6%** | 82.1% | 87.6% | 75.4% |
| τ | 0.65 | 0.68 | 0.97 | 0.76 |
| team macro-F1 (not used to choose) | 0.790 | 0.770 | 0.726 | 0.778 |
| model size | 0.95 MB | 0.63 MB | 6.4 MB | 0.01 MB + 88 MB transformer |
| ms / message (CPU, one at a time) | 2.3 | 1.3 | 5.9 | 18.4 |
| peak memory, fresh process | **155 MB** | 153 MB | 173 MB | 557 MB |
| cold load + first message | 2.9 s | 2.8 s | – ¹ | 16.4 s |
| training time (5-fold CV + refit) | ~2 min | ~1 min | ~33 min | ~2.5 min ² |

¹ Refit by `scripts/refit_lgbm.py` (τ from its CV run, no CV redone): on Windows,
LightGBM 4.7.0 crashes in `train.py`'s final refit (`OSError: access violation`) when
pandas is imported before lightgbm, so that script imports lightgbm first. It imports
lightgbm (and scikit-learn) before timing, so its cold-load time is not comparable.
² With the training-only embedding cache (`ROUTER_EMBED_CACHE`, set by `train.py`).

**Recommendation for the 8 GB VM with a 1 GB gateway memory limit: `tfidf_wordchar_lr`.**
It is best on CV and on the test split, has the widest coverage at the same ≥ 0.95
precision, needs only scikit-learn in the gateway, and uses ~155 MB at 2 ms a message.
`tfidf_lgbm` comes close on test (0.917) but not on CV, at 7× the size, 2.5× the latency,
a τ of 0.97 (its probabilities bunch near 0 and 1) and ~15× the training time.
Embeddings did *not* do better here, not even on the varied team messages (0.778 vs
0.790). Deploying them would cost: torch and sentence-transformers in the gateway
image (several hundred MB more, even with CPU-only torch), +400 MB of
gateway memory (557 vs 155 MB, over half the 1 GB limit), 8× the latency, a 16 s cold
start, and the model download baked into the image (no internet on the VM).
`embed_lr` uses the English `all-MiniLM-L6-v2` (~90 MB, `params.yaml: train.embed`);
for the later Roman Urdu work, `paraphrase-multilingual-MiniLM-L12-v2` (~470 MB) is the
option to try, at a higher memory cost still.

## In CI

`scripts/quality_gate.py` runs `python ml/evaluate.py --output …` and applies
`ml/quality_gate.yaml`. CI has no model, so `evaluate.py` builds the data and trains the
default candidate (about a minute), which gates every PR on the training code itself.
The quality-gate job also runs `pytest ml/tests`, then the behaviour tests
(`tests/test_behaviour.py`, cases in `behaviour.py`) on the model it just trained:
clear messages per route must get the right route, and casing, a typo or punctuation
must not change it. One known gap is marked xfail (`behaviour.KNOWN_GAPS`).

**Gate thresholds** (`quality_gate.yaml`): macro-F1 ≥ 0.85, auto-route precision ≥ 0.95,
and not worse than `@production` by more than **0.01** macro-F1. The 0.01 is measured,
not guessed: a paired bootstrap (2,000 resamples) of the test split (822 rows) gives
the macro-F1 difference between two retrains a 95% CI of about ±0.012. With 0.0, a
retrain on 32 correct agent labels (−0.005, CI −0.012…+0.001) and one on 112 wrong
labels (−0.003, CI −0.012…+0.005) were both rejected: test macro-F1 cannot tell
them apart. The behaviour check below can.

## On the VM (improvement loop)

The `ml` image (`ml/Dockerfile`) is the `trainer` service. The VM's internal network has
no internet, so the public base data is downloaded when CI builds the image. Labels,
splits, models and feedback corrections live on the `ml-data` volume (`ML_STATE_DIR=/data`).

- `retrain.sh detect` → `detect.py` (daily in `retrain.yml`): online accuracy over the
  last agent-reviewed messages, below-τ rate and mean confidence against the training
  reference (`@production` tags or `reports/reference.csv`). Thresholds in
  `params.yaml: detect`. Exit 10 = retrain needed, and `retrain.sh` then runs `retrain`.
  Writes `reports/detection.json`.
- `retrain.sh retrain` → `retrain.py`:
  1. feedback from Postgres → PII-masked labels;
  2. **screening**: a label that disagrees with `@production` while production is more
     than `retrain.screen_confidence` (0.9) sure goes to
     `data/feedback/review_<time>.csv` for a second human check, not into training
     (counted as `held_for_review` in `reports/retrain.json`);
  3. retrain → quality gate vs `@production` (above), plus a **behaviour regression
     check**: the challenger must pass every `behaviour.py` case `@production` passes,
     so a known gap cannot block every retrain;
  4. passed → registered as `@challenger`, tagged with git commit, `dvc.lock` data hash,
     τ and the reference confidence; failed → nothing registered, and that run's
     labels move from `corrections.csv` to `data/feedback/rejected_<time>.csv`.

  The first model ever also becomes `@production`, so the gateway has one to load.
  Run it once after the first deploy.
- `retrain.sh promote` → `promote.py`: compares `@challenger` and `@production` on labelled
  shadow traffic and moves `@production` if the challenger wins (old one keeps
  `@previous`). `--rollback` puts `@previous` back and takes `@challenger` off the
  rolled-back version, so the next promote cannot bring it straight back.

Agent corrections only ever go to the train split (`split.py`), and the split is a stable
hash of the text: adding feedback never moves rows between train and test, and unverified
labels never grade a model. Both were real bugs found by the demo below.

**Demo:** `demo/README.md` runs the whole loop against a real MLflow server: detect →
retrain → shadow → promote → rollback, and a batch of wrong labels being rejected.

What the loop needs from the gateway is proposed in `docs/contracts.md` §7 (for Zarmeen to
review): `audit_log`, `feedback` and `shadow_predictions` keyed by `message_id`, a
`corrected_route` on `/v1/feedback`, shadow mode, model reload, the threshold rule and the
router metrics. `feedback_io.py` uses exactly those names (`tests/test_feedback_io.py`
runs its SQL against that schema).

## For the gateway (Zarmeen)

The router implements `docs/contracts.md` §2:

```python
from router import RouterModel, predict  # ROUTER_STUB=1 -> keyword stub, same contract

p = predict("Please block my debit card")  # RouterPrediction
p.to_dict()
# {"route": "slm", "confidence": 0.89,
#  "scores": {"slm": 0.89, "rag": 0.04, "llm": 0.01, "vision": 0.0, "handoff": 0.06},
#  "model_version": "modelroute-router:v1"}
```

- `scores` always has all five labels in contract order. `vision` is always 0.0: photos go
  to `vision` by the gateway's `has_image` hard rule, never by the text model.
- Deprecated aliases, kept for now: `Router` = `RouterModel`, `RouteScores` =
  `RouterPrediction`, `prediction.probs` = `prediction.scores`.
- Threshold: `max(policy confidence_threshold, router.tau)`, proposed in
  `docs/contracts.md` §7.5. Today τ = 0.65 and the policy says 0.70, so 0.70 applies.
- Model: `ROUTER_MODEL_URI=models:/modelroute-router@production` (MLflow, reachable on the
  internal network), or a local folder. `router.reload()` swaps it after a promotion.
- Shadow: `RouterModel.load("models:/modelroute-router@challenger")`, log its route in
  `shadow_predictions` with `challenger_version` = its `model_version`.
- Install `router/requirements.txt` in the gateway image. The gateway's Docker build
  context is `gateway/` today, so it cannot see `router/`; build from the repo root or
  copy the package in.

## PII red-team set

`python ml/gen_pii_redteam.py` writes `tests/redteam/data/redteam.jsonl`: 200 complaint
messages, 626 fake PII values (names, CNIC, phone, card, IBAN, account, email) in mixed
formats and some Roman Urdu. `tests/redteam/test_redteam.py` sends them through the gateway
and checks the captured cloud payloads.
