# ML router: handoff (Rejaa)

Branch `rejaa/ml-router` → `main`. This PR adds the router's data pipeline, the model, the
quality gate, the improvement loop (detect → retrain → review → shadow → promote →
rollback) and the PII red-team set. Everything the model trains or is tested on is
public data or synthetic; no real customer text and no real PII anywhere.

Details live in `ml/README.md` (model, data, thresholds, loop) and `ml/demo/README.md`
(the end-to-end demo). This page is what each of you needs to know.

## What is in the PR

| path | what |
|---|---|
| `ml/` | data collection + labelling (`collect_*.py`, `gen_*.py`, `label.py`, `augment.py`), split, training (`train.py`), evaluation, gate, behaviour tests, `detect.py`, `retrain.py`, `promote.py`, DVC pipeline (`dvc.yaml`, `params.yaml`), unit tests (`ml/tests`), `Dockerfile` for the trainer image |
| `router/` | the gateway-side package: `RouterModel`, `predict()`, per `docs/contracts.md` §2 |
| `ml/demo/` | the whole loop against a real MLflow server, with synthetic feedback and shadow traffic |
| `tests/redteam/data/redteam.jsonl` | 200 synthetic complaint messages with 626 fake PII values for the PII red-team test |
| `docs/contracts.md` §7 | **proposal** for the loop's gateway side (storage, agent corrections, shadow, reload, threshold rule, metrics) |

## Talha (CI/CD, compose, VM scripts)

Every change to your files, and why:

| file | change | why |
|---|---|---|
| `deploy/docker-compose.yml` | trainer image `…/trainer:<tag>` → `…/ml:<tag>`; `GIT_COMMIT: ${TAG}` env | CI publishes the image built from `ml/Dockerfile` as `ml`, so the old name never existed; the commit is tagged on every MLflow run so a model can be traced to its code |
| `.github/workflows/ci.yml` | one `pip install -r requirements-dev.txt -r ml/requirements.txt`; new `pytest ml/tests` step; new behaviour-test step after the gate (`REQUIRE_MODEL=1 pytest ml/tests/test_behaviour.py`) | two separate installs broke pre-commit's `virtualenv` (mlflow-skinny needs `packaging<25`; one resolver run picks matching versions); unit tests were not run in CI; the behaviour tests check the model the gate just trained |
| `deploy/scripts/retrain.sh` | new `detect` action; `compose()`/`trainer()` helpers; `detect` runs `detect.py` and runs `retrain.py` only on exit 10 | daily check instead of blind weekly retrains. Exit codes: 0 healthy, 10 retrain needed, anything else = error (job fails) |
| `.github/workflows/retrain.yml` | action choice `[detect, retrain, promote]`, default `detect`; schedule weekly → **daily** 02:00 PKT | scheduled runs only detect; a retrain happens when online accuracy drops or confidence drifts |
| `scripts/quality_gate.py` | the Production row now prints "not worse by more than `max_drop_vs_production`" | the gate allows a measured 0.01 tolerance (`ml/quality_gate.yaml`); the summary said "not worse" |
| `pyproject.toml` | ruff `S311` ignores for `ml/gen_*.py`, `ml/collect_cfpb.py`, `ml/scripts/extract_cfpb.py`, `ml/augment.py`, `ml/scripts/compare_augmentation.py` | seeded `random` for synthetic data and sampling, not crypto |
| `ml/requirements.txt` pins | `packaging<25`, `scipy>=1.13,<1.16`, `sqlalchemy>=2.0,<2.1`, `pyarrow>=17` | mlflow-skinny 2.19 needs packaging < 25; scikit-learn 1.6.1 passes `iprint` to L-BFGS, which SciPy 1.16 deprecates and 1.18 rejects; MLflow 2.19's SQL store imports a pool class SQLAlchemy 2.1 removed; CLINC150 ships as parquet |
| `.gitignore` | `/ml/data/raw/*` with an exception for `cfpb_complaints.csv` | the small CFPB extract is committed; the rest of `raw/` is downloaded and DVC-tracked |

**Suggestion:** add a `.gitattributes` with `* text=auto eol=lf`. Today `docs/contracts.md`
and the `deploy/scripts/*.sh` files are stored with CRLF on `main`; any Windows edit can
turn a small change into a whole-file diff, and shellcheck on Linux rejects CRLF scripts
(SC1017). In this PR every changed file shows the same diff with and without
`--ignore-cr-at-eol`, so nothing is line-ending noise.

## Zarmeen (gateway)

- **Interface** (`docs/contracts.md` §2): `from router import RouterModel, predict`;
  `predict(text)` returns `route`, `confidence`, `scores` (all five labels in contract
  order, `vision` always 0.0: photos go by the `has_image` hard rule) and
  `model_version` (`modelroute-router:v<N>`). `ROUTER_STUB=1` gives a keyword stub with
  the same contract.
- **Proposed §7** (for your review; nothing in it is agreed yet): `audit_log` /
  `feedback` / `shadow_predictions` keyed by `message_id`; masked `message_text` only;
  optional `corrected_route` on `POST /v1/feedback` (slm/rag/llm/handoff, not vision, else
  422); shadow mode; model reload; threshold rule; router metrics. `ml/feedback_io.py`
  already reads exactly these names.
- **Threshold:** current model **τ = 0.76** (`meta.json` / MLflow tag `tau`), policy 0.70,
  so `effective_threshold = max(policy.confidence_threshold, model tau)` = **0.76**. The
  policy can only make routing stricter, never looser. Below it: clarify or hand off.
- **Loading:** `ROUTER_MODEL_URI=models:/modelroute-router@production` for live traffic;
  `RouterModel.load("models:/modelroute-router@challenger")` for shadow, logging its route
  in `shadow_predictions` with `challenger_version` = its `model_version`, never acting on
  it, and skipping silently if it is missing or fails.
- **Reload after promotion:** every `ROUTER_RELOAD_SECONDS` (proposed 300) check which
  version `@production` / `@challenger` point to; call `router.reload(...)` only when it
  changed; keep serving the loaded model until a reload succeeds. Promotion and
  rollback (`promote.py`) then need no restart.
- Build note: the gateway's Docker context is `gateway/`, which cannot see `router/`;
  build from the repo root or copy the package in, and install `router/requirements.txt`.

## Ammara (monitoring)

- **Drift reference:** every training run writes `ml/reports/reference.csv`, one row per
  test-split message: `text_length`, `route`, `predicted_route`, `confidence`. Use it as
  Evidently's reference against live `audit_log` traffic.
- **Tags on each registered model version** (also in `meta.json`): `ref_mean_confidence`,
  `ref_below_tau_rate`, `ref_accuracy` (test-split accuracy, 0.936 today), plus `tau`.
- **Router metrics worth exporting** (proposed in contracts §7.6):
  `modelroute_router_confidence{route}` (histogram), `modelroute_router_below_threshold_total{route}`,
  `modelroute_router_model_info{alias,version,tau}`, `modelroute_router_online_accuracy`
  (last 200 agent-reviewed messages, same rule as `detect.py`). `detect.py` still makes the
  retrain decision: retrain if online accuracy is more than 0.05 below `ref_accuracy` or
  below 0.85, or if mean confidence / below-τ rate drift.

## Ali Hamza

Nothing is required from the router side, apart from the route labels: `slm`, `rag`,
`llm`, `handoff` from the text model, plus `vision` by the gateway's image rule.

## Data sources and licences

| source | licence | used |
|---|---|---|
| Banking77 (PolyAI) | CC BY 4.0 | 40 per intent |
| CLINC150, config `plus` | CC BY 3.0 | 40 per mapped intent + 150 out-of-scope; `freeze_account` excluded (its wording clashed with card blocks) |
| Bitext retail banking | CDLA-Sharing 1.0 | 40 per mapped intent, customer messages only |
| CFPB complaint narratives (official CFPB archive only) | US government work | **off** (`cfpb_n: 0`): long US complaint narratives lowered team-set macro-F1 from 0.720 to 0.614 (`metrics_cfpb.json`); kept as a documented negative result |
| generated: handoff seeds, RAG questions | ours, synthetic | 200 RAG; handoff seeds once |

The team test set (`ml/data/team/`) is frozen: never edited, never used to write or
choose training data or models. Models are chosen by 5-fold CV and the test split; the
team set is only reported.

## Model and thresholds

`tfidf_wordchar_lr` (TF-IDF word 1–2 + char 2–5, LogisticRegression C = 20, balanced):
CV macro-F1 0.908, test macro-F1 0.928 (766 rows), τ = 0.76.

| split | threshold | coverage | auto-route precision | wrongly auto-routed |
|---|---|---|---|---|
| test (766) | model τ 0.76 | 86.3% | **0.967** | 22 |
| test (766) | policy 0.70 | 90.9% | 0.960 | 28 |
| team (100) | model τ 0.76 | 73.0% | **0.904** | 7 |
| team (100) | policy 0.70 | 81.0% | 0.889 | 9 |

## Model comparison

TF-IDF columns: final pipeline. `tfidf_lgbm` and `embed_lr`: earlier pipeline (not
rerun), compare roughly.

| | `tfidf_wordchar_lr` (deployed) | `tfidf_char_lr` | `tfidf_lgbm` | `embed_lr` |
|---|---|---|---|---|
| CV macro-F1 | **0.908** | 0.886 | 0.907 | 0.890 |
| test macro-F1 | **0.928** | 0.903 | 0.917 | 0.900 |
| test auto-route precision | 0.967 | 0.973 | 0.968 | 0.965 |
| test coverage (≥ τ) | **86.3%** | 81.7% | 87.6% | 75.4% |
| τ | 0.76 | 0.78 | 0.97 | 0.76 |
| team macro-F1 (not used to choose) | 0.791 | 0.820 | 0.726 | 0.778 |
| size | 0.89 MB | 0.59 MB | 6.4 MB | 88 MB transformer |
| ms / message | 2.4 | 1.4 | 5.9 | 18.4 |
| peak memory | 155 MB | 153 MB | 173 MB | 557 MB |

## Improvement loop: defence layers (measured)

On the demo's 112 deliberately wrong agent labels (`ml/demo/feedback_bad.csv`):

| layer | result |
|---|---|
| 1. screening (production τ) | **95 of 112** held for review |
| 1b. second human check | reviewer rejects all 95; 17 remain. Below `--min-new` 20 the normal run skips training and keeps them pending; the demo then forces a retrain on them |
| 2. metric gate | macro-F1 0.9160 vs 0.9285 (−0.0125): failed |
| 3. behaviour check | rule (b): **7 of 32** cases now auto-routed wrongly ("please block my debit card" + 6 variants → rag): failed |
| 4. shadow comparison | not reached |

The good batch (32 correct corrections): 3 held, the reviewer confirms them, v2 = 0.9228
vs 0.9285 (inside the 0.01 tolerance), no behaviour regressions.

**Shadow: v2 is non-inferior, not better.** On 300 new messages: 0.663 vs 0.657 (+0.007,
paired bootstrap 95% CI [−0.010, +0.027], McNemar p = 0.73); the models disagree on only
8 of 300 (5 for v2, 3 for v1).

| kind | n | v1 (production) | v2 (challenger) | 95% CI of the difference |
|---|---|---|---|---|
| all | 300 | 0.657 | 0.663 | [−0.010, +0.027] |
| kinds the agents corrected | 120 | 0.742 | 0.750 | [−0.025, +0.042] |
| unrelated traffic | 180 | 0.600 | 0.606 | [−0.011, +0.028] |

The demo promotes v2 only because `min_gain` is 0.0. Under the recommended live rule
(commented in `ml/params.yaml`: `min_labelled` 300–500 and the CI's lower bound > 0) it
would **not** be promoted. That is expected: 32 corrections among ~4,250 training rows
barely move the model.

`--min-new` counts labels no passed model has trained on (`data/feedback/trained.json`),
so a run skipped below the threshold carries its labels to the next run; a gate failure
rejects that whole untrained batch.

## Demo

From `ml/`, with a fresh MLflow server and an empty `ML_STATE_DIR`
(`ml/demo/README.md` has the exact Linux and Windows commands):

1. `retrain.py --no-feedback` → v1 `@production` (τ 0.76)
2. `detect.py` on the good feedback → exit 10 (accuracy 0.730, 0.206 below 0.936)
3. `retrain.py --screen-only` → 3 held; 3a. reviewer confirms, retrain → v2 `@challenger`
4. `promote.py` on 300 shadow messages → promoted by the demo rule (non-inferior, not better; see above)
5. `promote.py --rollback` → v1 back
6. bad feedback: 95 held, reviewer rejects; 6a. the 17 left are below `--min-new` → skipped, kept pending;
   6b. forced retrain on the pending 17 → gate fails, nothing registered, the 17 rejected

## Known limitations

- **Generated English test data.** The test split comes from public datasets and our
  generators; real Rahbar Bank traffic (Roman Urdu, typos, mixed topics) will be harder.
  On the 100-message team set precision at τ is **~0.90**, below the 0.95 target, and the
  shadow set (written to be as unfamiliar as the team set) is only ~0.66 accurate.
- **About 87% auto-routed** on the test split (86.3% at τ); the rest gets a clarifying
  question or a handoff.
- **Behaviour gaps** (`behaviour.KNOWN_GAPS`, xfail): *"please block my debit card"*
  (handoff 0.57 / slm 0.36, below τ, so the customer is asked to clarify) and *"a stranger
  has got into my account and is moving my money"* (borderline handoff/llm). Not fixed by
  writing training rows from the cases; agent corrections are meant to fix them.
- **The 0.01 gate tolerance sits at the edge of the measured noise (±0.012).** A good
  batch can fail on noise alone; the behaviour check and the shadow comparison carry the
  real decision.
- **The demo's shadow comparison shows non-inferiority, not improvement**, even with 300
  messages; live promotion should wait for more labelled shadow traffic and a CI lower
  bound > 0.
- **LightGBM on Windows:** LightGBM 4.7.0 crashes (`OSError: access violation`) in the
  final refit when pandas is imported before lightgbm; `ml/scripts/refit_lgbm.py` imports
  lightgbm first. Not an issue in the Linux trainer image, and LightGBM is not deployed.
- Contracts §7 is a proposal until Zarmeen reviews it.
