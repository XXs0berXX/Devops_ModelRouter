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
confidence, below-τ rate and test accuracy (`ref_accuracy`), for `detect.py`. `meta.json` and MLflow also record the model
size (MB) and ms/message.

| Stage | Script | Output |
|---|---|---|
| collect_banking77 | `collect_banking77.py`, intent → route in `route_map.py`, 40 per intent | `data/interim/banking77.csv` |
| collect_cfpb | `collect_cfpb.py`, off by default (see below) | `data/interim/cfpb.csv` |
| collect_clinc | `collect_clinc.py`, mapped CLINC150 banking intents + out-of-scope → handoff | `data/interim/clinc.csv` |
| collect_bitext | `collect_bitext.py`, mapped Bitext retail-banking intents, 40 per intent | `data/interim/bitext.csv` |
| gen_rag_questions | `gen_rag_questions.py` + `data/seeds/rag_topics.yaml` | `data/interim/rag_questions.csv` |
| gen_handoff | `gen_handoff.py` + `data/seeds/handoff_seeds.yaml`, every seed phrase once | `data/interim/handoff.csv` |
| label | `label.py` + `augment.py` (route-neutral chat noise, training-only) (+ `data/feedback/corrections.csv`) | `data/labelled.csv` |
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
**Training-data noise (`augment.py`, training-only).** The generators used to add chat
noise to one route only: greetings, "please", "asap", "!!" and lower-casing on handoff
rows, lower-casing and a dropped "?" on rag rows. Those became route markers ("!!" was
seen only in handoff, so *"please block my debit card!!"* went to handoff). Now the
generators write clean text, and `label.py` applies one seeded step (`augment.py`,
affixes in `data/seeds/augment.yaml`, rates in `params.yaml: data.augment`) with the same
probability to the base rows of every route; agent corrections are not augmented.
The noise is for **training only**: each row keeps its original in `text_orig`, the split
hashes the original, CV trains on the noisy text but scores the held-out fold on the
original, and val, test, team and `reference.csv` are scored on the original.

Fair comparison (`scripts/compare_augmentation.py`, MLflow experiment
`…-augmentation`): the same 4,113 CV originals and 745 test originals, one fold
assignment, each setup trained on its own noisy rows:

| setup | 5-fold CV macro-F1 | τ | test macro-F1 | test auto-route precision |
|---|---|---|---|---|
| old: handoff-/rag-only noise, Bitext 40 | 0.8963 | 0.67 | 0.9278 | 0.969 |
| **new: route-neutral noise, Bitext 40 (kept)** | **0.8975** | 0.67 | 0.9248 | 0.963 |
| new: route-neutral noise, Bitext 80 | 0.8966 | 0.68 | 0.9214 | 0.970 |

The earlier "CV drop" (0.918 → 0.906) was an artefact: the old CV was scored on rows that
carried the handoff-only markers. On equal terms the three are within noise; the new
setup is chosen by CV, and it removes the marker. Bitext 80 did not help, so it stays 40.

**CLINC `freeze_account` is left out** (`route_map.py`): as `slm` it contradicted the
handoff seeds about frozen accounts, and as `handoff` its *"put a block on my … account"*
rows pulled card blocks towards handoff. Card blocks stay `slm` via Banking77 and Bitext.

**LR settings (`tune_lr.py`, 5-fold CV on train + val, one MLflow run each in
`…-lr-tuning`, chosen by CV macro-F1 only):**

| C | class_weight | CV macro-F1 | τ | CV coverage |
|---|---|---|---|---|
| **20** | **balanced** | **0.9080** | 0.76 | 85.3% |
| 50 | balanced | 0.9078 | 0.81 | 85.4% |
| 10 | balanced | 0.9070 | 0.71 | 85.6% |
| 5 | balanced | 0.9024 | 0.66 | 85.2% |
| 2 | balanced | 0.9002 | 0.62 | 82.4% |
| 50 | none | 0.9009 | 0.83 | 85.0% |
| 20 | none | 0.9006 | 0.79 | 84.1% |
| 10 | none | 0.8997 | 0.74 | 84.6% |
| 5 | none | 0.8965 | 0.70 | 84.0% |
| 1 | balanced | 0.8944 | 0.59 | 79.5% |
| 2 | none | 0.8869 | 0.65 | 82.6% |
| 1 | none | 0.8741 | 0.62 | 79.5% |

C = 10 was the top of the first grid, so C = 20 and 50 were tried as well (`tune_lr.py --C
20 50`); C = 20 is best by 0.001, within noise but chosen by the rule. `params.yaml:
train.lr` is now C = 20, balanced. τ rises with C (sharper probabilities).

**Model choice and τ (cross-validated):** `train.py` gets 5-fold out-of-fold probabilities
on train + val for every candidate, plain and sigmoid-calibrated (each its own MLflow run).
Best = highest OOF macro-F1. τ = the lowest threshold ≥ `train.min_tau` (0.50) where OOF
auto-routed precision ≥ `target_precision` + `tau_margin` (0.95 + 0.01). The margin is
headroom: a τ picked on one small val split met 0.95 there but only reached 0.926 on test.
The winner is then refit on all of train + val. `train.calibrate: false`, because
calibration gave the same OOF macro-F1 and coverage with a higher τ. τ is saved in
`models/router/meta.json` and as the MLflow model-version tag `tau`; Zarmeen copies it into
`policies/policy.yaml`.

## Final model and thresholds

`tfidf_wordchar_lr`, C = 20, balanced, on the route-neutral data (`reports/metrics.json`,
copy in `reports/metrics_v3.json`): 5-fold CV macro-F1 **0.908**, test macro-F1
**0.928** (766 rows), auto-route precision 0.967 at **τ = 0.76**, coverage 86.3%;
team set 0.791 (reported, not used to choose). Gate passes.

**Saved metrics, by pipeline.** Each `reports/metrics_*.json` has a `pipeline` field
(`evaluate.py` now writes it into every `metrics.json`). They were measured on different
data, splits and test rows, so compare them only roughly:

| file | pipeline | test rows | test macro-F1 | τ | team |
|---|---|---|---|---|---|
| `metrics_baseline.json` | v0: Banking77 + generators, random split, τ on val | 522 | 0.899 | 0.53 | 0.720 |
| `metrics_cfpb.json` | v0 + 500 CFPB narratives (negative result) | 597 | 0.909 | 0.51 | 0.614 |
| `metrics_v2.json` | v2: + CLINC150 + Bitext, handoff-only noise, hash split, C = 5 | 822 | 0.926 | 0.65 | 0.790 |
| `metrics_v3.json` | **final**: route-neutral training-only noise, C = 20 | 766 | 0.928 | 0.76 | 0.791 |

Measured on the final model, scored on original text:

| split | threshold | coverage | auto-route precision | wrongly auto-routed |
|---|---|---|---|---|
| test (766) | model τ 0.76 | 86.3% | **0.967** | 22 |
| test (766) | policy 0.70 | 90.9% | 0.960 | 28 |
| team (100) | model τ 0.76 | 73.0% | **0.904** | 7 |
| team (100) | policy 0.70 | 81.0% | 0.889 | 9 |

The 95% auto-route precision target **holds in-distribution** (test split: 0.967 at τ,
0.960 at 0.70) but **not on the varied team set** (0.904 at τ: 7 of 73 auto-routed
messages wrong). τ was chosen on public-dataset phrasing; real customer messages are more
varied, so live precision will likely sit below 0.95 until feedback retrains cover it.
On 100 messages the team numbers are rough (±~0.06).

**Recommendation:** keep Zarmeen's policy threshold of **0.70** for launch. The
effective threshold is `max(0.70, τ)` (`docs/contracts.md` §7.5), so today τ = 0.76
applies. The model τ already sits above the policy: it buys 0.967 vs 0.960 precision on
test for 4.6 points less coverage. The policy value itself should stay at 0.70, not be
raised on the team set's evidence (which would cut coverage for every customer); let
`detect.py` watch live accuracy on agent-reviewed messages (retrain if it drops 0.05
below the model's baseline, or below 0.85) instead.

**Known gap: "please block my debit card"** (`behaviour.KNOWN_GAPS`, xfail). The final
model gives it handoff 0.57 / slm 0.36, below τ, so the gateway asks the customer to
clarify; *"please block my card"* is slm 0.97 and *"I lost my card, please freeze it"*
slm 0.99. Diagnosis: "debit card" occurs in 33 of 4,224 train + val rows: 30 rag (product
questions), 2 handoff (fraud reports), 1 slm. So the phrase pulls away from slm even
though "block … card" is slm in 12 of 14 rows. Removing the handoff-only noise and the
CLINC `freeze_account` rows narrowed it, but no rule-based data change fixed it without
writing training rows from the behaviour case itself, which we don't do. Agent
corrections of this exact kind are what the loop is for.

## Model comparison (deployed: `tfidf_wordchar_lr`)

The model is **chosen by 5-fold CV and the test split only**; the team set is reported
but not used to choose. The two TF-IDF columns are measured on the **final pipeline**
(route-neutral training-only noise, Bitext 40, LR C = 20 balanced; `train.py --only
<candidate>`; test split 766 rows). The `tfidf_lgbm` and `embed_lr` columns were
**measured on the earlier pipeline** (handoff-only noise, LR C = 5, test split 822 rows)
and not rerun, so compare them with the TF-IDF columns only roughly. Peak memory = a fresh
Python process that loads the model and routes 61 messages one at a time, as the gateway
does.

| | `tfidf_wordchar_lr` | `tfidf_char_lr` | `tfidf_lgbm` (earlier pipeline) | `embed_lr` (earlier pipeline) |
|---|---|---|---|---|
| 5-fold CV macro-F1 (plain / calibrated) | **0.908** / 0.906 | 0.886 / 0.886 | 0.907 / 0.910 | 0.890 / – |
| test macro-F1 | **0.928** (766) | 0.903 (766) | 0.917 ¹ (822) | 0.900 (822) |
| test auto-route precision | 0.967 | 0.973 | 0.968 | 0.965 |
| test coverage (≥ τ) | **86.3%** | 81.7% | 87.6% | 75.4% |
| τ | 0.76 | 0.78 | 0.97 | 0.76 |
| team macro-F1 (not used to choose) | 0.791 | 0.820 | 0.726 | 0.778 |
| model size | 0.89 MB | 0.59 MB | 6.4 MB | 0.01 MB + 88 MB transformer |
| ms / message (CPU, one at a time) | 2.4 | 1.4 | 5.9 | 18.4 |
| peak memory, fresh process | 155 MB | 153 MB | 173 MB | 557 MB |
| cold load + first message | 3.2 s | 3.2 s | – ¹ | 16.4 s |
| training time (5-fold CV plain + calibrated, refit) | ~1.3 min | ~1.1 min | ~33 min | ~2.5 min ² |

¹ Refit by `scripts/refit_lgbm.py` (τ from its CV run, no CV redone): on Windows,
LightGBM 4.7.0 crashes in `train.py`'s final refit (`OSError: access violation`) when
pandas is imported before lightgbm, so that script imports lightgbm first. It imports
lightgbm (and scikit-learn) before timing, so its cold-load time is not comparable.
² With the training-only embedding cache (`ROUTER_EMBED_CACHE`, set by `train.py`).

`tfidf_char_lr` scores higher on the team set (0.820 vs 0.791) but lower on CV (−0.022)
and test (−0.025). Following the rule, it is not chosen; on 100 team messages the gap is
within noise (±~0.06), but it is worth re-checking once real agent-reviewed traffic
exists.

**Recommendation for the 8 GB VM with a 1 GB gateway memory limit: `tfidf_wordchar_lr`.**
It is best on CV and on the test split, has the widest coverage of the TF-IDF models at
≥ 0.95 precision, needs only scikit-learn in the gateway, and uses ~155 MB at ~2.4 ms a
message.
`tfidf_lgbm` comes close on test (0.917) but not on CV, at 7× the size, 2.5× the latency,
a τ of 0.97 (its probabilities bunch near 0 and 1) and ~15× the training time.
Embeddings did *not* do better on the earlier pipeline, not even on the varied team
messages (0.778 vs 0.790). Deploying them would cost: torch and sentence-transformers in the gateway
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
must not change it, and neither must a greeting ("Hi, ", "Hello, ") or a polite or
urgent suffix (" please", " asap"). Two known gaps are marked xfail
(`behaviour.KNOWN_GAPS`).

**Gate thresholds** (`quality_gate.yaml`): macro-F1 ≥ 0.85, auto-route precision ≥ 0.95,
and not worse than `@production` by more than **0.01** macro-F1. The 0.01 is measured,
not guessed: a paired bootstrap (2,000 resamples) of the test split (822 rows) gives
the macro-F1 difference between two retrains a 95% CI of about ±0.012. With 0.0, a
retrain on 32 correct agent labels (−0.005, CI −0.012…+0.001) and one on 112 wrong
labels (−0.003, CI −0.012…+0.005) were both rejected: test macro-F1 cannot tell
them apart. The behaviour check below can.

**Honest caveat:** the 0.01 tolerance sits at the edge of that measured noise (±0.012),
so a good batch can fail on noise alone. It happened: with τ screening holding 3 of the
32 correct demo corrections, the retrain on the other 29 scored 0.9175 vs 0.9285
(−0.011) and was rejected, while the same batch with all 32 (after the reviewer
confirmed the 3) scores −0.006 and passes. The tolerance is kept; the metric gate is a
coarse floor, and the behaviour check and the shadow comparison carry the real decision.

## On the VM (improvement loop)

The `ml` image (`ml/Dockerfile`) is the `trainer` service. The VM's internal network has
no internet, so the public base data is downloaded when CI builds the image. Labels,
splits, models and feedback corrections live on the `ml-data` volume (`ML_STATE_DIR=/data`).

- `retrain.sh detect` → `detect.py` (daily in `retrain.yml`): online accuracy over the
  last agent-reviewed messages, below-τ rate and mean confidence against the training
  reference (`@production` tags or `reports/reference.csv`). Thresholds in
  `params.yaml: detect`. Exit 10 = retrain needed, and `retrain.sh` then runs `retrain`.
  Writes `reports/detection.json`. Online accuracy has two thresholds: **relative**, retrain
  if it falls more than `max_accuracy_drop` (0.05) below the production model's own
  baseline (`ref_accuracy`, its test-split accuracy, tagged at registration; 0.936 today),
  and an **absolute floor** `min_accuracy` (0.85). Caveat: the baseline comes from the
  test split, and agent-reviewed traffic is harder (team set macro-F1 0.79), so the
  relative check may fire early on real traffic. If it does in the first weeks, raise
  `max_accuracy_drop` or reset the baseline to the measured live accuracy rather than
  retraining on every run.
- `retrain.sh retrain` → `retrain.py`:
  1. feedback from Postgres → PII-masked labels;
  2. **screening**: a label that disagrees with what `@production` would have
     auto-routed (another route with confidence ≥ production's own τ;
     `retrain.screen_confidence: tau`, the same principle as behaviour rule (b)) goes to
     `data/feedback/review_<time>.csv` for a second human check, not into training
     (counted as `held_for_review`, with the threshold used, in `reports/retrain.json`).
     **Second check:** a reviewer fills the review file's `decision` column (`confirm` /
     `reject`) and it goes back in with `retrain.py --confirmed-review <file>`:
     confirmed labels skip screening (a second human already checked them; the reviewer
     may also change the route), rejected ones are discarded, rows without a decision
     stay out. `--screen-only` screens and writes the review file without training.
     Why τ and not a fixed 0.9: on the demo's wrong labels, 0.9 held 81 of 112 and let
     through 28 that production would have auto-routed elsewhere at 0.76–0.9; τ holds 95
     of 112, at the cost of 3 of 32 correct corrections waiting for a second look (1 at
     0.9). A held correct label only costs review time; a passed wrong one trains the
     model. What τ cannot catch: wrong labels production agrees with (3 of 112) and
     messages production is unsure of (14, below τ); the gate and behaviour check are
     the next layers;
  3. retrain → quality gate vs `@production` (above), plus a **behaviour regression
     check** defined by the live outcome (each model auto-routes at ≥ its own τ, else
     the gateway asks to clarify). A `behaviour.py` case is a regression if
     (a) `@production` gets it right with confidence ≥ its τ and the challenger's top
     route is wrong, or (b) the challenger would auto-route it **wrongly** (≥ its τ)
     while `@production` would not (right, or below its τ). Cases both models would
     just clarify don't count, nor do cases production already auto-routes wrongly
     (known gaps). Counts for (a) and (b) are in `reports/retrain.json`. Why: only
     regressions on cases production handles confidently count; below-τ cases are
     clarified live anyway, and near-ties there flip between retrains on noise (a good
     retrain was once rejected on a 0.42 vs 0.42 tie). Rule (b) still catches a
     challenger that turns "unsure" into "confidently wrong";
  4. passed → registered as `@challenger`, tagged with git commit, `dvc.lock` data hash,
     τ and the reference confidence; failed → nothing registered, and that run's
     labels move from `corrections.csv` to `data/feedback/rejected_<time>.csv`.

  The first model ever also becomes `@production`, so the gateway has one to load.
  Run it once after the first deploy.
- `retrain.sh promote` → `promote.py`: compares `@challenger` and `@production` on labelled
  shadow traffic and moves `@production` if the challenger wins (old one keeps
  `@previous`). `--rollback` puts `@previous` back and takes `@challenger` off the
  rolled-back version, so the next promote cannot bring it straight back.
  The rule (params.yaml `promote`: ≥ `min_labelled` 100 labelled messages, challenger
  accuracy ≥ production's) is kept as it is, but `promote.py` also reports a **paired
  bootstrap 95% CI** of the accuracy difference and an exact McNemar p-value on the
  messages only one model gets right. **100 shadow messages cannot show a significant
  difference**: the demo's 0.700 vs 0.680 is 2 messages, CI [+0.000, +0.050], McNemar
  p 0.5. For live use: `min_labelled` 300–500, and promote only when the CI's lower bound
  is > 0 (commented production setting in `params.yaml: promote`; reported, not yet
  enforced).

Agent corrections only ever go to the train split (`split.py`), and the split is a stable
hash of the text: adding feedback never moves rows between train and test, and unverified
labels never grade a model. Both were real bugs found by the demo below.

**Defence in layers, measured on the demo's 112 deliberately wrong labels**
(`demo/feedback_bad.csv`, final model as `@production`; demo steps 6–6b):

| layer | what it did |
|---|---|
| 1. screening (`retrain.screen_confidence: tau`, 0.76) | held **95 of 112** for review (at the earlier fixed 0.9: 81) |
| 1b. second check (`demo/review.py`) | the reviewer **rejects all 95**; 17 wrong labels remain. That is below `--min-new` 20, so the normal run skips training and keeps them pending (step 6a); the demo then forces a retrain on the pending 17 (`--min-new 1`, step 6b) to test the next layers |
| 2. metric gate | test macro-F1 0.9160 vs 0.9285 (**−0.0125**): **failed**, just outside the 0.01 tolerance |
| 3. behaviour check | (a) 0 of 187 confident cases lost; (b) **7 of 32** cases production gets right or clarifies would now be auto-routed wrongly (*"please block my debit card"* and 6 variants → rag): **failed** |
| 4. shadow comparison (`promote.py`) | not reached; would compare on labelled live traffic before `@production` moves |

The good batch (`feedback_good.csv`, steps 3–4) passes the gate: screening holds 3 of its
32 correct corrections, the reviewer confirms them, v2 trains on all 32 and scores 0.9228
vs 0.9285 (−0.006, inside the tolerance) with no behaviour regressions. In shadow,
**v2 is non-inferior, not better:** on 300 new messages it gets 0.663 vs 0.657 (+0.007, paired bootstrap 95% CI [−0.010, +0.027], McNemar p = 0.73); the two models disagree on only 8 of 300 (5 for v2, 3 for v1). By kind: corrected kinds 0.750 vs 0.742 (CI [−0.025, +0.042]), unrelated traffic 0.606 vs 0.600 (CI [−0.011, +0.028]). The demo promotes it only because `min_gain` is 0.0; under the recommended live rule (CI lower bound > 0) it would **not** be promoted. That is expected: 32 corrections among ~4,250 training rows (train + val; ~5,000 labelled in all) barely move the model.

**`--min-new` counts labels not yet trained on.** `data/feedback/trained.json` records the
correction labels (normalized text, count and SHA-256) that the last model to pass the gate
trained on. `--min-new` compares `corrections.csv` against it, so labels from a run
skipped below the threshold count towards the next run instead of piling up unseen
(earlier, only the labels new in *this* run were counted). A gate failure takes that
whole untrained batch out of `corrections.csv` into `rejected_<time>.csv`; labels already
in a passed model stay.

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

p = predict("Please block my card")  # RouterPrediction
p.to_dict()
# {"route": "slm", "confidence": 0.967,
#  "scores": {"slm": 0.967, "rag": 0.0016, "llm": 0.0008, "vision": 0.0, "handoff": 0.0306},
#  "model_version": "modelroute-router:v1"}
```

- `scores` always has all five labels in contract order. `vision` is always 0.0: photos go
  to `vision` by the gateway's `has_image` hard rule, never by the text model.
- Deprecated aliases, kept for now: `Router` = `RouterModel`, `RouteScores` =
  `RouterPrediction`, `prediction.probs` = `prediction.scores`.
- Threshold: `max(policy confidence_threshold, router.tau)`, proposed in
  `docs/contracts.md` §7.5. Today τ = 0.76 and the policy says 0.70, so 0.76 applies
  (see "Final model and thresholds").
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
